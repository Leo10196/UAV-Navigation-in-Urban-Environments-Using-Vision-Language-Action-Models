"""Actual inference method with CPU tensors and fake generation; no weight loading."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from uav_nav.model_ipc import validate_result


class WorkerDispatchTests(unittest.TestCase):
    def test_real_worker_dispatch_defaults_to_strict_and_forwards_explicit_protocol(self):
        calls = []
        class Runtime:
            metadata = {}
            def __init__(self, **kwargs):
                pass
            def load(self):
                pass
            def release_startup_cache(self):
                # This dispatch-only fixture has no CUDA allocations.
                return None
            def infer(self, *args, **kwargs):
                calls.append(kwargs)
                return {'passed': True}
        module = types.ModuleType('uav_nav.openfly_runtime')
        module.OpenFlyRuntime = Runtime
        module.save_json = lambda *args: None
        requests = [
            {'op':'infer', 'id':'strict', 'instruction':'fixture', 'images':['a']*3},
            {'op':'infer', 'id':'official', 'instruction':'fixture', 'images':['a']*3,
             'decoding_protocol':'official_eval_v1'},
            {'op':'shutdown', 'id':'shutdown'}]
        source = Path(__file__).resolve().parents[1]/'scripts/openfly_worker.py'
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {'uav_nav.openfly_runtime':module}))
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(sys, 'path', list(sys.path)))
            stack.enter_context(patch.object(sys, 'argv', [str(source),'--output',str(Path(directory)/'worker')]))
            stack.enter_context(patch.object(sys, 'stdin', io.StringIO(''.join(json.dumps(x)+'\n' for x in requests))))
            stream = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            worker = runpy.run_path(str(source))
            self.assertEqual(worker['main'](), 0)
            messages = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([call['decoding_protocol'] for call in calls], ['strict_v1','official_eval_v1'])
        self.assertEqual([message['event'] for message in messages], ['ready','result','result','stopped'])


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('bitsandbytes'),
                     'Runtime mock requires the existing model environment; no weights are loaded')
class RuntimeDecodingTests(unittest.TestCase):
    """Actual runtime method, CPU tensors and fake generation; never loads weights."""
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import torch
        from uav_nav.openfly_runtime import OpenFlyRuntime
        cls.np, cls.torch, cls.Runtime = np, torch, OpenFlyRuntime

    def infer(self, raw, tokens=None, protocol='official_eval_v1', generation_error=None):
        torch, np = self.torch, self.np
        tokens = [31999]*8 if tokens is None else tokens
        class Model:
            def generate(self, input_ids, **kwargs):
                if generation_error:
                    raise generation_error
                return torch.cat((input_ids, torch.tensor([tokens], dtype=torch.long)), dim=1)

            def predict_action(self, input_ids, **kwargs):
                self.generate(input_ids=input_ids)
                return np.array(raw)
        runtime = types.SimpleNamespace(
            metadata={}, unnorm_key='vlnv1', adapter_dir=None, vision_device='cpu', model=Model(), vision_calls=[],
            load=lambda: None,
            processor=lambda prompt, frames: {'input_ids':torch.tensor([[1,29871]]),
                'attention_mask':torch.ones((1,2), dtype=torch.long),
                'pixel_values':torch.zeros((3,6,224,224))})
        original_to = torch.Tensor.to
        def cpu_to(tensor, *args, **kwargs):
            kwargs.pop('device', None)
            return original_to(tensor, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'result'
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch('uav_nav.openfly_runtime.load_model_frames',
                    return_value=([], [{'file_sha256':'fixture'}]*3)))
                stack.enter_context(patch('uav_nav.openfly_runtime.vision_history_protocol',
                    side_effect=lambda *args: contextlib.nullcontext()))
                stack.enter_context(patch.object(torch.Tensor, 'to', cpu_to))
                for name in ('reset_peak_memory_stats','synchronize','max_memory_allocated','max_memory_reserved'):
                    stack.enter_context(patch.object(torch.cuda, name, return_value=0))
                try:
                    result = self.Runtime.infer(runtime, 'fixture', ['a']*3, output,
                                                decoding_protocol=protocol)
                    return result, None
                except Exception as exc:
                    return json.loads((output/'result.json').read_text()), exc

    def test_official_runtime_records_explicit_and_fallback_stop(self):
        for raw, origin in (([1,0,0,0,0,0,0,0], 'explicit'), ([0]*8, 'fallback')):
            result, error = self.infer(raw)
            self.assertIsNone(error)
            self.assertEqual(result['decoding']['stop_origin'], origin)
            self.assertTrue(result['passed'])
            validate_result(result, decoding_protocol='official_eval_v1')

    def test_runtime_default_strict_rejects_finite_unmatched(self):
        result, error = self.infer([0]*8, protocol='strict_v1')
        self.assertIsInstance(error, ValueError)
        self.assertFalse(result['passed'])
        self.assertEqual(result['action_tokens'], [31999]*8)
        self.assertFalse(result['decoding']['fallback_to_stop'])

    def test_unknown_protocol_fails_without_generation_or_fallback(self):
        result, error = self.infer([0]*8, protocol='guess')
        self.assertIsInstance(error, ValueError)
        self.assertFalse(result['passed'])
        self.assertNotIn('generated_sequence_ids', result)
        self.assertNotIn('decoding', result)

    def test_official_runtime_never_converts_eos_short_generation_or_error_to_stop(self):
        cases = ({'tokens':[31999]*7+[2]}, {'tokens':[31999]*7+[0]},
                 {'tokens':[31999]*7}, {'generation_error':TimeoutError('fixture timeout')})
        for arguments in cases:
            with self.subTest(arguments=arguments):
                result, error = self.infer([0]*8, **arguments)
                self.assertIsNotNone(error)
                self.assertFalse(result['passed'])
                self.assertNotIn('action_id', result)
                self.assertNotIn('decoding', result)


if __name__ == '__main__':
    unittest.main()

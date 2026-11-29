"""Exercise production scheduling hooks and worker dispatch without importing CUDA."""
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]


def runtime_methods(*names):
    tree = ast.parse((ROOT/'src/uav_nav/openfly_runtime.py').read_text())
    cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='OpenFlyRuntime')
    methods = [node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name in names]
    clock = MagicMock()
    clock.monotonic.side_effect = (100.+index*.002 for index in range(200))
    cuda = MagicMock()
    namespace = {'time':clock, 'torch':NS(cuda=cuda), 'MODEL_DIR':Path('/unused')}
    exec(compile(ast.Module(body=methods,type_ignores=[]),'<runtime scheduling methods>','exec'),namespace)
    return namespace, clock, cuda


class LlamaDecoderLayer:
    def __init__(self, fail=False):
        self.hook = None
        self.fail = fail
        self.handle = MagicMock()

    def register_forward_hook(self, hook):
        if self.fail:
            raise RuntimeError('fixture registration failure')
        self.hook = hook
        return self.handle


def runtime_fixture(interval=4, layers=None):
    layers = [LlamaDecoderLayer() for _ in range(32)] if layers is None else layers
    runtime = NS(gpu_yield_layers=interval, gpu_yield_calls=[], hooks=[],
        model=NS(language_model=NS(model=NS(layers=layers))),
        metadata={'gpu_cooperative_scheduling':{'enabled':bool(interval),'layer_interval':interval}})
    return runtime, layers


class CooperativePrefillTests(unittest.TestCase):
    def test_disabled_path_does_not_inspect_model_or_touch_cuda(self):
        ns, clock, cuda = runtime_methods('_install_gpu_yield_hooks')
        runtime = NS(gpu_yield_layers=0)
        ns['_install_gpu_yield_hooks'](runtime)
        cuda.synchronize.assert_not_called()
        clock.sleep.assert_not_called()

    def test_actual_layer_hooks_yield_for_prefill_groups_and_final_decode_layer_only(self):
        ns, clock, cuda = runtime_methods('_install_gpu_yield_hooks')
        runtime, layers = runtime_fixture()
        ns['_install_gpu_yield_hooks'](runtime)
        indices = [3,7,11,15,19,23,27,31]
        self.assertEqual([i for i,layer in enumerate(layers) if layer.hook],indices)
        self.assertEqual(runtime.metadata['gpu_cooperative_scheduling']['hook_layer_indices_zero_based'],indices)
        self.assertEqual(len(runtime.hooks),8)
        output = (object(),)
        for sequence_length in (400,)+((1,)*7):
            hidden = NS(ndim=3,shape=(1,sequence_length,4096))
            for layer in layers:
                if layer.hook:
                    self.assertIsNone(layer.hook(layer,(hidden,),output))
        self.assertEqual(cuda.synchronize.call_args_list,[( (0,), {} )]*15)
        self.assertEqual(clock.sleep.call_args_list,[( (.050,), {} )]*15)
        self.assertEqual([row['layer_index_zero_based'] for row in runtime.gpu_yield_calls],indices+[31]*7)
        self.assertEqual([row['phase'] for row in runtime.gpu_yield_calls],['prefill']*8+['decode']*7)
        self.assertEqual([row['sequence_length'] for row in runtime.gpu_yield_calls],[400]*8+[1]*7)
        for row in runtime.gpu_yield_calls:
            self.assertLess(row['began_monotonic_s'],row['synchronized_monotonic_s'])
            self.assertLess(row['synchronized_monotonic_s'],row['ended_monotonic_s'])
            self.assertAlmostEqual(row['elapsed_s'],.004)
            self.assertAlmostEqual(row['sleep_elapsed_s'],.002)

    def test_two_layer_groups_preserve_output_and_yield_more_often(self):
        ns,clock,cuda=runtime_methods('_install_gpu_yield_hooks')
        runtime,layers=runtime_fixture(interval=2)
        ns['_install_gpu_yield_hooks'](runtime)
        self.assertEqual([i for i,layer in enumerate(layers) if layer.hook],list(range(1,32,2)))
        output=(object(),)
        for length in (400,)+((1,)*7):
            hidden=NS(ndim=3,shape=(1,length,4096))
            for layer in layers:
                if layer.hook:self.assertIsNone(layer.hook(layer,(hidden,),output))
        self.assertEqual(cuda.synchronize.call_count,23)
        self.assertEqual(clock.sleep.call_count,23)
        self.assertEqual([r['phase'] for r in runtime.gpu_yield_calls],['prefill']*16+['decode']*7)

    def test_wrong_architecture_or_hidden_shape_fails_explicitly(self):
        ns, _, cuda = runtime_methods('_install_gpu_yield_hooks')
        for layers in ([],[LlamaDecoderLayer()]*31,[NS()]*32):
            runtime,_ = runtime_fixture(layers=layers)
            with self.assertRaisesRegex(RuntimeError,'actual Llama decoder'):
                ns['_install_gpu_yield_hooks'](runtime)
            self.assertEqual(runtime.hooks,[])
        runtime,layers = runtime_fixture()
        ns['_install_gpu_yield_hooks'](runtime)
        with self.assertRaisesRegex(RuntimeError,'hidden-state shape'):
            layers[3].hook(layers[3],(NS(ndim=2,shape=(1,4096)),),object())
        cuda.synchronize.assert_not_called()

    def test_registration_failure_removes_previously_installed_hooks(self):
        ns, _, _ = runtime_methods('_install_gpu_yield_hooks')
        runtime,layers = runtime_fixture()
        layers[11].fail=True
        with self.assertRaisesRegex(RuntimeError,'registration failure'):
            ns['_install_gpu_yield_hooks'](runtime)
        layers[3].handle.remove.assert_called_once()
        layers[7].handle.remove.assert_called_once()
        self.assertEqual(runtime.hooks,[])

    def test_constructor_rejects_non_protocol_intervals_before_loading(self):
        ns, _, _ = runtime_methods('__init__')
        for interval in (-1,1,3,8,4.,True,None):
            with self.subTest(interval=interval),self.assertRaisesRegex(ValueError,'gpu_yield_layers'):
                ns['__init__'](NS(),gpu_yield_layers=interval)

    def test_vision_timing_includes_original_transfer_interval(self):
        ns, clock, _ = runtime_methods('_vision_input','_vision_output')
        ns['torch'].bfloat16='bf16'
        feature = MagicMock()
        feature.shape=(3,256,4096)
        transferred=object()
        feature.to.return_value=transferred
        target=NS(device='cuda:0',dtype='bf16')
        runtime=NS(vision_calls=[],model=NS(projector=NS(parameters=lambda:iter([target]))))
        inputs = MagicMock()
        inputs.to.return_value='cpu tensor'
        self.assertEqual(ns['_vision_input'](runtime,None,(inputs,17)),('cpu tensor',17))
        self.assertEqual(ns['_vision_output'](runtime,None,(),[feature]),[transferred])
        row=runtime.vision_calls[0]
        self.assertEqual(row['began_monotonic_s'],100.)
        self.assertEqual(row['ended_monotonic_s'],100.002)
        self.assertAlmostEqual(row['elapsed_s_including_transfer'],.002)
        self.assertEqual(row['feature_shapes'],[[3,256,4096]])
        inputs.to.assert_called_once_with(device='cpu',dtype='bf16')
        feature.to.assert_called_once_with(device='cuda:0',dtype='bf16')

    def test_worker_default_and_opt_in_are_forwarded_without_model_loading(self):
        for interval in (None,2,4):
            seen=[]
            class Runtime:
                metadata={}
                def __init__(self,**kwargs): seen.append(kwargs)
                def load(self): pass
            fake=ModuleType('uav_nav.openfly_runtime')
            fake.OpenFlyRuntime=Runtime
            fake.save_json=lambda *args:None
            with self.subTest(interval=interval),tempfile.TemporaryDirectory() as folder,contextlib.ExitStack() as stack:
                args=['worker','--output',str(Path(folder)/'worker')]
                if interval is not None:args+=['--gpu-yield-layers',str(interval)]
                stack.enter_context(patch.dict(sys.modules,{'uav_nav.openfly_runtime':fake}))
                stack.enter_context(patch.dict(os.environ))
                stack.enter_context(patch.object(sys,'path',list(sys.path)))
                stack.enter_context(patch.object(sys,'argv',args))
                stack.enter_context(patch.object(sys,'stdin',io.StringIO('{"op":"shutdown","id":"done"}\n')))
                stdout=stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                spec=importlib.util.spec_from_file_location('gpu_yield_worker',ROOT/'scripts/openfly_worker.py')
                worker=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(worker)
                self.assertEqual(worker.main(),0)
                self.assertEqual([json.loads(row)['event'] for row in stdout.getvalue().splitlines()],['ready','stopped'])
            self.assertEqual(seen[0]['gpu_yield_layers'],interval or 0)


if __name__=='__main__':unittest.main()

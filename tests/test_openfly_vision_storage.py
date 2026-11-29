"""CPU checkpoint-storage checks on tiny tensors; never load the real model."""
import ast
import contextlib
import gc
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def storage_namespace(torch=None):
    tree = ast.parse((ROOT/'src/uav_nav/openfly_runtime.py').read_text())
    names = {'_storage_process_memory','_checkpoint_mappings','_cpu_tensor_sha256','mmap_cpu_vision_weights'}
    functions = [node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    namespace = dict(Path=Path,json=json,hashlib=hashlib,gc=gc,torch=torch)
    exec(compile(ast.Module(body=functions,type_ignores=[]),'<vision storage>','exec'),namespace)
    return namespace


class VisionStorageDispatchTests(unittest.TestCase):
    def test_constructor_default_preserves_copy_and_mmap_rejects_cuda_before_loading(self):
        tree = ast.parse((ROOT/'src/uav_nav/openfly_runtime.py').read_text())
        cls = next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='OpenFlyRuntime')
        init = next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='__init__')
        defaults = dict(zip((arg.arg for arg in init.args.kwonlyargs),init.args.kw_defaults))
        self.assertEqual(ast.literal_eval(defaults['vision_storage']),'copy')
        namespace = {'MODEL_DIR':None}
        exec(compile(ast.Module(body=[init],type_ignores=[]),'<runtime storage validation>','exec'),namespace)
        for device,storage in (('cuda','mmap'),('cpu','guess')):
            with self.subTest(device=device,storage=storage),self.assertRaisesRegex(ValueError,'CPU-only mmap'):
                namespace['__init__'](NS(),vision_device=device,vision_storage=storage)

    def test_worker_forwards_explicit_mmap_and_default_copy(self):
        for storage in (None,'mmap'):
            seen = []
            class Runtime:
                def __init__(self,**kwargs):
                    seen.append(kwargs)
                    self.metadata = {'vision_storage_requested':kwargs['vision_storage']}
                def load(self): pass
            module = ModuleType('uav_nav.openfly_runtime')
            module.OpenFlyRuntime = Runtime;module.save_json = lambda *args:None
            with self.subTest(storage=storage),tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
                argv = ['worker','--output',str(Path(directory)/'worker')]
                if storage: argv += ['--vision-storage',storage]
                stack.enter_context(patch.dict(sys.modules,{'uav_nav.openfly_runtime':module}))
                stack.enter_context(patch.object(sys,'path',list(sys.path)))
                stack.enter_context(patch.object(sys,'argv',argv))
                stack.enter_context(patch.object(sys,'stdin',io.StringIO('{"op":"shutdown","id":"done"}\n')))
                output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                spec = importlib.util.spec_from_file_location('storage_worker',ROOT/'scripts/openfly_worker.py')
                worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
                self.assertEqual(worker.main(),0)
                ready = json.loads(output.getvalue().splitlines()[0])
            self.assertEqual(seen[0]['vision_storage'],storage or 'copy')
            self.assertEqual(ready['metadata']['vision_storage_requested'],storage or 'copy')


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                     'Tiny mmap test requires existing model environment; no weights are loaded')
class CpuVisionMmapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from safetensors.torch import save_file
        cls.torch,cls.save_file = torch,staticmethod(save_file)

    def fixture(self,directory):
        torch = self.torch
        torch.manual_seed(42)
        module = torch.nn.Sequential(torch.nn.Linear(4,3,dtype=torch.bfloat16),
                                     torch.nn.LayerNorm(3,dtype=torch.bfloat16)).eval()
        values = {'vision_backbone.'+name:value.detach().clone() for name,value in module.state_dict().items()}
        values['language_model.unused'] = torch.ones(2,dtype=torch.bfloat16)
        self.save_file(values,str(Path(directory)/'tiny.safetensors'))
        (Path(directory)/'config.json').write_text('{"fixture":true}\n')
        return module,storage_namespace(torch)

    def test_strict_mapping_preserves_every_byte_output_dtype_and_actual_file_backing(self):
        torch = self.torch
        with tempfile.TemporaryDirectory() as directory:
            module,namespace = self.fixture(directory)
            inputs = torch.arange(8,dtype=torch.bfloat16).reshape(2,4)
            with torch.inference_mode(): before = module(inputs).clone()
            original = {name:value.clone() for name,value in module.state_dict().items()}
            grad = {name:value.requires_grad for name,value in module.named_parameters()}
            evidence = namespace['mmap_cpu_vision_weights'](module,directory)
            self.assertEqual(evidence['tensor_count'],len(original))
            self.assertEqual(evidence['tensor_bytes'],sum(value.numel()*value.element_size() for value in original.values()))
            self.assertEqual(evidence['original_tensor_digest_sha256'],evidence['mapped_tensor_digest_sha256'])
            self.assertTrue(evidence['byte_identity_verified'])
            self.assertTrue(evidence['all_tensor_pointers_checkpoint_mapped'])
            self.assertTrue(evidence['all_tensor_file_offsets_verified'])
            self.assertFalse(evidence['checkpoint_index']['present'])
            self.assertTrue(evidence['checkpoint_mappings'])
            self.assertEqual(evidence['shards'][0]['sha256'],hashlib.sha256((Path(directory)/'tiny.safetensors').read_bytes()).hexdigest())
            self.assertIn('pss_anon_bytes',evidence['memory_before'])
            self.assertIn('pss_file_bytes',evidence['memory_after'])
            for name,tensor in module.state_dict().items():
                self.assertEqual(tensor.dtype,torch.bfloat16)
                self.assertEqual(tensor.device.type,'cpu')
                self.assertTrue(torch.equal(tensor,original[name]))
                pointer = tensor.data_ptr()
                self.assertTrue(any(row['begin'] <= pointer < row['end'] for row in evidence['checkpoint_mappings']))
            self.assertEqual({name:value.requires_grad for name,value in module.named_parameters()},grad)
            with torch.inference_mode(): self.assertTrue(torch.equal(module(inputs),before))

    def test_bad_tensor_bytes_or_unproven_mapping_fail_before_parameter_assignment(self):
        torch = self.torch
        for kind in ('bytes','mapping','offset'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                module,namespace = self.fixture(directory)
                if kind == 'bytes':
                    with torch.no_grad(): next(module.parameters()).add_(1.)
                elif kind == 'mapping':
                    namespace['_checkpoint_mappings'] = lambda paths:[]
                else:
                    original_mappings = namespace['_checkpoint_mappings']
                    namespace['_checkpoint_mappings'] = lambda paths:[
                        {**row,'file_offset_bytes':row['file_offset_bytes']+1}
                        for row in original_mappings(paths)]
                pointers = {name:value.data_ptr() for name,value in module.state_dict().items()}
                expected = {'bytes':'bytes differ','mapping':'not backed','offset':'mmap offset differs'}[kind]
                with self.assertRaisesRegex(ValueError,expected):
                    namespace['mmap_cpu_vision_weights'](module,directory)
                self.assertEqual({name:value.data_ptr() for name,value in module.state_dict().items()},pointers)

    def test_existing_checkpoint_index_must_name_the_exact_vision_tensor_shards(self):
        for kind in ('valid','wrong_shard','missing_tensor','extra_tensor'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                module,namespace = self.fixture(directory)
                weights = {'vision_backbone.'+name:'tiny.safetensors' for name in module.state_dict()}
                first = next(iter(weights))
                if kind == 'wrong_shard': weights[first] = 'other.safetensors'
                elif kind == 'missing_tensor': weights.pop(first)
                elif kind == 'extra_tensor': weights['vision_backbone.not_present'] = 'tiny.safetensors'
                index = Path(directory)/'model.safetensors.index.json'
                index.write_text(json.dumps({'weight_map':weights}))
                pointers = {name:value.data_ptr() for name,value in module.state_dict().items()}
                if kind == 'valid':
                    evidence = namespace['mmap_cpu_vision_weights'](module,directory)
                    self.assertEqual(evidence['checkpoint_index'],{'present':True,'path':str(index),
                        'sha256':hashlib.sha256(index.read_bytes()).hexdigest(),
                        'verified_vision_tensor_count':len(weights)})
                else:
                    with self.assertRaisesRegex(ValueError,'checkpoint index|index and mapped'):
                        namespace['mmap_cpu_vision_weights'](module,directory)
                    self.assertEqual({name:value.data_ptr() for name,value in module.state_dict().items()},pointers)


if __name__=='__main__':
    unittest.main()

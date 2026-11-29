"""Exercise real cache-release method and worker with fake CUDA/model; no torch import."""
import ast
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


ROOT=Path(__file__).resolve().parents[1]


def cache_method(trace):
    """Compile the production method alone, avoiding model-environment imports."""
    tree=ast.parse((ROOT/'src/uav_nav/openfly_runtime.py').read_text())
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='OpenFlyRuntime')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='release_startup_cache')
    cuda=MagicMock()
    cuda.memory_allocated.side_effect=[4000,4000]
    cuda.memory_reserved.side_effect=[4500,4000]
    cuda.synchronize.side_effect=lambda:trace.append('synchronize')
    cuda.empty_cache.side_effect=lambda:trace.append('empty_cache')
    collect=MagicMock(side_effect=lambda:trace.append('gc') or 3)
    namespace={'torch':NS(cuda=cuda),'gc':NS(collect=collect),
               'time':NS(monotonic=MagicMock(side_effect=[10.,10.25]))}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<runtime cache method>','exec'),namespace)
    return namespace['release_startup_cache'],cuda,collect


class WorkerCacheTests(unittest.TestCase):
    def test_release_runs_once_and_preserves_live_parameters(self):
        trace=[];method,cuda,collect=cache_method(trace)
        parameter=object();runtime=NS(_startup_cache_released=False,model=NS(parameter=parameter))
        result=method(runtime)
        self.assertEqual(result['before'],{'allocated_bytes':4000,'reserved_bytes':4500})
        self.assertEqual(result['after'],{'allocated_bytes':4000,'reserved_bytes':4000})
        self.assertEqual(result['released_reserved_bytes'],500)
        self.assertEqual(result['elapsed_s'],.25);self.assertEqual(result['gc_collected'],3)
        self.assertEqual(trace,['synchronize','gc','empty_cache','synchronize'])
        self.assertIsNone(method(runtime));cuda.empty_cache.assert_called_once();collect.assert_called_once()
        self.assertIs(runtime.model.parameter,parameter)

    def test_worker_persists_first_release_and_emits_unchanged_actions_only_after_release(self):
        trace=[];method,cuda,_=cache_method(trace)
        class Runtime:
            release_startup_cache=method
            def __init__(self,**kwargs):self._startup_cache_released=False;self.metadata={'fixture':True}
            def load(self):trace.append('load')
            def infer(self,instruction,images,output,**kwargs):
                trace.append('infer_'+output.name);output.mkdir()
                result={'passed':True,'action_id':9,'action_tokens':[31999,31744],
                        'raw_action':[0.,9.,0.,0.,0.,0.,0.,0.],'instruction':instruction}
                save(output/'result.json',result)
                return result
        def save(path,value):path.write_text(json.dumps(value))
        fake=ModuleType('uav_nav.openfly_runtime');fake.OpenFlyRuntime=Runtime;fake.save_json=save
        requests=[{'id':name,'op':'infer','instruction':'Fly forward.','images':['a','b','c']}
                  for name in ('baseline','step_0')]+[{'id':'close','op':'shutdown'}]
        with tempfile.TemporaryDirectory() as folder,patch.dict(sys.modules,{'uav_nav.openfly_runtime':fake}), \
                patch.dict(os.environ),patch.object(sys,'path',list(sys.path)):
            output=Path(folder)/'model'
            spec=importlib.util.spec_from_file_location('worker_cache_fixture',ROOT/'scripts/openfly_worker.py')
            worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
            stdout=io.StringIO()
            with patch.object(sys,'argv',['worker','--output',str(output)]), \
                    patch.object(sys,'stdin',io.StringIO(''.join(json.dumps(r)+'\n' for r in requests))), \
                    patch.object(sys,'stdout',stdout):
                self.assertEqual(worker.main(),0)
            messages=[json.loads(line) for line in stdout.getvalue().splitlines()]
            results=[message['result'] for message in messages if message['event']=='result']
            self.assertEqual(len(results),2)
            self.assertIn('startup_cache_release',results[0]);self.assertNotIn('startup_cache_release',results[1])
            for name,result in zip(('baseline','step_0'),results):
                self.assertEqual(json.loads((output/name/'result.json').read_text()),result)
                self.assertEqual(result['action_id'],9)
                self.assertEqual(result['action_tokens'],[31999,31744])
                self.assertEqual(result['raw_action'],[0.,9.,0.,0.,0.,0.,0.,0.])
            self.assertEqual(trace,['load','infer_baseline','synchronize','gc','empty_cache','synchronize','infer_step_0'])
            cuda.empty_cache.assert_called_once()
            self.assertEqual(messages[-1]['event'],'stopped')


if __name__=='__main__':unittest.main()

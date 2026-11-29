"""Published profile selection and actual HF decoding on CPU; no model loading."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from uav_nav.openfly_actions import decode_details


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99'


def normalization_selector():
    """Execute the production pure helper without importing CUDA/model packages."""
    tree = ast.parse((ROOT/'src/uav_nav/openfly_runtime.py').read_text())
    function = next(node for node in tree.body if isinstance(node,ast.FunctionDef)
                    and node.name == 'action_normalization_profile')
    namespace = dict(Path=Path,json=json,math=math,hashlib=hashlib)
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<normalization selector>','exec'),namespace)
    return namespace[function.name]


def predict_action_cpu(config, tokens, key):
    """Run the production HF predict_action's real NumPy de-tokenization path."""
    tree = ast.parse((ROOT/'src/uav_nav/openfly_hf/modeling_prismatic.py').read_text())
    cls = next(node for node in tree.body if isinstance(node,ast.ClassDef)
               and node.name == 'OpenVLAForActionPrediction')
    method = next(node for node in cls.body if isinstance(node,ast.FunctionDef)
                  and node.name == 'predict_action')
    # Annotations reference torch classes, but tensor generation is replaced
    # by a CPU array containing the exact archived/generated token sequence.
    method.returns = None
    for arg in method.args.args+method.args.kwonlyargs:
        arg.annotation = None
    if method.args.kwarg:
        method.args.kwarg.annotation = None
    namespace = {'np':np,'torch':NS(all=np.all)}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<HF action decode>','exec'),namespace)
    class CPUArray:
        def __init__(self, array): self.array = np.asarray(array)
        def __getitem__(self, index): return CPUArray(self.array[index])
        def cpu(self): return self
        def numpy(self): return self.array
    model = NS(vocab_size=config['text_config']['vocab_size']-config['pad_to_multiple_of'],
        bin_centers=(np.linspace(-1,1,config['n_action_bins'])[:-1]
                     +np.linspace(-1,1,config['n_action_bins'])[1:])/2,
        get_action_dim=lambda _:8,
        get_action_stats=lambda selected:config['norm_stats'][selected]['action'],
        generate=lambda *args,**kwargs:CPUArray([[1,29871]+tokens]))
    return namespace['predict_action'](model,input_ids=np.array([[1,29871]]),unnorm_key=key,do_sample=False)


@unittest.skipUnless((MODEL/'config.json').is_file(), 'The public OpenFly-Agent weights are not downloaded')
class UnnormProfileTests(unittest.TestCase):
    def setUp(self):
        self.select = normalization_selector()
        self.config = json.loads((MODEL/'config.json').read_text())

    def test_default_profile_is_unchanged_and_new_profile_is_bound_to_published_config(self):
        baseline = self.select(MODEL,self.config['norm_stats'])
        self.assertEqual(baseline['unnorm_key'],'vlnv1')
        self.assertEqual(baseline['active_dimensions'],[0,1,2,3])
        vertical = self.select(MODEL,self.config['norm_stats'],'vlnv11')
        self.assertEqual(vertical['active_dimensions'],[0,1,2,3,4,5])
        self.assertEqual(vertical['config_sha256'],hashlib.sha256((MODEL/'config.json').read_bytes()).hexdigest())
        for field in ('q01','q99','mask'):
            self.assertEqual(vertical[field][:4],baseline[field][:4])
        self.assertEqual(vertical['q99'][4:6],[2.,2.])

    def test_a_climb_token_reads_stop_under_vlnv1_and_climb_under_vlnv11(self):
        tokens = [31999,31999,31999,31999,31744,31999,31999,31999]
        baseline = predict_action_cpu(self.config,tokens,'vlnv1')
        expected = [0.0019607843137254832,0.01764705882352935,
                    0.02941176470588225,0.02941176470588225,0.,0.,0.,0.]
        np.testing.assert_array_equal(baseline,expected)
        old = decode_details(baseline,protocol='official_eval_v1')
        self.assertTrue(old['fallback_to_stop'])
        current = decode_details(predict_action_cpu(self.config,tokens,'vlnv11'),protocol='official_eval_v1')
        self.assertEqual(current['standard_action_id'],4)
        self.assertFalse(current['fallback_to_stop'])

    def test_up_down_turns_forward_and_explicit_stop_keep_official_dictionary(self):
        # Encode canonical component amplitudes using the published profile,
        # then use the unchanged HF function and unchanged action dictionary.
        dimensions = {0:(0,1.),1:(1,3.),2:(2,15.),3:(3,15.),4:(4,2.),5:(5,2.),8:(1,6.),9:(1,9.)}
        high = self.config['norm_stats']['vlnv11']['action']['q99']
        centers = (np.linspace(-1,1,256)[:-1]+np.linspace(-1,1,256)[1:])/2
        for action,(dimension,amplitude) in dimensions.items():
            with self.subTest(action=action):
                tokens = [31999]*8
                normalized = 2.*amplitude/high[dimension]-1.
                index = int(np.abs(centers-normalized).argmin())
                tokens[dimension] = 32000-index-1
                vertical = decode_details(predict_action_cpu(self.config,tokens,'vlnv11'),protocol='official_eval_v1')
                self.assertEqual(vertical['standard_action_id'],action)
                self.assertFalse(vertical['fallback_to_stop'])
                if action not in (4,5):
                    baseline = decode_details(predict_action_cpu(self.config,tokens,'vlnv1'),protocol='official_eval_v1')
                    self.assertEqual(baseline['standard_action_id'],action)
                if action == 0:
                    self.assertEqual(vertical['stop_origin'],'explicit')

    def test_missing_unpublished_mutated_and_incompatible_profiles_are_rejected(self):
        for key in ('vln_norm','vlnv20','guessed',None):
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.select(MODEL,self.config['norm_stats'],key)
        changed = json.loads(json.dumps(self.config['norm_stats']))
        changed['vlnv11']['action']['q99'][4] = 3.
        with self.assertRaisesRegex(ValueError,'differ from the published'):
            self.select(MODEL,changed,'vlnv11')
        for mutate in (
            lambda c:c['norm_stats'].pop('vlnv11'),
            lambda c:c['norm_stats']['vlnv11']['action']['q99'].__setitem__(1,6.),
            lambda c:c['norm_stats']['vlnv11']['action']['q99'].__setitem__(4,3.),
            lambda c:c['norm_stats']['vlnv11']['action']['mask'].__setitem__(5,False),
            lambda c:c['norm_stats']['vlnv11']['action']['q99'].__setitem__(6,5.),
            lambda c:c['norm_stats']['vlnv11']['action']['q99'].__setitem__(0,float('nan')),
        ):
            value = json.loads(json.dumps(self.config)); mutate(value)
            with tempfile.TemporaryDirectory() as directory:
                (Path(directory)/'config.json').write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    self.select(directory,value['norm_stats'],'vlnv11')

    def test_worker_cli_selects_one_startup_profile_and_keeps_it_in_ready_and_each_result(self):
        for key in (None,'vlnv11'):
            with self.subTest(key=key):
                selected = key or 'vlnv1'
                seen = []
                profile = self.select(MODEL,self.config['norm_stats'],selected)
                class Runtime:
                    def __init__(self,**kwargs):
                        seen.append(kwargs)
                        self.metadata = {'unnorm_key':kwargs['unnorm_key'],'action_normalization':profile}
                    def load(self): pass
                    def release_startup_cache(self): return None
                    def infer(self,*args,**kwargs):
                        return {**self.metadata,'passed':True}
                module = ModuleType('uav_nav.openfly_runtime')
                module.OpenFlyRuntime = Runtime
                module.save_json = lambda *args:None
                requests = [{'op':'infer','id':'step','instruction':'fixture','images':['a']*3},
                            {'op':'shutdown','id':'done'}]
                with tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
                    argv = ['worker','--output',str(Path(directory)/'worker')]
                    if key is not None: argv += ['--unnorm-key',key]
                    stack.enter_context(patch.dict(sys.modules,{'uav_nav.openfly_runtime':module}))
                    stack.enter_context(patch.dict(os.environ))
                    stack.enter_context(patch.object(sys,'path',list(sys.path)))
                    stack.enter_context(patch.object(sys,'argv',argv))
                    stack.enter_context(patch.object(sys,'stdin',io.StringIO(''.join(json.dumps(r)+'\n' for r in requests))))
                    output = stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    spec = importlib.util.spec_from_file_location('profile_worker',ROOT/'scripts/openfly_worker.py')
                    worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
                    self.assertEqual(worker.main(),0)
                    messages = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual(seen[0]['unnorm_key'],selected)
                self.assertEqual(messages[0]['metadata']['action_normalization'],profile)
                self.assertEqual(messages[1]['result']['unnorm_key'],selected)
                self.assertEqual(messages[1]['result']['action_normalization'],profile)


if __name__ == '__main__':
    unittest.main()

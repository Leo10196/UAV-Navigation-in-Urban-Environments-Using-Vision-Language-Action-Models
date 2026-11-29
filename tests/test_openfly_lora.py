"""LoRA layers and Exp04 adapter loading on a tiny CPU model; no weights or trainer."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

AVAILABLE = importlib.util.find_spec('torch') is not None and importlib.util.find_spec('safetensors') is not None
ROOT = Path(__file__).resolve().parents[1]
RELEASED = ROOT/'artifacts/openfly-episodes-v1/adapter.json'
NORMALIZATION = {'protocol': 'published_stats_v1', 'unnorm_key': 'vlnv11'}


@unittest.skipUnless(AVAILABLE, 'Requires the model venv torch/safetensors')
class LoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from safetensors.torch import save_file
        from uav_nav import openfly_lora
        cls.torch, cls.lora, cls.save_file = torch, openfly_lora, staticmethod(save_file)

    def tiny_model(self):
        nn = self.torch.nn
        model = nn.Module()
        model.language_model = nn.Module()
        model.language_model.model = nn.Module()
        model.language_model.model.layers = nn.ModuleList()
        for _ in range(32):
            layer = nn.Module()
            layer.self_attn, layer.mlp = nn.Module(), nn.Module()
            for parent, names in ((layer.self_attn, ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                                  (layer.mlp, ('gate_proj', 'up_proj', 'down_proj'))):
                for name in names:
                    linear = nn.Linear(2, 2, bias=False)
                    with self.torch.no_grad():
                        linear.weight.fill_(.125)
                    setattr(parent, name, linear)
            model.language_model.model.layers.append(layer)
        return model

    def metadata(self):
        lora = self.lora
        return {'format': 'openfly_language_lora_v2', 'base_revision': lora.BASE_REVISION,
                'target_scope': 'language_all_linear', 'rank': 8, 'alpha': 16, 'lora_dropout': 0., 'history_frames': 3,
                'unnorm_key': 'vlnv11', 'action_normalization': NORMALIZATION, 'precision_requested': 'nf4',
                'vision_device': 'cpu', 'teacher_protocol': lora.SCENARIO_TEACHER_PROTOCOL,
                'scenario_id': 'town10hd-ep-e1e2-020', 'input_protocol': 'published_hf', **lora.INPUTS,
                'execution_protocol': 'official_step_v1', 'action_execution_spec': lora.execution_spec('official_step_v1'),
                'task_observation_policy': 'action_start_v1', 'label_application_protocol': 'approved_action_endpoint_v1',
                'smoke_only': False, 'qualification_allowed': False, 'navigation_validated': False}

    def runtime(self, **changes):
        return NS(**{'model': self.tiny_model(), 'model_dir': Path('/fixture')/self.lora.BASE_REVISION,
                     'unnorm_key': 'vlnv11', 'precision': 'nf4', 'vision_device': 'cpu',
                     'metadata': {'action_normalization': NORMALIZATION}, **changes})

    def write(self, folder, meta):
        torch, lora = self.torch, self.lora
        model = self.tiny_model()
        lora.attach_lora(model)
        with torch.no_grad():
            for name, value in model.named_parameters():
                if name.endswith('.lora_B'):
                    value.fill_(.25)
        folder.mkdir()
        self.save_file(lora.adapter_state(model), str(folder/'adapter.safetensors'))
        (folder/'adapter.json').write_text(json.dumps(meta))
        return model

    def test_a_layer_adds_the_scaled_low_rank_residual_to_its_frozen_base(self):
        torch = self.torch
        layer = self.lora.LoRALinear(torch.nn.Linear(2, 2, bias=False), rank=4, alpha=8)
        with torch.no_grad():
            layer.lora_A.fill_(.25)
            layer.lora_B.fill_(.5)
        x = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        expected = layer.base(x) + (((x.float() @ layer.lora_A.T) @ layer.lora_B.T) * layer.scale)
        self.assertTrue(torch.equal(layer(x), expected))
        self.assertEqual(set(layer.state_dict()), {'base.weight', 'lora_A', 'lora_B'})
        self.assertFalse(layer.base.weight.requires_grad)

    def test_training_dropout_affects_only_the_residual(self):
        torch = self.torch
        layer = self.lora.LoRALinear(torch.nn.Linear(2, 2, bias=False), rank=4, alpha=8, lora_dropout=.5)
        with torch.no_grad():
            layer.base.weight.fill_(.25)
            layer.lora_A.copy_(torch.tensor([[1., 0.], [0., 1.], [0., 0.], [0., 0.]]))
            layer.lora_B.copy_(torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]]))
        x = torch.ones(32, 2)
        layer.train()
        torch.manual_seed(81)
        actual = layer(x)
        self.assertEqual(set((actual - layer.base(x)).detach().flatten().tolist()), {0., 4.})
        for p in (-.01, 1., float('nan'), True, '.05'):
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.lora.metadata_lora_dropout({'lora_dropout': p})

    def test_an_exp04_adapter_loads_into_all_224_linear_layers(self):
        torch, lora = self.torch, self.lora
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'adapter'
            trained = self.write(folder, self.metadata())
            runtime = self.runtime()
            meta = lora.load_adapter(runtime, folder)
            modules = [m for m in runtime.model.modules() if isinstance(m, lora.LoRALinear)]
            self.assertEqual(len(modules), 224)
            self.assertTrue(all(not m.training for m in runtime.model.modules()))
            expected = lora.adapter_state(trained)
            self.assertEqual(len(expected), 448)
            self.assertTrue(all(torch.equal(v, lora.adapter_state(runtime.model)[k]) for k, v in expected.items()))
            self.assertEqual(meta['input_protocol'], 'published_hf')
            lora.validate_inference_inputs(meta, prompt_protocol='eval_raw', image_channel_order='bgr_as_rgb',
                                           decoding_protocol='official_eval_v1')
            with self.assertRaises(ValueError):
                lora.validate_inference_inputs(meta, prompt_protocol='eval_raw', image_channel_order='rgb',
                                               decoding_protocol='official_eval_v1')

    def test_an_adapter_of_another_contract_or_runtime_is_refused_before_its_weights_load(self):
        lora = self.lora
        changes = [({'teacher_protocol': 'other_teacher_v1'}, {}), ({'image_channel_order': 'rgb'}, {}),
                   ({'task_observation_policy': 'stop_then_infer_v1'}, {}), ({'smoke_only': True}, {}),
                   ({'execution_protocol': 'microstep_v1'}, {}), ({}, {'unnorm_key': 'vlnv1'}),
                   ({}, {'precision': 'bf16'}), ({}, {'metadata': {'action_normalization': {}}})]
        for meta_change, runtime_change in changes:
            with self.subTest(meta=meta_change, runtime=runtime_change), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)/'adapter'
                self.write(folder, {**self.metadata(), **meta_change})
                runtime = self.runtime(**runtime_change)
                with self.assertRaises(ValueError):
                    lora.load_adapter(runtime, folder)
                self.assertFalse(any(isinstance(m, lora.LoRALinear) for m in runtime.model.modules()))

    @unittest.skipUnless(RELEASED.is_file(), 'The released adapter is not on this machine')
    def test_the_released_adapter_meets_the_contract(self):
        meta = json.loads(RELEASED.read_text())
        self.assertIsNotNone(self.lora.metadata_scenario_contract(meta))
        self.assertEqual(self.lora.metadata_execution(meta)['execution_protocol'], 'official_step_v1')


if __name__ == '__main__':
    unittest.main()

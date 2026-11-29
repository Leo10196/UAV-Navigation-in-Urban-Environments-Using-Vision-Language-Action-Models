"""Tiny CPU backbones test the actual HF class without model/import side effects."""
import ast
from collections import OrderedDict
from functools import partial
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional, Tuple
import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest('Frame feature cache CPU tests require the existing Torch environment') from exc
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


class FakeBackbone(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.embed_dim = dimension
        self.weight = nn.Parameter(torch.tensor(1.))
        self.register_buffer('offset', torch.tensor(0.))
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.calls = 0

    def forward(self, image):
        return self.get_intermediate_layers(image)[0]

    def get_intermediate_layers(self, image, **_):
        self.calls += 1
        self.last_batch = image.shape[0]
        seed = image.sum((1, 2, 3)).reshape(-1, 1, 1) + self.weight + self.offset
        pattern = torch.arange(256 * self.embed_dim, dtype=image.dtype).reshape(1, 256, self.embed_dim)
        patches = seed + pattern
        prefix = seed * 7 + torch.arange(self.embed_dim, dtype=image.dtype).reshape(1, 1, -1)
        return ((patches, prefix),)


def backbone_class():
    path = ROOT / 'src/uav_nav/openfly_hf/modeling_prismatic.py'
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in ('PrismaticVisionBackbone', 'unpack_tuple', 'ls_apply_patch', '_ls_new_forward')]
    space = {'nn': nn, 'torch': torch, 'F': F, 'hashlib': hashlib, 'OrderedDict': OrderedDict,
             'partial': partial, 'Any': Any, 'Callable': Callable, 'List': List, 'Optional': Optional, 'Tuple': Tuple,
             'LayerScale': type('UnusedLayerScale', (nn.Module,), {}),
             'timm': SimpleNamespace(create_model=lambda name, **_: FakeBackbone(2 if name == 'dino' else 3))}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), space)
    return space['PrismaticVisionBackbone']


class FrameFeatureCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.Backbone = backbone_class()

    def model(self, enabled=False, training=False):
        model = self.Backbone(True, [224, 224], ['dino', 'siglip'], [None, None])
        model.train(training)
        model.set_frame_feature_cache(enabled)
        return model

    def frames(self, values=(1., 2., 3.), *, size=2, dtype=torch.float32):
        return torch.stack([torch.full((6, size, size), value, dtype=dtype) for value in values])

    def equal_bytes(self, left, right):
        self.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype))
            self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    def compare(self, reference, cached, frames):
        with torch.no_grad():
            left, right = reference(frames), cached(frames)
        self.equal_bytes(left, right)
        self.assertEqual(cached.featurizer.last_batch, 1)
        self.assertEqual(cached.fused_featurizer.last_batch, 1)
        return right

    def test_default_disabled_and_no_grad_required(self):
        model = self.model()
        self.assertFalse(model._frame_feature_cache_enabled)
        with torch.no_grad():
            model(self.frames((1., 1., 1.)))
        self.assertEqual(model.featurizer.calls, 3)
        self.assertFalse(model._frame_feature_cache)
        model.set_frame_feature_cache(True)
        model(self.frames((1., 1., 1.)))  # Grad-enabled eval must stay eager.
        self.assertEqual(model.featurizer.calls, 6)
        self.assertFalse(model._frame_feature_cache)

    def test_repeated_first_frame_rolling_and_role_change(self):
        reference, cached = self.model(), self.model(True)
        for values, calls in [((1., 1., 1.), 1), ((1., 1., 2.), 2),
                              ((1., 2., 3.), 3), ((2., 3., 4.), 4)]:
            outputs = self.compare(reference, cached, self.frames(values, dtype=torch.bfloat16))
            self.assertEqual(cached.featurizer.calls, calls)
            self.assertEqual(cached.fused_featurizer.calls, calls)
            self.assertEqual([list(x.shape) for x in outputs], [[1, 1, 5], [1, 1, 5], [1, 256, 5]])
        self.assertEqual(reference.featurizer.calls, 12)
        self.assertEqual(len(cached._frame_feature_cache), 3)

    def test_lru_eviction_and_new_tensor_with_same_bytes(self):
        reference, cached = self.model(), self.model(True)
        for values, calls in [((1., 2., 3.), 3), ((2., 3., 4.), 4), ((1., 3., 4.), 5)]:
            self.compare(reference, cached, self.frames(values))
            self.assertEqual(cached.featurizer.calls, calls)
        self.compare(reference, cached, self.frames((1., 3., 4.)).clone())
        self.assertEqual(cached.featurizer.calls, 5)
        self.assertEqual(len(cached._frame_feature_cache), 3)

    def test_actual_tensor_bytes_shape_and_dtype_are_keys(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.))
        self.compare(reference, cached, tensor)
        tensor[0, 0, 0, 0] += 1
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 2)
        self.compare(reference, cached, self.frames((1., 1., 1.), size=3))
        self.assertEqual(cached.featurizer.calls, 3)
        self.compare(reference, cached, self.frames((1., 1., 1.), dtype=torch.float64))
        self.assertEqual(cached.featurizer.calls, 4)

    def test_training_mode_and_grad_enabled_clear_cache(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.))
        self.compare(reference, cached, tensor)
        cached.train(); reference.train()
        self.assertFalse(cached._frame_feature_cache)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 4)
        self.assertFalse(cached._frame_feature_cache)
        cached.eval(); reference.eval()
        self.compare(reference, cached, tensor)
        cached(tensor)
        self.assertFalse(cached._frame_feature_cache)
        self.assertEqual(cached.featurizer.calls, 8)
        cached.featurizer.train()  # Direct child mode change must also bypass.
        with torch.no_grad():
            cached(tensor)
        self.assertFalse(cached._frame_feature_cache)
        self.assertEqual(cached.featurizer.calls, 11)

    def test_load_state_and_direct_child_weight_or_buffer_update(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.))
        self.compare(reference, cached, tensor)
        state = {name: value.clone() + 2 for name, value in reference.state_dict().items()}
        reference.load_state_dict(state); cached.load_state_dict(state)
        self.assertFalse(cached._frame_feature_cache)
        self.compare(reference, cached, tensor)
        child_state = {name: value.clone() + 3 for name, value in reference.featurizer.state_dict().items()}
        reference.featurizer.load_state_dict(child_state); cached.featurizer.load_state_dict(child_state)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 3)
        with torch.no_grad():
            reference.fused_featurizer.offset.add_(1); cached.fused_featurizer.offset.add_(1)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 4)

    def test_apply_and_backbone_instance_change_invalidate(self):
        reference, cached = self.model(), self.model(True)
        self.compare(reference, cached, self.frames((1., 1., 1.)))
        reference.double(); cached.double()
        self.assertFalse(cached._frame_feature_cache)
        self.compare(reference, cached, self.frames((1., 1., 1.), dtype=torch.float64))
        reference.featurizer = FakeBackbone(2).double().eval()
        cached.featurizer = FakeBackbone(2).double().eval()
        self.compare(reference, cached, self.frames((1., 1., 1.), dtype=torch.float64))
        self.assertEqual(cached.featurizer.calls, 1)

    def test_inference_mode_and_assign_load_are_safe(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.), dtype=torch.bfloat16)
        with torch.inference_mode():
            self.equal_bytes(reference(tensor), cached(tensor))
            self.equal_bytes(reference(tensor), cached(tensor))
        self.assertEqual(cached.featurizer.calls, 1)
        state = {name: value.clone() + 1 for name, value in reference.state_dict().items()}
        reference.load_state_dict(state, assign=True)
        cached.load_state_dict(state, assign=True)
        self.assertFalse(cached._frame_feature_cache)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 2)

    def test_forward_protocol_change_and_autocast_invalidate(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.))
        self.compare(reference, cached, tensor)
        original_reference, original_cached = reference.featurizer.forward, cached.featurizer.forward
        def mean_prefix(original):
            def changed(image):
                patches, _ = original(image)
                return patches, patches.mean(dim=1, keepdim=True)
            return changed
        reference.featurizer.forward = mean_prefix(original_reference)
        cached.featurizer.forward = mean_prefix(original_cached)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 2)
        reference.featurizer.forward = original_reference
        cached.featurizer.forward = original_cached
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 3)
        with torch.autocast('cpu', dtype=torch.bfloat16), torch.no_grad():
            self.equal_bytes(reference(tensor), cached(tensor))
        self.assertEqual(cached.featurizer.calls, 4)

    def test_clear_disable_and_returned_output_cannot_mutate_cached_tensors(self):
        reference, cached = self.model(), self.model(True)
        tensor = self.frames((1., 1., 1.))
        output = self.compare(reference, cached, tensor)
        output[0].zero_()
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 1)
        cached.clear_frame_feature_cache()
        self.assertFalse(cached._frame_feature_cache)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 2)
        cached.set_frame_feature_cache(False)
        self.compare(reference, cached, tensor)
        self.assertEqual(cached.featurizer.calls, 5)
        with self.assertRaises(ValueError):
            cached.set_frame_feature_cache(1)


if __name__ == '__main__':
    unittest.main()

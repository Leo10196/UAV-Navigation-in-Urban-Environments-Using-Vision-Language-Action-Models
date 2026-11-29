import types
import unittest
import numpy as np
from uav_nav.openfly_protocol import validate_input_protocol, vision_history_protocol, image_normalization_protocol
from uav_nav.openfly_prompt import format_prompt


class Patches(np.ndarray):
    def mean(self, dim, keepdim):
        return np.asarray(self).mean(axis=dim, keepdims=keepdim)


class InputProtocolTests(unittest.TestCase):
    def model(self, count=256):
        patches = np.arange(count*4).reshape(1,count,4).view(Patches)
        prefix = np.full((1,1,4), -100)
        feature = types.SimpleNamespace(forward=lambda _: (patches, prefix))
        return types.SimpleNamespace(vision_backbone=types.SimpleNamespace(featurizer=feature)), patches, prefix

    def test_history_uses_patch_mean_and_restores_original(self):
        model, patches, prefix = self.model()
        feature = model.vision_backbone.featurizer
        original = feature.forward
        with vision_history_protocol(model, 'train_aligned_v1'):
            current, history = feature.forward(None)
            self.assertIs(current, patches)
            np.testing.assert_array_equal(history, np.asarray(patches).mean(axis=1,keepdims=True))
            self.assertFalse(np.array_equal(history, prefix))
        self.assertIs(feature.forward, original)

    def test_failed_request_does_not_change_next_legacy_request(self):
        model, _, prefix = self.model(count=1)
        feature = model.vision_backbone.featurizer
        original = feature.forward
        with self.assertRaises(ValueError):
            with vision_history_protocol(model, 'train_aligned_v1'):
                feature.forward(None)
        self.assertIs(feature.forward, original)
        with vision_history_protocol(model, 'eval_raw'):
            self.assertIs(feature.forward(None)[1], prefix)

    def test_color_and_prompt_contract(self):
        with self.assertRaises(ValueError):
            validate_input_protocol('train_aligned_v1', 'bgr_as_rgb')
        self.assertEqual(validate_input_protocol('train_aligned_v1', 'rgb'), 'patch_mean')
        self.assertEqual(validate_input_protocol('train_llama2', 'rgb'), 'cls')
        self.assertEqual(format_prompt('Turn left.', 'train_aligned_v1'),
                         format_prompt('Turn left.', 'train_llama2'))
        with self.assertRaises(ValueError):
            validate_input_protocol('training_candidate_v1', 'bgr_as_rgb')
        self.assertEqual(validate_input_protocol('training_candidate_v1', 'rgb'), 'patch_mean')

    def test_candidate_pooling_and_normalization_restore_after_failure(self):
        model, patches, _ = self.model()
        original_forward = model.vision_backbone.featurizer.forward
        original_params = [{'sentinel': True}]
        processor = types.SimpleNamespace(image_processor=types.SimpleNamespace(tvf_normalize_params=original_params))
        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            with image_normalization_protocol(processor, 'training_candidate_v1'):
                with vision_history_protocol(model, 'training_candidate_v1'):
                    np.testing.assert_array_equal(model.vision_backbone.featurizer.forward(None)[1],
                                                  np.asarray(patches).mean(axis=1, keepdims=True))
                    raise RuntimeError('fixture failure')
        self.assertIs(model.vision_backbone.featurizer.forward, original_forward)
        self.assertIs(processor.image_processor.tvf_normalize_params, original_params)

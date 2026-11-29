"""Explicit input protocols; keep the pinned HF evaluation path reproducible."""
from contextlib import contextmanager

TRAIN_ALIGNED = 'train_aligned_v1'
TRAIN_CANDIDATE = 'training_candidate_v1'


def validate_input_protocol(prompt_protocol, image_channel_order):
    if prompt_protocol in (TRAIN_ALIGNED, TRAIN_CANDIDATE) and image_channel_order != 'rgb':
        raise ValueError(prompt_protocol + ' requires RGB inputs')
    return 'patch_mean' if prompt_protocol in (TRAIN_ALIGNED, TRAIN_CANDIDATE) else 'cls'


@contextmanager
def image_normalization_protocol(processor, prompt_protocol):
    """Training-source candidate only; retain persisted HF/legacy LoRA behavior."""
    if prompt_protocol != TRAIN_CANDIDATE:
        yield {'protocol': 'persisted_hf_v1'}
        return
    image_processor = processor.image_processor
    original = image_processor.tvf_normalize_params
    # Pinned training timm configurations: DINO ImageNet, SigLIP mean/std=.5.
    params = [{'mean': [.485, .456, .406], 'std': [.229, .224, .225], 'inplace': False},
              {'mean': [.5, .5, .5], 'std': [.5, .5, .5], 'inplace': False}]
    image_processor.tvf_normalize_params = params
    try:
        yield {'protocol': 'training_timm_v1', 'normalization': params,
               'boundary': 'Training source candidate, not a confirmed checkpoint/demo contract'}
    finally:
        image_processor.tvf_normalize_params = original


@contextmanager
def vision_history_protocol(model, prompt_protocol):
    """Average DINO history patches as in train/model/vision_backbone.py.

    The HF backbone uses prefix tokens for the two history frames and patches
    for the current frame. Replace only the returned prefix, then restore the
    original forward even on a failed inference. No parameters are changed.
    """
    if prompt_protocol not in (TRAIN_ALIGNED, TRAIN_CANDIDATE):
        yield
        return
    featurizer = model.vision_backbone.featurizer
    original = featurizer.forward

    def mean_history(*args, **kwargs):
        patches, prefix = original(*args, **kwargs)
        if patches.ndim != 3 or patches.shape[1] != 256:
            raise ValueError('Expected 256 DINO image patches for training history pooling')
        return patches, patches.mean(dim=1, keepdim=True)

    featurizer.forward = mean_history
    try:
        yield
    finally:
        featurizer.forward = original

"""LoRA adapters on the frozen OpenFly language model: attach, take their state, load and check an Exp04 adapter.

No base weights are updated or exported. An adapter carries adapter.json; the flight
runtime loads one only when that metadata matches the model, input and action
contract the adapter was trained under.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from .action_protocol import OFFICIAL, execution_spec

BASE_REVISION = '21dcce235f1f2d40fc23c76998051abc5434cc99'
# Recorded in every Exp04 adapter; the name stays as recorded.
SCENARIO_TEACHER_PROTOCOL = 'scenario_route_teacher_v1'
# The published Hugging Face input path: OpenCV BGR frames handed to PIL as RGB, the raw prompt, CLS pooling
# of the history frames, the persisted preprocessing and the official decoder.
INPUTS = {'prompt_protocol': 'eval_raw', 'image_channel_order': 'bgr_as_rgb', 'vision_history_pooling': 'cls',
          'image_normalization_protocol': 'persisted_hf_v1', 'decoding_protocol': 'official_eval_v1'}


def metadata_scenario_contract(meta):
    """A scenario route-teacher adapter: public weights, published HF input, vertical actions, frames at action start.

    Checks the model, input and action contract the flight runtime relies on; it grants no qualification.
    """
    if meta.get('teacher_protocol') != SCENARIO_TEACHER_PROTOCOL:
        return None
    expected = {'format': 'openfly_language_lora_v2', 'base_revision': BASE_REVISION,
                'target_scope': 'language_all_linear', 'rank': 8, 'alpha': 16, 'history_frames': 3,
                'input_protocol': 'published_hf', 'unnorm_key': 'vlnv11',
                'execution_protocol': 'official_step_v1', 'action_execution_spec': execution_spec('official_step_v1'),
                'precision_requested': 'nf4', 'vision_device': 'cpu',
                'task_observation_policy': 'action_start_v1', 'label_application_protocol': 'approved_action_endpoint_v1',
                'smoke_only': False, 'qualification_allowed': False, 'navigation_validated': False}
    if type(meta.get('rank')) is not int or type(meta.get('history_frames')) is not int:
        raise ValueError('Scenario adapter rank/history must be integers')
    for key, value in expected.items():
        if meta.get(key) != value or isinstance(meta.get(key), bool) != isinstance(value, bool):
            raise ValueError('Scenario adapter contract mismatch: ' + key)
    if not isinstance(meta.get('scenario_id'), str) or not meta['scenario_id']:
        raise ValueError('Scenario adapter must name its scenario')
    metadata_inputs(meta)
    return expected


def metadata_inputs(meta):
    """The adapter's input contract: the published Hugging Face path, each field stated."""
    if meta.get('input_protocol') != 'published_hf':
        raise ValueError('Unsupported adapter input protocol')
    for key, value in INPUTS.items():
        if meta.get(key) != value:
            raise ValueError('Adapter input contract mismatch: '+key)
    return {'input_protocol': 'published_hf', **INPUTS}


def validate_inference_inputs(meta, *, prompt_protocol, image_channel_order, decoding_protocol):
    expected = metadata_inputs(meta)
    requested = {'prompt_protocol': prompt_protocol, 'image_channel_order': image_channel_order,
                 'decoding_protocol': decoding_protocol}
    if any(expected[key] != value for key, value in requested.items()):
        raise ValueError('Inference request differs from the adapter training input contract')
    return expected


def metadata_lora_dropout(meta):
    """Training regularization; missing legacy metadata means no dropout."""
    probability = meta.get('lora_dropout', 0.)
    if (type(probability) not in (int, float) or not math.isfinite(probability)
            or not 0 <= probability < 1):
        raise ValueError('LoRA dropout must be finite and in [0, 1)')
    return float(probability)


class LoRALinear(nn.Module):
    def __init__(self, base, rank=4, alpha=8, *, lora_dropout=0.):
        super().__init__()
        if type(rank) is not int or rank not in (4, 8) or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError('Unsupported LoRA rank/alpha')
        self.base = base
        self.base.requires_grad_(False)
        self.scale = float(alpha) / rank
        self.lora_dropout = nn.Dropout(metadata_lora_dropout({'lora_dropout': lora_dropout}))
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        residual = (self.lora_dropout(x.float()) @ self.lora_A.T) @ self.lora_B.T
        result = self.base(x)
        return result + (residual * self.scale).to(result.dtype)


def projection_targets(model):
    """Every linear layer of the 32 Llama layers: q, k, v, o and the three MLP projections."""
    layers = model.language_model.model.layers
    if len(layers) != 32:
        raise ValueError('Adapter expects the pinned 32-layer Llama model')
    targets = []
    for layer in layers:
        targets.extend((layer.self_attn, name) for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'))
        targets.extend((layer.mlp, name) for name in ('gate_proj', 'up_proj', 'down_proj'))
    return targets


def attach_lora(model, rank=8, alpha=16, target_scope='language_all_linear', *, lora_dropout=0.):
    probability = metadata_lora_dropout({'lora_dropout': lora_dropout})
    if target_scope != 'language_all_linear':
        raise ValueError('Unsupported adapter target scope')
    targets=projection_targets(model)
    if any(isinstance(getattr(parent,name),LoRALinear) for parent,name in targets):
        raise ValueError('LoRA is already attached')
    model.requires_grad_(False)
    for parent,name in targets:
        setattr(parent,name,LoRALinear(getattr(parent,name),rank,alpha,lora_dropout=probability))
    return [p for n,p in model.named_parameters() if n.endswith(('.lora_A','.lora_B'))]


def metadata_execution(meta):
    """The official action scale: 3/6/9 m forward, 30 deg turns, 3 m climbs and descents."""
    if meta.get('execution_protocol') != OFFICIAL or meta.get('action_execution_spec') != execution_spec(OFFICIAL):
        raise ValueError('Adapter execution protocol/specification mismatch')
    return {'execution_protocol': OFFICIAL, 'action_execution_spec': execution_spec(OFFICIAL)}


def adapter_state(model):
    return {n:p.detach().cpu().contiguous() for n,p in model.named_parameters()
            if n.endswith(('.lora_A','.lora_B'))}


def load_adapter(runtime, directory):
    """Attach the adapter in directory to the loaded runtime after checking its metadata; return the metadata."""
    directory = Path(directory)
    meta = json.loads((directory/'adapter.json').read_bytes())
    if meta.get('smoke_only'):
        raise ValueError('Mechanics-only smoke adapter cannot be deployed')
    if meta.get('format') != 'openfly_language_lora_v2' or meta.get('target_scope') != 'language_all_linear':
        raise ValueError('Adapter format/target scope mismatch')
    if meta.get('base_revision') != runtime.model_dir.name:
        raise ValueError('Adapter base model/format mismatch')
    if meta.get('unnorm_key') != getattr(runtime, 'unnorm_key', None):
        raise ValueError('Adapter action normalization differs from runtime.unnorm_key')
    if metadata_scenario_contract(meta) is None:
        raise ValueError('Only an Exp04 scenario adapter can be loaded')
    meta.update(metadata_execution(meta), **metadata_inputs(meta))
    if (getattr(runtime, 'precision', None) != 'nf4' or getattr(runtime, 'vision_device', None) != 'cpu'
            or getattr(runtime, 'metadata', {}).get('action_normalization') != meta.get('action_normalization')):
        raise ValueError('Scenario adapter runtime precision/vision/action statistics mismatch')
    probability = metadata_lora_dropout(meta)
    state = load_file(str(directory/'adapter.safetensors'), device='cpu')
    attach_lora(runtime.model, meta['rank'], meta['alpha'], lora_dropout=probability)
    parameters = dict(runtime.model.named_parameters())
    expected = {n for n in parameters if n.endswith(('.lora_A', '.lora_B'))}
    if set(state) != expected or any(state[n].shape != parameters[n].shape or not torch.isfinite(state[n]).all()
                                     for n in state):
        raise ValueError('Adapter keys/shapes/values mismatch')
    with torch.no_grad():
        for name, tensor in state.items():
            parameters[name].copy_(tensor)
    runtime.model.requires_grad_(False)
    runtime.model.eval()
    return meta

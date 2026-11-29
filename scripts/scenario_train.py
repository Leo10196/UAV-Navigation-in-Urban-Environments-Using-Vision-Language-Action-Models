#!/usr/bin/env python3
"""Train an Exp04 LoRA from the public OpenFly weights on teacher rows.

    MALLOC_ARENA_MAX=2 bash scripts/openfly-python.sh -B scripts/scenario_train.py \\
        --scenario town10hd-ep-b1b2-020 [MORE ...] --rows DATA/rows.json --output OUT \\
        --feature-cache CACHE --epochs 3

Rows come from scripts/scenario_rows.py. Input is the published Hugging Face path
(BGR-as-RGB frames, raw prompt, vlnv11 statistics, official decoder), frames taken
at each action's start with the action in flight named. Several scenarios train one
adapter together. Visual features are cached per three-frame history under
--feature-cache and reused by later runs. Each epoch writes a checkpoint with
adapter.safetensors + adapter.json and an offline evaluation on the validation rows.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from uav_nav.action_protocol import OFFICIAL, execution_spec  # noqa: E402
from uav_nav.image_inputs import load_model_frames  # noqa: E402
from uav_nav.openfly_actions import VECTORS, decode_details  # noqa: E402
from uav_nav.openfly_lora import SCENARIO_TEACHER_PROTOCOL, adapter_state, attach_lora, metadata_scenario_contract  # noqa: E402
from uav_nav.openfly_runtime import OpenFlyRuntime  # noqa: E402
from uav_nav.scenario_dataset import scenario_fields  # noqa: E402
from uav_nav.training import BASE_REVISION, TRANSITION_REPEAT, epoch_order, sample_repeats, summarize  # noqa: E402


PROMPT_END = 29871  # The model always predicts actions after this token.


def target_tokens(model, action_id, unnorm_key='vlnv1'):
    """The 8 action tokens the deployed decoder maps back to action_id."""
    stats = model.get_action_stats(unnorm_key)
    low, high = np.asarray(stats['q01'], np.float32), np.asarray(stats['q99'], np.float32)
    values = np.clip(2 * (VECTORS[action_id].astype(np.float32) - low) / (high - low + np.float32(1e-8)) - 1, -1, 1)
    values = np.where(np.asarray(stats['min']) == np.asarray(stats['max']), 0, values)
    return (model.vocab_size - np.digitize(values, model.bins)).tolist()


def decode_tokens(model, tokens, unnorm_key='vlnv1'):
    stats = model.get_action_stats(unnorm_key)
    low, high = np.asarray(stats['q01']), np.asarray(stats['q99'])
    centre = model.bin_centers[np.clip(model.vocab_size - np.asarray(tokens) - 1, 0, len(model.bin_centers) - 1)]
    return decode_details(np.where(stats['mask'], .5 * (centre + 1) * (high - low) + low, centre),
                          protocol='official_eval_v1')


class Observations:
    """Prompt tokens per instruction and projected visual features per frame history."""

    def __init__(self, runtime, cache_dir, channel_order='rgb'):
        self.runtime, self.model, self.channel_order = runtime, runtime.model, channel_order
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompts = {}

    def __call__(self, row):
        digest = hashlib.sha256(''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                        for p in row['images']).encode()).hexdigest()
        path = self.cache_dir / f'{digest}.pt'
        if path.is_file() and row['instruction'] in self.prompts:
            return self.prompts[row['instruction']], torch.load(path)
        frames, _ = load_model_frames(row['images'], self.channel_order)
        inputs = self.runtime.processor(row['instruction'], frames)
        tokens = inputs['input_ids']
        if tokens[0, -1].item() != PROMPT_END:
            tokens = torch.cat((tokens, tokens.new_tensor([[PROMPT_END]])), dim=1)
        self.prompts[row['instruction']] = tokens
        if path.is_file():
            return tokens, torch.load(path)
        with torch.no_grad():
            features = self.model.vision_backbone(inputs['pixel_values'].to('cpu', dtype=torch.bfloat16))
            visual = torch.cat([self.model.projector(x) for x in features], dim=1).detach().cpu()
        temporary = path.with_suffix('.part')
        torch.save(visual, temporary)
        temporary.rename(path)
        return tokens, visual


def embed(model, tokens, visual):
    text = model.get_input_embeddings()(tokens.cuda())
    return torch.cat((text[:, :1], visual.cuda(), text[:, 1:]), dim=1)


@torch.inference_mode()
def evaluate(model, rows, observe, unnorm_key='vlnv1'):
    lm = model.language_model
    lm.eval()
    results = []
    for row in rows:
        tokens, visual = observe(row)
        out = lm(inputs_embeds=embed(model, tokens, visual), use_cache=True)
        generated = []
        for _ in range(8):
            token = out.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token.item())
            out = lm(input_ids=token, past_key_values=out.past_key_values, use_cache=True)
        decoded = decode_tokens(model, generated, unnorm_key)
        results.append({'sample_id': row['sample_id'], 'action_id': row['action_id'],
                        'predicted': decoded['action_id'], 'fallback': decoded['fallback_to_stop'],
                        'tokens': generated, 'own_task': row['task'] == row['source_task'],
                        **{key: row[key] for key in ('in_flight_action_id',) if key in row}})
    lm.train()
    return results


def save_checkpoint(model, folder, metadata):
    folder.mkdir(parents=True)
    state = adapter_state(model)
    if len(state) != 448 or not all(torch.isfinite(t).all() for t in state.values()):
        raise RuntimeError('Unexpected adapter tensors')
    save_file(state, str(folder / 'adapter.safetensors'))
    (folder / 'adapter.json').write_text(json.dumps(metadata, indent=2) + '\n')


def train(rows_path, output, *, feature_cache, epochs, lr, seed, max_steps, describe, check,
          unnorm_key='vlnv11', channel_order='bgr_as_rgb', cache_only=False, transition_repeat=None):
    """Train one LoRA from the public weights; describe(runtime, rows, repeats) gives adapter.json."""
    output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(rows_path.read_text())
    train_rows = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    # A model is trained for one way of taking frames and may only fly that one.
    policies = {r.get('observation_policy', 'continuous_preview_v1') for r in rows}
    if len(policies) != 1:
        raise SystemExit(f'Rows were flown under different observation policies: {sorted(policies)}')
    repeats = sample_repeats(train_rows, **({} if transition_repeat is None else {'transition_repeat': transition_repeat}))
    rng = random.Random(seed)
    steps = min(epochs * sum(repeats), max_steps or math.inf)

    runtime = OpenFlyRuntime(vision_device='cpu', vision_storage='mmap', unnorm_key=unnorm_key)
    runtime.load()
    model, lm = runtime.model, runtime.model.language_model
    metadata = describe(runtime, policies.pop(), {
        'sampling': {'steps_per_epoch': sum(repeats), 'rows_by_repeat': dict(sorted(Counter(repeats).items())),
                     **({} if transition_repeat is None else {'transition_repeat': transition_repeat})},
        'rows': {'path': str(rows_path.resolve()), 'sha256': hashlib.sha256(rows_path.read_bytes()).hexdigest(),
                 'train': len(train_rows), 'validation': len(validation)},
        'seed': seed, 'learning_rate': lr, 'learning_rate_schedule': 'cosine', 'epochs': epochs})
    check(metadata)  # Fail before training if the runtime would refuse it.

    observe = Observations(runtime, feature_cache, channel_order)
    began = time.monotonic()
    for index, row in enumerate(train_rows + validation):  # Fill the cache before LoRA changes the model state.
        observe(row)
        if index % 100 == 0:
            print(json.dumps({'cached': index, 'of': len(train_rows) + len(validation),
                              'elapsed_s': round(time.monotonic() - began)}), flush=True)
    if cache_only:
        return
    targets = {action: target_tokens(model, action, unnorm_key) for action in {r['action_id'] for r in rows}}

    torch.manual_seed(seed)
    params = attach_lora(model, rank=8, alpha=16, target_scope='language_all_linear', lora_dropout=0.)
    lm.train()
    lm.config.use_cache = False
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    optimizer = torch.optim.AdamW(params, lr=lr)
    step, log = 0, (output / 'loss.jsonl').open('w')
    for epoch in range(1, epochs + 1):
        for index in epoch_order(repeats, rng):
            if step >= steps:
                break
            row = train_rows[index]
            tokens, visual = observe(row)
            ids = torch.cat((tokens, torch.tensor([targets[row['action_id']]])), dim=1)
            embeddings = embed(model, ids, visual)
            labels = torch.full(embeddings.shape[:2], -100, dtype=torch.long, device='cuda')
            labels[:, -8:] = ids[:, -8:].cuda()
            for group in optimizer.param_groups:
                group['lr'] = lr * .5 * (1 + math.cos(math.pi * step / max(1, steps - 1)))
            loss = lm(inputs_embeds=embeddings, labels=labels, use_cache=False).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            log.write(json.dumps({'step': step, 'epoch': epoch, 'sample_id': row['sample_id'],
                                  'loss': loss.item(), 'lr': optimizer.param_groups[0]['lr']}) + '\n')
            step += 1
        log.flush()
        checkpoint = output / f'epoch-{epoch}'
        save_checkpoint(model, checkpoint, {**metadata, 'steps': step, 'epoch': epoch})
        results = evaluate(model, validation, observe, unnorm_key)
        report = summarize(results)
        (checkpoint / 'validation.json').write_text(json.dumps({**report, 'results': results}, indent=1) + '\n')
        print(json.dumps({'epoch': epoch, 'step': step, **report}), flush=True)
        if step >= steps:
            break
    log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--scenario', nargs='+', required=True)
    parser.add_argument('--rows', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--feature-cache', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-steps', type=int, help='Stop early, for a mechanics check')
    parser.add_argument('--cache-only', action='store_true', help='Only fill the visual feature cache')
    parser.add_argument('--forward-to-turn-repeat', type=int,
                        help='Also repeat rows that end a forward flight with a turn this many times')
    args = parser.parse_args(argv)
    tasks = [json.loads((ROOT/'configs/scenarios'/name/'task.json').read_text()) for name in args.scenario]

    def describe(runtime, policy, extras):
        return {'format': 'openfly_language_lora_v2', 'base_revision': BASE_REVISION,
                'target_scope': 'language_all_linear', 'rank': 8, 'alpha': 16, 'lora_dropout': 0.,
                'history_frames': 3, 'unnorm_key': 'vlnv11',
                'action_normalization': runtime.metadata['action_normalization'],
                'precision_requested': 'nf4', 'vision_device': 'cpu', 'teacher_protocol': SCENARIO_TEACHER_PROTOCOL,
                **scenario_fields(tasks),
                'input_protocol': 'published_hf', 'prompt_protocol': 'eval_raw', 'image_channel_order': 'bgr_as_rgb',
                'vision_history_pooling': 'cls', 'image_normalization_protocol': 'persisted_hf_v1',
                'decoding_protocol': 'official_eval_v1', 'execution_protocol': OFFICIAL,
                'action_execution_spec': execution_spec(OFFICIAL), 'task_observation_policy': policy,
                'label_application_protocol': 'approved_action_endpoint_v1', 'fresh_base_adapter': True,
                'optimizer_reset': True, 'smoke_only': False, 'qualification_allowed': False,
                'generalization_validated': False, 'navigation_validated': False,
                'physical_navigation_validated': False, **extras}
    train(args.rows, args.output, feature_cache=args.feature_cache, epochs=args.epochs, lr=args.lr,
                     seed=args.seed, max_steps=args.max_steps, describe=describe, check=metadata_scenario_contract,
                     unnorm_key='vlnv11', channel_order='bgr_as_rgb', cache_only=args.cache_only,
                     transition_repeat=None if args.forward_to_turn_repeat is None else
                     {**TRANSITION_REPEAT, 'forward_to_turn': args.forward_to_turn_repeat})


if __name__ == '__main__':
    sys.exit(main())

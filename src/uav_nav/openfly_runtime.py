"""Reusable offline OpenFly inference; import only in the model environment."""
import gc
import hashlib
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import bitsandbytes as bnb
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig
from .openfly_actions import decode_details
from .openfly_prompt import format_prompt
from .openfly_protocol import validate_input_protocol, vision_history_protocol, image_normalization_protocol
from .image_inputs import load_model_frames
from .openfly_hf.configuration_prismatic import OpenFlyConfig
from .openfly_hf.modeling_prismatic import OpenVLAForActionPrediction
from .openfly_hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99'
LABELS = ['stop', 'forward_3m', 'left_30deg', 'right_30deg', 'up_3m',
          'down_3m', 'left_3m', 'right_3m', 'forward_6m', 'forward_9m']


def action_normalization_profile(model_dir, norm_stats, unnorm_key='vlnv1'):
    """Select existing public statistics; never edit quantiles or action decoding.

    vlnv1 preserves the pinned upstream evaluation baseline. vlnv11 is a
    separately declared public profile whose two vertical action dimensions
    have nonzero range; the first four dimensions must remain identical.
    """
    if unnorm_key not in ('vlnv1','vlnv11'):
        raise ValueError('unnorm_key must be vlnv1 or vlnv11')
    path = Path(model_dir)/'config.json'
    raw = path.read_bytes()
    published = json.loads(raw)['norm_stats']
    if norm_stats != published:
        raise ValueError('Loaded normalization statistics differ from the published config')
    if 'vlnv1' not in published or unnorm_key not in published:
        raise ValueError('Missing selected published action normalization')
    profiles = {}
    for key in {'vlnv1',unnorm_key}:
        stats = published[key]['action']
        low, high, mask = stats.get('q01'),stats.get('q99'),stats.get('mask')
        if (not isinstance(low,list) or not isinstance(high,list) or not isinstance(mask,list)
                or len(low) != 8 or len(high) != 8 or len(mask) != 8
                or any(type(value) not in (int,float) or not math.isfinite(value) for value in low+high)
                or any(type(value) is not bool for value in mask)
                or any(a > b for a,b in zip(low,high))):
            raise ValueError('Invalid published eight-dimensional action statistics')
        profiles[key] = {'q01':list(low),'q99':list(high),'mask':list(mask)}
    selected, baseline = profiles[unnorm_key],profiles['vlnv1']
    if unnorm_key == 'vlnv11':
        if any(selected[key][:4] != baseline[key][:4] for key in ('q01','q99','mask')):
            raise ValueError('Vertical profile changes the baseline horizontal/STOP quantiles')
        if (selected['q01'][4:6] != [0.,0.] or selected['q99'][4:6] != [2.,2.]
                or selected['mask'][4:6] != [True,True]):
            raise ValueError('Vertical profile does not encode the official up/down action dimensions')
        if any(selected[key][6:] != baseline[key][6:] for key in ('q01','q99','mask')):
            raise ValueError('Vertical profile unexpectedly changes lateral action dimensions')
    return {'protocol':'published_stats_v1','unnorm_key':unnorm_key,
            'config_sha256':hashlib.sha256(raw).hexdigest(),
            'active_dimensions':[i for i,(low,high,mask) in enumerate(
                zip(selected['q01'],selected['q99'],selected['mask'])) if not mask or high > low],
            **selected}


def _storage_process_memory():
    """Small current-process accounting; never inspect unrelated mappings."""
    fields = {}
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ('Rss','Pss','Pss_Anon','Pss_File','Anonymous','Private_Dirty'):
            fields[key.lower()+'_bytes'] = int(value.split()[0])*1024
    return fields


def _checkpoint_mappings(paths):
    wanted = {str(Path(path).resolve()) for path in paths}
    mappings = []
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split(None,5)
        if len(fields) == 6 and fields[5] in wanted:
            begin, end = (int(value,16) for value in fields[0].split('-'))
            mappings.append({'path':fields[5],'begin':begin,'end':end,
                             'file_offset_bytes':int(fields[2],16),'permissions':fields[1]})
    return mappings


def _cpu_tensor_sha256(tensor):
    """Hash a contiguous CPU BF16 tensor through a zero-copy byte view."""
    if tensor.device.type != 'cpu' or tensor.dtype != torch.bfloat16 or not tensor.is_contiguous():
        raise ValueError('Vision mmap requires contiguous CPU BF16 tensors')
    raw = tensor.detach().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(raw)).hexdigest()


def mmap_cpu_vision_weights(vision, model_dir):
    """Bind byte-identical BF16 weights to the existing checkpoint's CPU mmap.

    All tensor identities and real file-backed pointers are checked before the
    single strict assignment. No tensor conversion, precision change or copy of
    the complete vision state is made. The old anonymous storage is then freed.
    """
    from safetensors import safe_open
    import ctypes
    model_dir = Path(model_dir).resolve()
    original = vision.state_dict()
    if not original:
        raise ValueError('Empty vision state cannot be mapped')
    memory_before = _storage_process_memory()
    mapped, sources, paths_by_name, offsets_by_name = {},[],{},{}
    prefix = 'vision_backbone.'
    index_path = model_dir/'model.safetensors.index.json'
    checkpoint_index = {'present':index_path.is_file()}
    weight_map = None
    if checkpoint_index['present']:
        index_raw = index_path.read_bytes()
        weight_map = json.loads(index_raw).get('weight_map')
        if not isinstance(weight_map,dict):
            raise ValueError('Checkpoint index has no valid weight_map')
        checkpoint_index.update(path=str(index_path),sha256=hashlib.sha256(index_raw).hexdigest())
    for path in sorted(model_dir.glob('*.safetensors')):
        with path.open('rb') as stream:
            size = int.from_bytes(stream.read(8),'little')
            if not 0 < size < 1000000:
                raise ValueError('Invalid checkpoint header during vision mapping')
            header = json.loads(stream.read(size))
        keys = sorted(key for key in header if key.startswith(prefix))
        if not keys:
            continue
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(1024*1024):
                digest.update(chunk)
        with safe_open(str(path),framework='pt',device='cpu') as source:
            for key in keys:
                name = key[len(prefix):]
                if name in mapped:
                    raise ValueError('Duplicate vision tensor in checkpoint shards')
                if weight_map is not None and weight_map.get(key) != path.name:
                    raise ValueError('Vision tensor shard disagrees with checkpoint index: '+key)
                mapped[name] = source.get_tensor(key)
                paths_by_name[name] = str(path.resolve())
                offsets_by_name[name] = 8+size+header[key]['data_offsets'][0]
        sources.append({'path':str(path),'sha256':digest.hexdigest(),
                        'vision_tensor_count':len(keys),
                        'vision_tensor_bytes':sum(header[key]['data_offsets'][1]-header[key]['data_offsets'][0]
                                                  for key in keys)})
    if set(original) != set(mapped):
        raise ValueError('Checkpoint and CPU vision tensor names do not match exactly')
    if weight_map is not None:
        indexed = {key[len(prefix):] for key in weight_map if key.startswith(prefix)}
        if indexed != set(mapped):
            raise ValueError('Checkpoint index and mapped vision tensor names differ')
        checkpoint_index['verified_vision_tensor_count'] = len(indexed)
    mappings = _checkpoint_mappings([source['path'] for source in sources])
    old_digest, new_digest = hashlib.sha256(),hashlib.sha256()
    tensor_bytes = 0
    for name in sorted(original):
        old, new = original[name],mapped[name]
        if old.shape != new.shape:
            raise ValueError('Mapped vision tensor shape differs: '+name)
        size = new.numel()*new.element_size()
        pointer = new.data_ptr()
        backed = [row for row in mappings if row['path'] == paths_by_name[name]
                  and row['begin'] <= pointer and pointer+size <= row['end']]
        if not backed:
            raise ValueError('Vision tensor is not backed by its checkpoint mmap: '+name)
        if not any(row['file_offset_bytes']+pointer-row['begin'] == offsets_by_name[name]
                   for row in backed):
            raise ValueError('Vision tensor mmap offset differs from its checkpoint tensor offset: '+name)
        old_hash, new_hash = _cpu_tensor_sha256(old),_cpu_tensor_sha256(new)
        if old_hash != new_hash:
            raise ValueError('Mapped vision tensor bytes differ: '+name)
        identity = json.dumps([name,list(old.shape),str(old.dtype)],separators=(',',':')).encode()
        old_digest.update(identity);old_digest.update(bytes.fromhex(old_hash))
        new_digest.update(identity);new_digest.update(bytes.fromhex(new_hash))
        tensor_bytes += size
    loaded = vision.load_state_dict(mapped,strict=True,assign=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ValueError('Strict vision mmap assignment returned incompatible state')
    assigned = vision.state_dict()
    if any(assigned[name].data_ptr() != mapped[name].data_ptr() for name in mapped):
        raise ValueError('Vision assignment copied the mapped tensor storage')
    count = len(mapped)
    del assigned,original,mapped,old,new
    collected = gc.collect()
    # Free unused libc pages from the replaced anonymous CPU tensor storage;
    # live weights/activations are untouched. This runs once before inference.
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes = [ctypes.c_size_t];trim.restype = ctypes.c_int
    trimmed = int(trim(0))
    memory_after = _storage_process_memory()
    return {'mode':'mmap','protocol':'cpu_vision_checkpoint_mmap_v1',
            'tensor_count':count,'tensor_bytes':tensor_bytes,'byte_identity_verified':True,
            'original_tensor_digest_sha256':old_digest.hexdigest(),
            'mapped_tensor_digest_sha256':new_digest.hexdigest(),
            'config_sha256':hashlib.sha256((model_dir/'config.json').read_bytes()).hexdigest(),
            'shards':sources,'checkpoint_index':checkpoint_index,'checkpoint_mappings':mappings,
            'all_tensor_pointers_checkpoint_mapped':True,'all_tensor_file_offsets_verified':True,
            'memory_before':memory_before,
            'memory_after':memory_after,'gc_collected':collected,'malloc_trim_result':trimmed,
            'scope':'Identical BF16 CPU vision bytes and computation; file-backed storage only.'}


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


class OpenFlyRuntime:
    def __init__(self, model_dir=MODEL_DIR, vision_device='cuda', adapter_dir=None, *, precision='nf4',
                 bf16_gpu_layers=8, unnorm_key='vlnv1', vision_storage='copy', gpu_yield_layers=0):
        if type(gpu_yield_layers) is not int or gpu_yield_layers not in (0, 2, 4):
            raise ValueError('gpu_yield_layers must be 0 (disabled), 2 or 4')
        self.gpu_yield_layers, self.gpu_yield_calls = gpu_yield_layers, []
        if vision_device not in ('cpu', 'cuda'):
            raise ValueError('vision_device must be cpu or cuda')
        if vision_storage not in ('copy','mmap') or vision_storage == 'mmap' and vision_device != 'cpu':
            raise ValueError('vision_storage must be copy or CPU-only mmap')
        self.vision_storage = vision_storage
        self.model_dir, self.vision_device = Path(model_dir), vision_device
        self.adapter_dir = Path(adapter_dir).resolve() if adapter_dir is not None else None
        if precision not in ('nf4', 'bf16') or type(bf16_gpu_layers) is not int or not 1 <= bf16_gpu_layers <= 13:
            raise ValueError('Expected nf4/bf16 and 1..13 BF16 GPU layers')
        if precision == 'bf16' and (vision_device != 'cpu' or self.adapter_dir is not None):
            raise ValueError('BF16 reference placement requires CPU vision and no adapter')
        self.precision, self.bf16_gpu_layers = precision, bf16_gpu_layers
        self.model, self.hooks, self.vision_calls = None, [], []
        self._startup_cache_released = False
        torch.manual_seed(42)
        torch.set_num_threads(8 if vision_device == 'cpu' else 4)
        AutoConfig.register('openvla', OpenFlyConfig)
        self.config = OpenFlyConfig.from_pretrained(self.model_dir, local_files_only=True)
        self.unnorm_key = unnorm_key
        normalization = action_normalization_profile(self.model_dir,self.config.norm_stats,unnorm_key)
        header = {}
        for file in sorted(self.model_dir.glob('*.safetensors')):
            with file.open('rb') as stream:
                n = int.from_bytes(stream.read(8), 'little')
                if not 0 < n < 1000000:
                    raise ValueError('Invalid safetensors header length')
                header.update({k: v for k, v in json.loads(stream.read(n)).items() if k != '__metadata__'})
        with init_empty_weights():
            meta = OpenVLAForActionPrediction(self.config)
        expected = meta.state_dict()
        check = {'expected_tensors': len(expected), 'checkpoint_tensors': len(header),
                 'missing': sorted(set(expected) - set(header)),
                 'unexpected': sorted(set(header) - set(expected)),
                 'shape_mismatch': sorted(k for k in set(expected) & set(header)
                                          if list(expected[k].shape) != header[k]['shape'])}
        del expected, meta
        gc.collect()
        if any(check[k] for k in ('missing', 'unexpected', 'shape_mismatch')):
            raise ValueError(f'Checkpoint preflight failed: {check}')
        self.processor = PrismaticProcessor(
            PrismaticImageProcessor.from_pretrained(self.model_dir, local_files_only=True),
            AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True))
        self.metadata = {
            'model_dir': str(self.model_dir), 'checkpoint_preflight': check,
            'vision_device_requested': vision_device, 'seed': 42,
            'vision_storage_requested':vision_storage, 'vision_storage':{'mode':'copy'},
            'gpu_cooperative_scheduling': {'enabled':bool(gpu_yield_layers),
                'prefill_only':False, 'layer_interval':gpu_yield_layers,
                'decode_yield':'last_decoder_layer_once_per_token',
                'requested_sleep_s':.050 if gpu_yield_layers else 0.,
                'decoder_path':'language_model.model.layers', 'hook_layer_indices_zero_based':[]},
            'precision_requested': precision,
            'unnorm_key': unnorm_key, 'action_normalization':normalization, 'attention': 'sdpa',
            'precision': ('224 base language projections NF4 double quantization/BF16 compute; remaining base modules BF16; optional LoRA parameters FP32'
                          if precision == 'nf4' else 'BF16, no quantization; split CPU/GPU language layers'),
            'processor_config_sha256': hashlib.sha256((self.model_dir/'preprocessor_config.json').read_bytes()).hexdigest(),
            'resolved_image_processor': {key:getattr(self.processor.image_processor,key) for key in (
                'image_resize_strategy','input_sizes','tvf_resize_params','tvf_crop_params',
                'tvf_normalize_params','tvf_do_letterbox','tvf_letterbox_fill')},
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted((ROOT / 'src/uav_nav').rglob('*.py'))},
            'limitations': ['Archived-input BF16 comparisons do not establish end-to-end quantization accuracy.',
                           'Input channel order is recorded per request; consult image_channel_order for the actual protocol.',
                           'Camera configuration differs from upstream.']}

    def load(self):
        if self.model is not None:
            return
        if self.precision == 'bf16':
            # Reuse the already validated strict original-HF loader. This path
            # changes placement only; it never substitutes a model or weights.
            import importlib.util
            path = ROOT / 'scripts/baseline/reference.py'
            spec = importlib.util.spec_from_file_location('openfly_bf16_reference_loader', path)
            loader = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loader)
            source = ROOT / 'third_party/openfly_reference/c075075497a7122bad82f5b76b9be926ad5a81b3/train/extern/hf'
            self.model, self.processor, meta, handles = loader.load_bf16(
                self.model_dir, source, gpu_layers=self.bf16_gpu_layers)
            self.hooks.extend(handles)
            if self.vision_storage == 'mmap':
                self.metadata['vision_storage'] = mmap_cpu_vision_weights(self.model.vision_backbone,self.model_dir)
            self.metadata.update(quantized_module_count=0, precision='BF16, no quantization',
                bf16_reference={**meta, 'loader_sha256': hashlib.sha256(path.read_bytes()).hexdigest()},
                loading_s=meta['loading_s'], placements={name:{
                    'devices':sorted({str(p.device) for p in getattr(self.model,name).parameters()}),
                    'dtypes':sorted({str(p.dtype) for p in getattr(self.model,name).parameters()})}
                    for name in ('vision_backbone','projector','language_model')},
                transfer_mode='Original-HF BF16 model with explicit CPU/GPU transfer hooks')
            self._install_gpu_yield_hooks()
            return
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=['vision_backbone', 'projector', 'lm_head'])
        model, info = OpenVLAForActionPrediction.from_pretrained(
            self.model_dir, local_files_only=True, config=self.config,
            torch_dtype=torch.bfloat16, quantization_config=quant, device_map={'': 0},
            attn_implementation='sdpa', low_cpu_mem_usage=True, output_loading_info=True)
        self.model = model
        self.metadata['loading_info'] = {k: sorted(v) if isinstance(v, set) else v for k, v in info.items()}
        if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('Non-strict checkpoint loading result')
        names = [n for n, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
        if len(names) != 224 or any(not n.startswith('language_model.model.layers.') for n in names):
            raise ValueError('Unexpected quantized module coverage')
        self.metadata.update(quantized_module_count=len(names), quantized_module_names=names)
        if any(hasattr(m, '_hf_hook') for m in model.vision_backbone.modules()):
            raise RuntimeError('Unexpected Accelerate hooks; refusing ambiguous vision placement')
        model.eval()
        if self.vision_device == 'cpu':
            model.vision_backbone.to(device='cpu', dtype=torch.bfloat16)
            if self.vision_storage == 'mmap':
                self.metadata['vision_storage'] = mmap_cpu_vision_weights(model.vision_backbone,self.model_dir)
            # Explicit transfers bracket vision only; state keys stay unchanged.
            self.hooks.append(model.vision_backbone.register_forward_pre_hook(self._vision_input))
            self.hooks.append(model.vision_backbone.register_forward_hook(self._vision_output))
        placements = {}
        for name in ('vision_backbone', 'projector', 'language_model'):
            module = getattr(model, name)
            placements[name] = {'devices': sorted({str(p.device) for p in module.parameters()}),
                                'dtypes': sorted({str(p.dtype) for p in module.parameters()})}
        if placements['vision_backbone'] != {'devices': ['cpu' if self.vision_device == 'cpu' else 'cuda:0'], 'dtypes': ['torch.bfloat16']}:
            raise ValueError('Vision placement/precision mismatch')
        if placements['projector'] != {'devices': ['cuda:0'], 'dtypes': ['torch.bfloat16']}:
            raise ValueError('Projector placement/precision mismatch')
        if placements['language_model']['devices'] != ['cuda:0']:
            raise ValueError('Language model is not wholly on CUDA')
        torch.cuda.synchronize()
        self.metadata.update(placements=placements, loading_s=time.monotonic() - start,
            transfer_mode='vision pre/post forward hooks' if self.vision_device == 'cpu' else 'all CUDA',
            gpu_loading_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            gpu_loading_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        gc.collect()
        torch.cuda.empty_cache()
        self.metadata['gpu_resident_allocated_bytes'] = torch.cuda.memory_allocated()
        self.metadata['gpu_resident_reserved_bytes'] = torch.cuda.memory_reserved()
        if self.adapter_dir is not None:
            from .openfly_lora import load_adapter
            meta = load_adapter(self, self.adapter_dir)
            self.metadata['placements']['language_model'] = {'devices': sorted({str(p.device) for p in model.language_model.parameters()}),
                'dtypes': sorted({str(p.dtype) for p in model.language_model.parameters()})}
            self.metadata['adapter'] = {**meta, 'directory':str(self.adapter_dir),
                'weights_sha256':hashlib.sha256((self.adapter_dir/'adapter.safetensors').read_bytes()).hexdigest()}
            if 'adapter_validation' in self.metadata:
                self.metadata['adapter_validation']['weights_sha256'] = self.metadata['adapter']['weights_sha256']
        # Consecutive requests share history images. Reuse their unprojected
        # CPU features; history pooling and language inputs stay unchanged.
        reuse_frames = self.vision_device == 'cpu'
        model.vision_backbone.set_frame_feature_cache(reuse_frames)
        self.metadata['vision_feature_reuse'] = {
            'enabled': reuse_frames, 'capacity_frames': 3,
            'storage': 'process_local_unprojected_features',
        }
        self._install_gpu_yield_hooks()

    def _install_gpu_yield_hooks(self):
        """Drain CUDA between prefill groups and after each cached decode token."""
        if not self.gpu_yield_layers:
            return
        try:
            layers = self.model.language_model.model.layers
            if (len(layers) != 32 or any(type(layer).__name__ != 'LlamaDecoderLayer'
                                        for layer in layers)):
                raise ValueError('Expected the pinned 32 Llama decoder layers')
        except (AttributeError, TypeError, ValueError) as exc:
            raise RuntimeError('Cannot install cooperative scheduling on the actual Llama decoder') from exc
        installed = []
        indices = list(range(self.gpu_yield_layers-1, len(layers), self.gpu_yield_layers))
        try:
            for index in indices:
                def yield_after_prefill(module, args, output, *, layer_index=index):
                    if not args or args[0].ndim != 3:
                        raise RuntimeError('Unexpected Llama decoder hidden-state shape')
                    sequence_length = int(args[0].shape[1])
                    phase = ('prefill' if sequence_length > 1 else
                             'decode' if sequence_length == 1 and layer_index == len(layers)-1 else None)
                    if phase is None:
                        return None
                    began = time.monotonic()
                    torch.cuda.synchronize(0)
                    synchronized = time.monotonic()
                    time.sleep(.050)
                    ended = time.monotonic()
                    self.gpu_yield_calls.append({'layer_index_zero_based':layer_index,
                        'phase':phase, 'sequence_length':sequence_length, 'began_monotonic_s':began,
                        'synchronized_monotonic_s':synchronized, 'ended_monotonic_s':ended,
                        'elapsed_s':ended-began, 'sleep_elapsed_s':ended-synchronized})
                    return None  # A forward hook returning None preserves the original output.
                installed.append(layers[index].register_forward_hook(yield_after_prefill))
        except BaseException:
            for handle in installed:
                handle.remove()
            raise
        self.hooks.extend(installed)
        self.metadata['gpu_cooperative_scheduling'].update(
            hook_layer_indices_zero_based=indices, decoder_layer_count=len(layers),
            synchronization='torch.cuda.synchronize(0); time.sleep(0.050)')

    def release_startup_cache(self):
        """Once, after infer returns: release unused allocator blocks, not model tensors."""
        if self._startup_cache_released:
            return None
        started = time.monotonic()
        torch.cuda.synchronize()
        before = {'allocated_bytes':torch.cuda.memory_allocated(),
                  'reserved_bytes':torch.cuda.memory_reserved()}
        collected = gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        after = {'allocated_bytes':torch.cuda.memory_allocated(),
                 'reserved_bytes':torch.cuda.memory_reserved()}
        self._startup_cache_released = True
        return {'performed':True, 'before':before, 'after':after,
                'released_reserved_bytes':before['reserved_bytes']-after['reserved_bytes'],
                'elapsed_s':time.monotonic()-started, 'gc_collected':collected,
                'scope':'One-time post-first-inference unused CUDA cache release; active model tensors and inference result unchanged.'}

    def _vision_input(self, module, args):
        self.vision_started = time.monotonic()
        return (args[0].to(device='cpu', dtype=torch.bfloat16), *args[1:])

    def _vision_output(self, module, args, output):
        target = next(self.model.projector.parameters())
        transferred = [feature.to(device=target.device, dtype=target.dtype) for feature in output]
        ended = time.monotonic()
        self.vision_calls.append({'began_monotonic_s':self.vision_started, 'ended_monotonic_s':ended,
                                  'elapsed_s_including_transfer': ended - self.vision_started,
                                  'feature_shapes': [list(x.shape) for x in output]})
        return transferred

    def infer(self, instruction, images, output, preflight_only=False, *, image_channel_order='rgb', prompt_protocol='eval_raw', decoding_protocol='strict_v1'):
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        result = {**self.metadata, 'passed': False, 'instruction': instruction,
                  'images': [str(Path(p).resolve()) for p in images], 'errors': [],
                  'image_channel_order': image_channel_order,
                  'decoding_protocol': decoding_protocol,
                  'kind': 'model_preflight' if preflight_only else 'real_pretrained_model_inference'}
        original_generate = None
        try:
            if decoding_protocol not in ('strict_v1', 'official_eval_v1'):
                raise ValueError('Unknown action decoding protocol')
            if not isinstance(instruction, str) or not instruction.strip() or len(images) != 3:
                raise ValueError('Expected nonempty instruction and exactly three ordered images')
            frames, image_records = load_model_frames(images, image_channel_order)
            hashes = [row['file_sha256'] for row in image_records]
            result['image_inputs'] = image_records
            result.update(image=str(images[-1]), image_sha256=hashes[-1], image_sha256_history=hashes)
            prompt = format_prompt(instruction, prompt_protocol)
            if self.adapter_dir is not None or 'adapter' in self.metadata:
                from .openfly_lora import validate_inference_inputs
                adapter = self.metadata.get('adapter')
                if adapter is None:
                    adapter = json.loads((self.adapter_dir/'adapter.json').read_text())
                validate_inference_inputs(adapter, prompt_protocol=prompt_protocol,
                    image_channel_order=image_channel_order, decoding_protocol=decoding_protocol)
            result['vision_history_pooling'] = validate_input_protocol(prompt_protocol, image_channel_order)
            result.update(prompt_protocol=prompt_protocol, formatted_prompt=prompt)
            with image_normalization_protocol(self.processor, prompt_protocol) as normalization:
                inputs = self.processor(prompt, frames)
                result['image_normalization'] = normalization
            result['input_shapes'] = {k: list(v.shape) for k, v in inputs.items()}
            result['pixel_values_float32_sha256'] = hashlib.sha256(
                inputs['pixel_values'].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            result['pixel_values_bf16_sha256'] = hashlib.sha256(
                inputs['pixel_values'].to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            result['prompt_token_ids'] = inputs['input_ids'].tolist()
            if list(inputs['pixel_values'].shape) != [3, 6, 224, 224] or not torch.isfinite(inputs['pixel_values']).all():
                raise ValueError('Invalid three-frame image tensor')
            alignment = {'original_tokens': int(inputs['input_ids'].shape[1]), 'appended': False}
            if not torch.all(inputs['input_ids'][:, -1] == 29871):
                inputs['input_ids'] = torch.cat([inputs['input_ids'], torch.full((1, 1), 29871, dtype=inputs['input_ids'].dtype)], dim=1)
                inputs['attention_mask'] = torch.cat([inputs['attention_mask'], torch.ones((1, 1), dtype=inputs['attention_mask'].dtype)], dim=1)
                alignment['appended'] = True
            if inputs['input_ids'].shape != inputs['attention_mask'].shape:
                raise ValueError('Token/mask mismatch')
            alignment['aligned_tokens'] = int(inputs['input_ids'].shape[1])
            result['empty_token_mask_alignment'] = alignment
            if preflight_only:
                result.update(passed=True, phase='preflight_complete')
                return result
            self.load()
            result.update(self.metadata)
            if 'adapter' in self.metadata:
                result['kind'] = 'real_adapted_model_inference'
            inputs = {k: v.to(device=self.vision_device if k == 'pixel_values' else 'cuda:0',
                             dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                      for k, v in inputs.items()}
            original_generate = self.model.generate
            def record_generate(*args, **kwargs):
                sequence = original_generate(*args, **kwargs)
                result['generated_sequence_ids'] = sequence.detach().cpu().tolist()
                result['generation_input_length'] = int(args[0].shape[-1]) if args else int(kwargs['input_ids'].shape[-1])
                return sequence
            self.model.generate = record_generate
            self.vision_calls = []
            self.gpu_yield_calls = []
            torch.manual_seed(42)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.monotonic()
            result['inference_began_monotonic_s'] = start
            with torch.inference_mode(), vision_history_protocol(self.model, prompt_protocol):
                action = self.model.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)
            torch.cuda.synchronize()
            ended = time.monotonic()
            result.update(inference_s=ended - start, inference_ended_monotonic_s=ended,
                          vision_calls=self.vision_calls,
                          gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if not np.isfinite(action).all():
                raise ValueError('Nonfinite action output')
            result['raw_action'] = action.tolist()
            result['rounded_action'] = np.rint(action).astype(int).tolist()
            tokens = result['generated_sequence_ids'][0][result['generation_input_length']:]
            result['action_tokens'] = tokens
            if len(tokens) != 8:
                raise ValueError('Expected exactly eight generated action tokens')
            if decoding_protocol == 'official_eval_v1' and any(
                    type(token) is not int or not 31744 <= token <= 31999 for token in tokens):
                raise ValueError('Expected eight legal action tokens; EOS/PAD cannot become STOP fallback')
            result['decoding'] = decode_details(action, protocol=decoding_protocol)
            result['action_id'] = result['decoding']['action_id']
            if result['action_id'] is None:
                raise ValueError('Unknown action vector; no action executed')
            result['action_label'] = LABELS[result['action_id']]
            execution = self.metadata.get('adapter',{}).get('execution_protocol','official_step_v1')
            if execution == 'microstep_v1':
                from .action_protocol import execution_spec
                spec = execution_spec(execution)
                aid = result['action_id']
                result['encoded_action_label'] = result['action_label']
                if aid in (1,8,9):result['action_label']=f"forward_{spec['forward_m'][str(aid)]:g}m"
                elif aid in (2,3):result['action_label']=('left' if aid==2 else 'right')+f"_{spec['turn_deg']:g}deg"
                result['execution_protocol']=execution
                result['action_execution_spec']=spec
            result.update(passed=True, phase='single_step_complete')
            return result
        except BaseException as exc:
            result['errors'].append(f'{type(exc).__name__}: {exc}')
            (output / 'exception.txt').write_text(traceback.format_exc())
            raise
        finally:
            if original_generate is not None:
                self.model.generate = original_generate
            if 'inference_began_monotonic_s' in result:
                result.setdefault('inference_ended_monotonic_s',time.monotonic())
                result['vision_calls'] = self.vision_calls
                result['gpu_yield_calls'] = self.gpu_yield_calls
                result['gpu_yield_count'] = len(self.gpu_yield_calls)
                result['gpu_yield_elapsed_s'] = sum(call['elapsed_s'] for call in self.gpu_yield_calls)
            result['finished_wall_time'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
            save_json(output / 'result.json', result)

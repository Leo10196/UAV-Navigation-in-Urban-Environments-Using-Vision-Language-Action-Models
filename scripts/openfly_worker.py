"""One resident model, stdin/stdout JSON Lines; library logs go to stderr."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import sys
import traceback
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

def emit(data):
    print(json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vision-device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--precision',choices=['nf4','bf16'],default='nf4')
    parser.add_argument('--bf16-gpu-layers',type=int,default=8)
    parser.add_argument('--unnorm-key',choices=['vlnv1','vlnv11'],default='vlnv1')
    parser.add_argument('--vision-storage',choices=['copy','mmap'],default='copy')
    parser.add_argument('--gpu-yield-layers',type=int,choices=[0,2,4],default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from uav_nav.openfly_runtime import OpenFlyRuntime, save_json
            runtime = OpenFlyRuntime(vision_device=args.vision_device,adapter_dir=args.adapter,
                                     precision=args.precision,bf16_gpu_layers=args.bf16_gpu_layers,
                                     unnorm_key=args.unnorm_key,vision_storage=args.vision_storage,
                                     gpu_yield_layers=args.gpu_yield_layers)
            runtime.load()
            save_json(args.output / 'model.json', runtime.metadata)
        emit({'event': 'ready', 'metadata': runtime.metadata})
        for line in sys.stdin:
            request = json.loads(line)
            request_id = request.get('id')
            if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', request_id):
                raise ValueError('Invalid request id')
            if request.get('op') == 'shutdown':
                emit({'id': request_id, 'event': 'stopped'})
                return 0
            if request.get('op') != 'infer':
                raise ValueError('Unsupported worker operation')
            with contextlib.redirect_stdout(sys.stderr):
                result = runtime.infer(request['instruction'], request['images'], args.output / request_id,
                                       image_channel_order=request.get('image_channel_order','rgb'),
                                       prompt_protocol=request.get('prompt_protocol','eval_raw'),
                                       decoding_protocol=request.get('decoding_protocol','strict_v1'))
                # infer() has returned and released its local image/KV tensors.
                # The resident runtime performs this only for the first result.
                cache_release = runtime.release_startup_cache()
                if cache_release is not None:
                    result['startup_cache_release'] = cache_release
                    save_json(args.output / request_id / 'result.json', result)
            emit({'id': request_id, 'event': 'result', 'result': result})
    except BaseException as exc:
        (args.output / 'worker_exception.txt').write_text(traceback.format_exc())
        emit({'event': 'error', 'error': f'{type(exc).__name__}: {exc}'})
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

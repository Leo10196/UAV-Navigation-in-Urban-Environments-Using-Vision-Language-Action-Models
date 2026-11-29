"""Small owned-process JSONL client; no model imports or network listener."""
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from .openfly_actions import decode_details
from .openfly_prompt import format_prompt
from .openfly_protocol import validate_input_protocol

def history3(history):
    if not history:
        raise ValueError('History is empty')
    selected = list(history[-3:])
    return [selected[0]] * (3 - len(selected)) + selected

def validate_result(result, *, decoding_protocol='strict_v1'):
    """Validate against the requested protocol, never a worker-selected fallback.

    Older strict fixtures may omit decoding metadata. Official evaluation must
    acknowledge the complete decoding contract and return eight action tokens;
    transport/generation failures cannot be interpreted as an upstream STOP.
    """
    if decoding_protocol not in ('strict_v1', 'official_eval_v1'):
        raise ValueError('Unknown action decoding protocol')
    if not isinstance(result, dict) or result.get('passed') is not True:
        raise ValueError('Worker returned failed or inconsistent action')
    expected = decode_details(result.get('raw_action'), protocol=decoding_protocol)
    action_id = result.get('action_id')
    if (type(action_id) is not int or expected['action_id'] is None
            or expected['action_id'] != action_id):
        raise ValueError('Worker returned failed or inconsistent action')
    tokens = result.get('action_tokens', [])
    if not isinstance(tokens, list) or len(tokens) != 8 or any(type(x) is not int for x in tokens):
        raise ValueError('Worker did not return eight action tokens')
    if decoding_protocol == 'official_eval_v1' and any(not 31744 <= x <= 31999 for x in tokens):
        raise ValueError('Worker returned a non-action token; STOP fallback is not permitted')
    if result.get('decoding_protocol', decoding_protocol) != decoding_protocol:
        raise ValueError('Worker returned a different decoding protocol')
    details = result.get('decoding')
    if details is not None or decoding_protocol == 'official_eval_v1':
        if not isinstance(details, dict) or set(details) != set(expected):
            raise ValueError('Worker decoding metadata is missing or inconsistent')
        for key, value in expected.items():
            if type(details[key]) is not type(value) or details[key] != value:
                raise ValueError(f'Worker decoding metadata is inconsistent: {key}')
    rounded = result.get('rounded_action')
    if rounded is not None or decoding_protocol == 'official_eval_v1':
        if (not isinstance(rounded, list) or any(type(x) is not int for x in rounded)
                or rounded != expected['rounded_action']):
            raise ValueError('Worker rounded action is missing or inconsistent')
    return result

class ModelClient:
    def __init__(self, command, env, run_dir):
        self.command, self.env, self.run_dir = command, env, Path(run_dir)
        self.process = self.log = self.reader = None
        self.messages = queue.Queue()
        self.broken = False
        self.sequence = 0
        self.pending_infer = None
        self._infer_lock = threading.Lock()

    def record(self, direction, message):
        with (self.run_dir / 'model_ipc.jsonl').open('a') as stream:
            stream.write(json.dumps({'monotonic_s': time.monotonic(), 'direction': direction,
                                     'message': message}, ensure_ascii=False, allow_nan=False) + '\n')

    def start(self, timeout=600):
        self.log = (self.run_dir / 'model_stderr.log').open('x')
        self.process = subprocess.Popen(self.command, env=self.env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, start_new_session=True)
        self.record('process', {'pid': self.process.pid, 'command': self.command, 'owned': True})
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        ready = self.receive(timeout)
        if ready.get('event') != 'ready':
            self.broken = True
            raise RuntimeError(f'Worker readiness failed: {ready}')
        return ready

    def _read(self):
        try:
            for line in self.process.stdout:
                self.messages.put(json.loads(line))
        except BaseException as exc:
            self.messages.put({'event': 'transport_error', 'error': str(exc)})
        finally:
            self.messages.put({'event': 'eof'})

    def receive(self, timeout):
        try:
            message = self.messages.get(timeout=timeout)
        except queue.Empty:
            self.broken = True
            self.record('timeout', {'timeout_s': timeout})
            raise TimeoutError(f'Model response exceeded {timeout} seconds') from None
        self.record('receive', message)
        if message.get('event') in ('error', 'transport_error', 'eof'):
            self.broken = True
            raise RuntimeError(f'Model transport failed: {message}')
        return message

    def send(self, request):
        if self.broken or self.process is None or self.process.poll() is not None:
            raise RuntimeError('Model worker is unavailable')
        self.record('send', request)
        self.process.stdin.write(json.dumps(request, allow_nan=False) + '\n')
        self.process.stdin.flush()

    def infer(self, request_id, instruction, images, timeout=60, *, image_channel_order='rgb', prompt_protocol='eval_raw', decoding_protocol='strict_v1'):
        if not self._infer_lock.acquire(blocking=False):
            raise RuntimeError('Another inference or model cleanup is already active')
        try:
            if self.pending_infer is not None:
                raise RuntimeError('Previous model inference has not been consumed')
            return self._infer(request_id,instruction,images,timeout,
                image_channel_order=image_channel_order,prompt_protocol=prompt_protocol,
                decoding_protocol=decoding_protocol)
        finally:
            self._infer_lock.release()

    def _infer(self, request_id, instruction, images, timeout, *, image_channel_order, prompt_protocol, decoding_protocol):
        if image_channel_order not in ('rgb','bgr_as_rgb'):
            raise ValueError('Unsupported image channel order')
        if decoding_protocol not in ('strict_v1', 'official_eval_v1'):
            raise ValueError('Unknown action decoding protocol')
        format_prompt(instruction, prompt_protocol)
        pooling = validate_input_protocol(prompt_protocol, image_channel_order)
        request = {'op': 'infer', 'id': request_id, 'instruction': instruction,
                   'images': [str(Path(p).resolve()) for p in images], 'image_channel_order':image_channel_order,
                   'prompt_protocol':prompt_protocol, 'decoding_protocol':decoding_protocol}
        started = time.monotonic()
        self.pending_infer = {'id':request_id,'deadline_monotonic_s':started+timeout}
        self.send(request)
        response = self.receive(timeout)
        if response.get('id') != request_id or response.get('event') != 'result':
            self.broken = True
            raise RuntimeError('Model response ID/event mismatch')
        # The transport response is consumed even when subsequent action/input
        # validation fails. Such a failure must not leave a phantom pending RPC.
        self.pending_infer = None
        result = validate_result(response['result'], decoding_protocol=decoding_protocol)
        if result.get('images') != request['images'] or result.get('instruction') != instruction:
            self.broken = True
            raise RuntimeError('Model returned results for different inputs')
        if result.get('image_channel_order') != image_channel_order:
            self.broken = True
            raise RuntimeError('Model returned a different image channel order')
        if result.get('prompt_protocol','eval_raw') != prompt_protocol:
            self.broken = True
            raise RuntimeError('Model returned a different prompt protocol')
        if prompt_protocol in ('train_aligned_v1', 'training_candidate_v1') and result.get('vision_history_pooling') != pooling:
            self.broken = True
            raise RuntimeError('Model did not apply training history pooling')
        if prompt_protocol == 'training_candidate_v1' and result.get('image_normalization', {}).get('protocol') != 'training_timm_v1':
            self.broken = True
            raise RuntimeError('Model did not apply training-source normalization')
        return {**result, 'roundtrip_s': time.monotonic() - started}

    def close(self, pending_timeout=30):
        if type(pending_timeout) not in (int,float) or not 0 < pending_timeout <= 30:
            raise ValueError('Pending cleanup timeout must be in (0,30] seconds')
        result = {'passed': True, 'signals': [], 'pid': self.process.pid if self.process else None}
        if self.process is None:
            if self.log is not None:
                self.log.close()
            return result
        cleanup_lock = False
        try:
            if self.process.poll() is None and not self.broken:
                try:
                    # A background inference owns the same queue. Let it finish
                    # receiving before cleanup consumes anything from that queue.
                    cleanup_lock = self._infer_lock.acquire(timeout=min(5,pending_timeout))
                    if not cleanup_lock:
                        raise TimeoutError('Active inference did not yield the response queue for cleanup')
                    if self.pending_infer is not None:
                        pending = self.pending_infer
                        wait = min(pending_timeout,max(0,pending['deadline_monotonic_s']-time.monotonic()))
                        response = self.receive(wait)
                        if (response.get('id') != pending['id'] or response.get('event') != 'result'
                                or not isinstance(response.get('result'),dict)):
                            self.broken = True
                            raise RuntimeError('Invalid pending inference response during cleanup')
                        self.pending_infer = None
                        result['drained_infer_id'] = pending['id']
                        self.record('cleanup_drain',{'id':pending['id'],'action_executed':False})
                    self.send({'op': 'shutdown', 'id': 'shutdown'})
                    response = self.receive(5)
                    if response != {'id': 'shutdown', 'event': 'stopped'}:
                        raise RuntimeError('Invalid shutdown acknowledgment')
                    self.process.wait(timeout=20)
                except (Exception, KeyboardInterrupt) as exc:
                    result['graceful_shutdown_error'] = str(exc)
            if self.process.poll() is None:
                self.process.terminate()
                result['signals'].append('SIGTERM')
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    result['error'] = 'SIGTERM timeout; process retained, no global kill'
            result['returncode'] = self.process.poll()
            result['passed'] = result['returncode'] == 0 and not result['signals'] and 'graceful_shutdown_error' not in result
        finally:
            if cleanup_lock:
                self._infer_lock.release()
            if self.process.poll() is not None:
                self.process.stdin.close()
                if self.reader:
                    self.reader.join(timeout=1)
                self.process.stdout.close()
            if self.log:
                self.log.close()
            self.record('cleanup', result)
        return result

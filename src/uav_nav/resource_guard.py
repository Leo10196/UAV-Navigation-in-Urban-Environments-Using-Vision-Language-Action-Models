"""Read-only resource sampler; interrupt only the owning coordinator on a limit."""
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

MAX_DURATION_S = 4 * 60 * 60

def resource_snapshot(pids=()):
    memory = {line.split(':')[0]: int(line.split()[1]) * 1024
              for line in Path('/proc/meminfo').read_text().splitlines()}
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.free,utilization.gpu',
                          '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5, check=True)
    used, free, utilization = [int(x.strip()) for x in gpu.stdout.strip().splitlines()[0].split(',')]
    rss = {}
    process_memory = {}
    for pid in pids:
        try:
            status = Path(f'/proc/{pid}/status').read_text()
            rss[str(pid)] = next(int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith('VmRSS:'))
            fields = {}
            for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ('Pss', 'Pss_Anon', 'Pss_File', 'Anonymous'):
                    fields[key.lower()+'_bytes'] = int(value.split()[0])*1024
            process_memory[str(pid)] = fields
        except (FileNotFoundError, ProcessLookupError, PermissionError, StopIteration):
            pass
    # Retain enough system accounting to distinguish anonymous growth from
    # reclaimable checkpoint/cache pages. RSS alone cannot explain pressure.
    accounting = {key: memory[key] for key in (
        'MemTotal', 'MemAvailable', 'AnonPages', 'Cached', 'Shmem', 'Slab',
        'SReclaimable', 'SUnreclaim', 'Unevictable', 'Mlocked', 'KernelStack',
        'PageTables', 'SwapTotal', 'SwapFree') if key in memory}
    return {'host_available_bytes': memory['MemAvailable'], 'host_memory_bytes': accounting, 'gpu_used_mib': used,
            'gpu_free_mib': free, 'gpu_utilization_percent': utilization, 'rss_bytes_by_pid': rss,
            'owned_process_memory_bytes': process_memory}

def limit_reason(row):
    if row['host_available_bytes'] < 1024 ** 3:
        return 'Host available memory below 1 GiB'
    if row['gpu_free_mib'] < 256:
        return 'GPU free memory below 256 MiB'
    return None

class ResourceGuard:
    def __init__(self, run_dir, worker, max_duration_s=900):
        if type(max_duration_s) is not int or not 1 <= max_duration_s <= MAX_DURATION_S:
            raise ValueError(f'Resource guard duration must be 1..{MAX_DURATION_S} seconds')
        self.max_duration_s = max_duration_s
        self.run_dir, self.worker = Path(run_dir), worker
        self.event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.started = time.monotonic()
        self.stage = 'model_loading'
        self.reason = None

    def start(self):
        self.thread.start()

    def _run(self):
        with (self.run_dir / 'resources.jsonl').open('x') as stream:
            while not self.event.is_set():
                row = {'monotonic_s': time.monotonic(), 'stage': self.stage,
                       'elapsed_s': time.monotonic() - self.started}
                try:
                    pids = [os.getpid()]
                    if self.worker.process:
                        pids.append(self.worker.process.pid)
                    sim = self.run_dir / 'simulator/process.json'
                    if sim.exists():
                        try:
                            pids.append(json.loads(sim.read_text())['pid'])
                        except json.JSONDecodeError:
                            pass  # exclusive manifest write may be in progress
                    row.update(resource_snapshot(pids))
                    self.reason = limit_reason(row)
                    if row['elapsed_s'] > self.max_duration_s:
                        self.reason = f'Whole model/simulator run exceeded {self.max_duration_s} seconds'
                except Exception as exc:
                    self.reason = f'Resource monitoring failed: {type(exc).__name__}: {exc}'
                row['guard_reason'] = self.reason
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                if self.reason:
                    # SIGINT raises KeyboardInterrupt in the main thread, using
                    # normal owned-process finally blocks. Never signal other jobs.
                    os.kill(os.getpid(), signal.SIGINT)
                    return
                self.event.wait(1)

    def stop(self):
        self.event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=6)

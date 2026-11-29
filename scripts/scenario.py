#!/usr/bin/env python3
"""Exp04 episode flights on the direct execution layer, by camera alone.

    scenario.sh fly       --scenario town10hd-ep-e1e2-045 [--adapter DIR] [--observation-policy P] [--dry-run]
    scenario.sh qualify   --scenario town10hd-ep-e1e2-045 [--turn-rates 4.5,7,10]
    scenario.sh batch     --scenario town10hd-ep-e1e2-045 [--adapter DIR] --flights 5 --output DIR [--note TEXT]
    scenario.sh collect   --scenario town10hd-ep-e1e2-045 --seed N [--wrong-action-rate 0.2] [--start-jitter]
    scenario.sh summarize --batch DIR

An episode flies at 45, 48 or 52 m and ends in hover.

fly loads OpenFly (the public weights unless --adapter) and flies the task in
configs/scenarios/<scenario>/task.json once. qualify flies a fixed script of
official actions without loading any model. batch runs fly as separate
processes and keeps going after failures; rerunning the same --output resumes
it, and it halts before a flight (recording nothing) when disk or memory is
short. Each flight leaves metrics.json; a batch leaves summary.json.
"""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
import uuid

from uav_nav.sim import PROJECT_ROOT as ROOT, clean_env, dump_json
from uav_nav import sim  # noqa: E402

OUTPUTS = ROOT/'outputs/scenarios'
MIN_FREE_BYTES = 5*2**30
MIN_AVAILABLE_BYTES = 8*2**30
# Hover, forward 3/6/9 m, the turns, climb and descend 3 m, forward 3 m, STOP (brake, then land).
QUALIFICATION_SCRIPT = [1, 8, 9, 2, 3, 4, 5, 1, 0]
SOURCES = ('scripts/scenario.py', 'src/uav_nav/scenario_flight.py',
           'src/uav_nav/scenario_metrics.py', 'src/uav_nav/bridge.py', 'src/uav_nav/navigation.py',
           'src/uav_nav/geometry.py', 'src/uav_nav/velocity_control.py',
           'src/uav_nav/scenario_flight.py', 'src/uav_nav/model_ipc.py', 'src/uav_nav/openfly_runtime.py',
           'src/uav_nav/openfly_actions.py', 'src/uav_nav/takeoff.py',
           'scripts/openfly_worker.py', 'src/uav_nav/teacher.py', 'src/uav_nav/sim.py',
           'src/uav_nav/camera.py')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True)


def resources_ok():
    """Free disk and available memory for one more flight, and the numbers."""
    from uav_nav.resource_guard import resource_snapshot
    free, available = shutil.disk_usage(ROOT/'outputs').free, resource_snapshot()['host_available_bytes']
    return free >= MIN_FREE_BYTES and available >= MIN_AVAILABLE_BYTES, {'disk_free_bytes': free,
                                                                         'memory_available_bytes': available}


def settled_spawn(client, timeout_s=60.):
    """Wait for the passive spawn to come to rest; nothing is commanded."""
    import numpy as np
    from uav_nav.camera import _vector
    deadline, history = time.monotonic()+timeout_s, []
    while time.monotonic() < deadline:
        history.append(_vector(client.simGetObjectPose('SimpleFlight').position))
        if len(history) >= 6 and max(float(np.linalg.norm(p-history[-1])) for p in history[-6:]) < .02:
            return
        time.sleep(.5)
    raise TimeoutError('The drone did not come to rest within 60 s of spawning')


def jittered(task, seed):
    """The task with its spawn moved and turned: by its start_jitter_range along and across its first
    heading, else up to 1.5 m along each axis and 4 deg."""
    import copy
    import math
    import random
    rng = random.Random(f'start-{seed}')
    limits = task.get('start_jitter_range')
    if limits is None:
        dx, dy, dyaw = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(-4., 4.)
    else:
        along, across = rng.uniform(-limits['along_m'], limits['along_m']), rng.uniform(-limits['across_m'], limits['across_m'])
        dyaw, heading = rng.uniform(-limits['yaw_deg'], limits['yaw_deg']), math.radians(task['initial_yaw_deg'])
        dx = along*math.cos(heading)-across*math.sin(heading)
        dy = along*math.sin(heading)+across*math.cos(heading)
    task = copy.deepcopy(task)
    task['airsim_vehicle_spawn'].update(X=task['airsim_vehicle_spawn']['X']+dx, Y=task['airsim_vehicle_spawn']['Y']+dy,
                                        Yaw=task['airsim_vehicle_spawn']['Yaw']+dyaw)
    task['start_carla_m'] = [task['start_carla_m'][0]+dx, task['start_carla_m'][1]+dy, task['start_carla_m'][2]]
    task['initial_yaw_deg'] += dyaw
    task['start_jitter'] = {'seed': seed, 'dx_m': dx, 'dy_m': dy, 'dyaw_deg': dyaw}
    return task


def model_command(output, adapter, metadata):
    """The OpenFly worker for the public weights (adapter None) or an adapter with its metadata."""
    from uav_nav.scenario_flight import model_unnorm_key
    return [str(ROOT/'.venv-openfly/bin/python'), '-B', str(ROOT/'scripts/openfly_worker.py'),
            '--output', str(output/'model'), '--vision-device', 'cpu', '--vision-storage', 'mmap',
            '--precision', 'nf4', '--unnorm-key', model_unnorm_key(metadata), '--gpu-yield-layers', '0',
            *(['--adapter', str(adapter)] if adapter else [])]


def fly(task, *, adapter=None, script=None, turn_rates=None, dry_run=False, policy='stop_then_infer_v1',
        teacher=None):
    from uav_nav.model_ipc import ModelClient
    from uav_nav.resource_guard import ResourceGuard
    from uav_nav.scenario_flight import (TURN_RATE_DEG_S, adapter_metadata, check_observation_policy,
                                         execution_profile, model_unnorm_key, run_task, spawn_settings)
    from uav_nav.scenario_metrics import action_report, flight_metrics
    began = time.monotonic()
    sim.conflicts()
    ready, numbers = resources_ok()
    if not ready:
        raise RuntimeError(f'Need {MIN_FREE_BYTES/2**30:.0f} GiB free disk and {MIN_AVAILABLE_BYTES/2**30:.0f} GiB '
                           f'available memory: {numbers}')
    adapter = None if adapter is None else Path(adapter).resolve()
    metadata = adapter_metadata(adapter) if adapter is not None else None
    if teacher is None and script is None:
        check_observation_policy(policy, metadata)
    rates = {index: rate for index, rate in enumerate(turn_rates or []) if rate}
    spec, profile = execution_profile(TURN_RATE_DEG_S, tracker_turn_rate_deg_s=max(rates.values(), default=None),
                                     policy=policy)
    plan = {'scenario_id': task['scenario_id'], 'task_file': task['task_file'], 'model_used': script is None,
            'adapter': str(adapter) if adapter else None,
            'adapter_metadata': None if metadata is None else {'sha256': sha256(adapter/'adapter.json'),
                **{key: metadata.get(key) for key in ('teacher_protocol', 'task_observation_policy', 'history_policy')}},
            'observation_policy': policy, 'profile_spec': spec, 'script': script,
            'turn_rates_by_decision': rates or None, 'resources': numbers, 'teacher': teacher,
            'start_jitter': task.get('start_jitter')}
    if dry_run:
        print(json.dumps({'dry_run': True, **plan}, ensure_ascii=False))
        return 0
    kind = 'qualify' if script is not None else 'collect' if teacher is not None else 'flight'
    output = OUTPUTS/task['scenario_id']/f"{kind}-{dt.datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    output.mkdir(parents=True)
    if teacher is not None:
        from uav_nav.teacher import teacher_files
        plan['teacher_files'] = teacher_files(ROOT/'configs/scenarios'/task['scenario_id'])
    dump_json(output/'run_manifest.json', {**plan, 'git_commit': git('rev-parse', 'HEAD').strip(),
              'git_status': git('status', '--short'), 'files_sha256': {name: sha256(ROOT/name) for name in SOURCES},
              'adapter_weights_sha256': sha256(adapter/'adapter.safetensors') if adapter else None,
              'model_dir': 'models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99'})
    worker = types.SimpleNamespace(process=None, adapter_directory=None)
    if teacher is not None:
        from uav_nav.teacher import TeacherWorker, load_teacher
        following = teacher.get('follow_model') is not None
        worker = TeacherWorker(output, load_teacher(ROOT/'configs/scenarios'/task['scenario_id'], task),
                                    ROOT/'models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99/config.json',
                                    wrong_action_rate=teacher['wrong_action_rate'], seed=teacher['seed'],
                                    follows_model=following, decision_delay=not following)
        if following:   # DAgger: the model infers on every frame; its action is flown where the teacher allows.
            from uav_nav.teacher import DaggerWorker
            resident = Path(teacher['follow_model']).resolve()
            resident_metadata = adapter_metadata(resident)
            env = clean_env()
            env.pop('LD_LIBRARY_PATH', None)
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', MALLOC_ARENA_MAX='2')
            client = ModelClient(model_command(output, resident, resident_metadata), env, output)
            worker = DaggerWorker(worker, client, output, resident)
            worker.unnorm_key = model_unnorm_key(resident_metadata)
    elif script is None:
        env = clean_env()
        env.pop('LD_LIBRARY_PATH', None)
        env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', MALLOC_ARENA_MAX='2')
        worker = ModelClient(model_command(output, adapter, metadata), env, output)
        worker.adapter_directory = str(adapter) if adapter else None
        worker.unnorm_key = model_unnorm_key(metadata)
    guard = ResourceGuard(output, worker, max_duration_s=int(task['budget']['navigation_timeout_s'])+900)
    result = {'passed': False, 'errors': [], 'output': str(output)}
    print('SCENARIO_START ' + str(output), flush=True)

    def setup(out):
        import airsim
        client = airsim.MultirotorClient(timeout_value=30)
        try:
            client.confirmConnection()
            settled_spawn(client)
            return run_task(client, airsim, out, worker if script is None else None, task, profile_spec=spec,
                            script=script, turn_rates=rates, policy=policy)['passed']
        finally:
            client.client.close()
    try:
        guard.start()
        if script is None:
            dump_json(output/'model_ready.json', worker.start())   # The model, or the teacher standing in for it.
        guard.stage = 'scenario_navigation'
        code = sim.run_session(sim.simulator_binary(),
            argparse.Namespace(map=task['map'], quality='Low', resolution=(1280, 720)), setup=setup,
            output_directory=output, settings_transform=lambda settings: spawn_settings(settings, task),
            model_used=script is None and teacher is None, purpose='scenario_' + kind, stop_after_s=3.)
        result['simulator'] = json.loads((output/'result.json').read_text())
        result['passed'] = code == 0
    except (Exception, KeyboardInterrupt) as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:
        guard.stop()
        result['resource_guard_reason'] = guard.reason
        result['model_shutdown'] = worker.close() if script is None else None
        result['wall_time_s'] = time.monotonic()-began
        dump_json(output/'closed_loop.json', result)
    if (output/'flight/summary.json').is_file():
        metrics = flight_metrics(output/'flight', task)
        simulator = result.get('simulator') or {}
        metrics.update(run=str(output.relative_to(ROOT)), wall_time_s=result['wall_time_s'],
                       processes_closed=bool(simulator.get('shutdown', {}).get('passed')
                                             and all(simulator.get('ports_released', {}).values() or [False])
                                             and (script is not None or result['model_shutdown'].get('passed'))),
                       run_errors=result['errors'] + ([guard.reason] if guard.reason else []))
        dump_json(output/'metrics.json', metrics)
        if script is not None:
            dump_json(output/'qualification.json', action_report(output/'flight'))
        print('SCENARIO_METRICS ' + json.dumps({key: metrics.get(key) for key in
              ('success', 'failure_reason', 'navigation_error_m', 'path_efficiency', 'spl', 'collision',
               'navigation_time_s', 'actions_executed', 'wall_time_s')}, ensure_ascii=False), flush=True)
    return 0 if result['passed'] else 1


def batch(task, *, adapter, flights, output, note, policy, jitter_from=None):
    from uav_nav.scenario_metrics import batch_summary
    output.mkdir(parents=True, exist_ok=True)
    path = output/'summary.json'
    plan = {'scenario_id': task['scenario_id'], 'task_file': task['task_file'],
            'adapter': str(Path(adapter).resolve()) if adapter else None, 'flights_planned': flights, 'note': note,
            'observation_policy': policy, 'start_jitter_from': jitter_from}
    state = json.loads(path.read_text()) if path.is_file() else {**plan, 'git_commit': git('rev-parse', 'HEAD').strip(),
                                                                 'git_status': git('status', '--short'), 'flights': []}
    if any(state.get(key) != value for key, value in plan.items()):
        raise SystemExit('This output belongs to another scenario, adapter, batch size or note')
    command = ['bash', str(ROOT/'scripts/scenario.sh'), 'fly', '--scenario', task['scenario_id'],
               *(['--adapter', str(adapter)] if adapter else []), '--observation-policy', policy]
    for number in range(len(state['flights'])+1, flights+1):
        # Flight k of a jittered batch starts from the spawn of seed jitter_from+k-1.
        jitter = [] if jitter_from is None else ['--start-jitter-seed', str(jitter_from+number-1)]
        ready, numbers = resources_ok()
        if not ready:
            print(f'HALTED before flight {number}: {numbers}', flush=True)
            return 2
        before = set((OUTPUTS/task['scenario_id']).glob('flight-*'))
        began = time.monotonic()
        with (output/f'{number:02d}.log').open('w') as log:
            code = subprocess.call(command+jitter, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        wall = time.monotonic()-began
        runs = sorted(set((OUTPUTS/task['scenario_id']).glob('flight-*'))-before)
        if len(runs) != 1:
            raise SystemExit(f'Flight {number} started {len(runs)} runs (exit {code}); see {output}/{number:02d}.log')
        metrics_path = runs[0]/'metrics.json'
        metrics = (json.loads(metrics_path.read_text()) if metrics_path.is_file() else
                   {'run': str(runs[0].relative_to(ROOT)), 'success': False, 'failure_reason': f'no metrics (exit {code})'})
        state['flights'].append({'number': number, 'exit_code': code, 'process_wall_time_s': wall, 'resources': numbers,
                                 **metrics})
        state['report'] = batch_summary(state['flights'])
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(state, indent=1)+'\n'); tmp.replace(path)
        print(json.dumps({key: metrics.get(key) for key in ('run', 'success', 'failure_reason')}), flush=True)
    print(json.dumps(state['report']), flush=True)
    return 0


def summarize(directory):
    from uav_nav.scenario_flight import load_task
    from uav_nav.scenario_metrics import batch_summary, flight_metrics
    path = Path(directory)/'summary.json'
    state = json.loads(path.read_text())
    task = load_task(state['scenario_id'])
    for flight in state['flights']:   # Rescore from the records, keeping what only the batch measured.
        kept = {key: flight.get(key) for key in ('number', 'exit_code', 'process_wall_time_s', 'resources',
                                                  'run', 'wall_time_s', 'processes_closed', 'run_errors')}
        flight.clear(); flight.update(kept, **flight_metrics(ROOT/kept['run']/'flight', task))
    state['report'] = batch_summary(state['flights'])
    path.write_text(json.dumps(state, indent=1)+'\n')
    print(json.dumps(state['report'], indent=1))
    return 0


def main(argv=None):
    from uav_nav.scenario_flight import load_task
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('fly', 'qualify', 'batch', 'collect'):
        command = commands.add_parser(name)
        command.add_argument('--scenario', required=True)
        if name in ('fly', 'batch'):
            command.add_argument('--adapter', type=Path, help='LoRA directory; the public weights without it')
        if name == 'fly':
            command.add_argument('--dry-run', action='store_true')
            command.add_argument('--start-jitter-seed', type=int, help='Start from the jittered spawn of this seed')
        if name == 'batch':
            command.add_argument('--start-jitter-from', type=int, help='Jitter flight k with seed FROM+k-1')
        if name == 'collect':
            command.add_argument('--seed', type=int, required=True)
            command.add_argument('--wrong-action-rate', type=float, default=0.)
            command.add_argument('--start-jitter', action='store_true')
            command.add_argument('--follow-model', type=Path, help='DAgger: adapter whose actions are flown where safe')
        if name in ('fly', 'batch'):
            command.add_argument('--observation-policy', default='stop_then_infer_v1',
                                 choices=('stop_then_infer_v1', 'forward_lead_preview_v1', 'action_start_v1'),
                                 help='stop_then_infer_v1: a frame at rest after every action; forward_lead_preview_v1: '
                                      'frames in motion, forward ones early enough to chain forward actions; '
                                      'action_start_v1: a frame as each action starts, with that action named')
        if name == 'qualify':
            command.add_argument('--turn-rates', help='Comma-separated rates for the script\'s turns, one per turn; '
                                                      'repeats the turn pair once per extra pair of rates')
        if name == 'batch':
            command.add_argument('--flights', type=int, required=True)
            command.add_argument('--output', type=Path, required=True)
            command.add_argument('--note', default='')
    commands.add_parser('summarize').add_argument('--batch', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'summarize':
        return summarize(args.batch)
    task = load_task(args.scenario)
    if args.command == 'fly':
        if args.start_jitter_seed is not None:
            task = jittered(task, args.start_jitter_seed)
        return fly(task, adapter=args.adapter, dry_run=args.dry_run, policy=args.observation_policy)
    if args.command == 'collect':
        teacher = {'seed': args.seed, 'wrong_action_rate': args.wrong_action_rate, 'start_jitter': args.start_jitter,
                   'follow_model': str(args.follow_model) if args.follow_model else None}
        return fly(jittered(task, args.seed) if args.start_jitter else task, teacher=teacher, policy='action_start_v1')
    if args.command == 'batch':
        return batch(task, adapter=args.adapter, flights=args.flights, output=args.output, note=args.note,
                     jitter_from=args.start_jitter_from,
                     policy=args.observation_policy)
    script, rates = list(QUALIFICATION_SCRIPT), None
    if args.turn_rates:
        values = [float(value) for value in args.turn_rates.split(',')]
        if len(values) % 2:
            raise SystemExit('--turn-rates takes rates in left/right pairs')
        turns = script.index(2)
        script[turns:turns+2] = [2, 3]*(len(values)//2)
        rates = [None]*len(script)
        rates[turns:turns+len(values)] = values
    return fly(task, script=script, turn_rates=rates)


if __name__ == '__main__':
    sys.exit(main())

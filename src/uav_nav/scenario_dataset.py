"""Training rows from finished teacher collection flights.

Each accepted decision of a flight that completed the route becomes one row: the
three onboard frames the navigation stack actually used, the instruction exactly
as the model would have read it (with the action in flight named, under
action_start_v1), and the teacher's label for the pose where the next action
starts. A deliberate wrong action is flown but never a label.
"""
import json
from pathlib import Path

from .teacher import DECISION_LOG, TEACHER_PROTOCOL
from .scenario_flight import ACTION_START_POLICY, decision_instruction

# Start-jitter seeds kept for test flights; never training data.
RESERVED_SEEDS = range(800, 900)


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def flight_rows(run, task, *, incomplete=False, teacher_now=None):
    """Rows of one collection flight; one that did not complete the route gives none unless incomplete
    is set (DAgger flights fly the model's actions too; their labels hold wherever no collision happened)."""
    run = Path(run).resolve()
    started = run/'model_ready.json'
    if not (run/'metrics.json').is_file() or not started.is_file():
        return []
    if json.loads(started.read_text()).get('teacher_protocol') != TEACHER_PROTOCOL:
        raise ValueError(f'{run} is not a route-teacher collection flight')
    metrics = json.loads((run/'metrics.json').read_text())
    if metrics.get('collision') or metrics.get('success') is not True and not incomplete:
        return []
    summary = json.loads((run/'flight/summary.json').read_text())
    if summary.get('observation_policy') != ACTION_START_POLICY:
        raise ValueError(f'{run} was not flown under {ACTION_START_POLICY}')
    teacher = {row['request_id']: row for row in _jsonl(run/DECISION_LOG)}
    rows = []
    for decision in summary['navigation']['decisions']:
        state = teacher[decision['ipc_request_id']]
        if state['images'] != decision['images']:
            raise ValueError(f'{run}: teacher and flight saw different frames')
        instruction = decision_instruction(task['instruction'], state['in_flight_action_id'])
        if decision.get('instruction') != instruction or state['instruction'] != instruction:
            raise ValueError(f'{run}: the flight asked something else than the teacher recorded')
        # Labels come from the teacher as it stands now, for the logged pose, so flights collected
        # before a teacher fix agree with those after it.
        label = teacher_now.label(tuple(state['action_start_pose_carla'])) if teacher_now else state['label_action_id']
        rows.append({'sample_id': f'{run.name}/{decision["index"]:02d}', 'episode': run.name,
                     'decision_index': decision['index'], 'images': decision['images'], 'instruction': instruction,
                     'action_id': label, 'logged_label_action_id': state['label_action_id'], 'executed_action_id': state['executed_action_id'],
                     'in_flight_action_id': state['in_flight_action_id'], 'task': task['scenario_id'],
                     'source_task': task['scenario_id'], 'observation_policy': ACTION_START_POLICY})
    return rows


def scenario_fields(tasks):
    """What an adapter trained on these scenarios records about them."""
    fields = {'scenario_id': '+'.join(task['scenario_id'] for task in tasks), 'instruction': tasks[0]['instruction']}
    if len(tasks) > 1:
        fields['scenarios'] = {task['scenario_id']: task['instruction'] for task in tasks}
    return fields


def select_runs(scenario_output_dirs, *, validation_scenarios):
    """The collection flights (collect-*) under each scenario's output folder, sorted for build_dataset.

    A DAgger flight (its teacher followed a model) is training data even if it did not finish the route;
    every teacher flight of the validation scenarios is held out for validation; a flight that left no
    metrics.json is listed but gives no rows.
    """
    found = {'runs': [], 'validation_runs': [], 'incomplete_runs': [], 'flights': []}
    for folder in scenario_output_dirs:
        for run in sorted(Path(folder).glob('collect-*')):
            teacher = json.loads((run/'run_manifest.json').read_text())['teacher']
            entry = {'run': f'{run.parent.name}/{run.name}', 'seed': teacher['seed']}
            if not (run/'metrics.json').is_file():
                found['flights'].append({**entry, 'kind': 'no metrics'})
                continue
            metrics = json.loads((run/'metrics.json').read_text())
            dagger = teacher.get('follow_model') is not None
            found['flights'].append({**entry, 'kind': 'dagger' if dagger else 'teacher',
                                     'success': metrics.get('success'), 'collision': bool(metrics.get('collision'))})
            if dagger:
                found['runs'].append(run); found['incomplete_runs'].append(run)
            else:
                held = Path(folder).name in validation_scenarios
                found['validation_runs' if held else 'runs'].append(run)
    return found


def build_dataset(runs, output_path, task, *, validation_runs=(), incomplete_runs=(), teacher_now=None, reserved_seeds=()):
    """All rows in one JSON file; whole flights are held out for validation.

    task and teacher_now are one scenario's, or {scenario id: ...} for runs of several, each run
    under outputs/scenarios/<scenario id>/. With reserved_seeds (seeds kept for acceptance), a flight
    whose run_manifest.json names one of them, or names no seed, is refused.
    """
    if isinstance(task, dict) and 'scenario_id' not in task and teacher_now is not None and not isinstance(teacher_now, dict):
        raise ValueError('Runs of several scenarios need one teacher per scenario, {scenario id: teacher}')
    held_out = {Path(run).resolve().name for run in validation_runs}
    rows, skipped = [], []
    def pick(value, run, what):
        if not isinstance(value, dict) or 'scenario_id' in value:
            return value
        if run.parent.name not in value:
            raise ValueError(f'No {what} given for {run.parent.name}/{run.name}')
        return value[run.parent.name]
    for run in sorted({Path(run).resolve() for run in [*runs, *validation_runs]}):
        if reserved_seeds:
            manifest = run/'run_manifest.json'
            seed = (json.loads(manifest.read_text()).get('teacher') or {}).get('seed') if manifest.is_file() else None
            if seed is None or seed in reserved_seeds:
                raise ValueError(f'{run.parent.name}/{run.name} flew seed {seed}: reserved for acceptance or not recorded')
        found = flight_rows(run, pick(task, run, 'task'),
                            incomplete=run.name in {Path(r).resolve().name for r in incomplete_runs},
                            teacher_now=pick(teacher_now, run, 'teacher'))
        if not found:
            skipped.append(run.name)
        for row in found:
            row['split'] = 'validation' if run.name in held_out else 'train'
        rows += found
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=1)+'\n')
    return {'rows': len(rows), 'train': sum(r['split'] == 'train' for r in rows),
            'validation': sum(r['split'] == 'validation' for r in rows),
            'skipped_incomplete_flights': skipped, 'path': str(output_path),
            'relabelled_rows': sum(r['action_id'] != r['logged_label_action_id'] for r in rows)}

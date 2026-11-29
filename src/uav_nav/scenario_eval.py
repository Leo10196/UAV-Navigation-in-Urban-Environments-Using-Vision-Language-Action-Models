"""Fixed test sets: the same starts for every model of a comparison, and one report per model ("arm").

A test set (exp04_eval_set_v1) lists episodes, each a scenario flown from its own start, with the groups
it declares (legs, turn, novel). Each arm flies every episode once, one batch of one flight per episode,
through scripts/scenario.sh, which writes <arm>/<label>/summary.json; rates are reported over the flights
flown, with a Wilson 95% interval, for all episodes and for each value of each group. Each flight is
checked against the arm's plan.
"""
from collections import Counter
import json
import math
from pathlib import Path
import shlex
import statistics

import numpy as np

from .scenario_metrics import batch_summary

EPISODE_SCHEMA = 'exp04_eval_set_v1'


def load_eval_set(path):
    eval_set = json.loads(Path(path).read_text())
    if eval_set.get('schema') != EPISODE_SCHEMA:
        raise ValueError(f'{path} is not an {EPISODE_SCHEMA} test set')
    ids = [e['id'] for e in eval_set['episodes']]
    if len(set(ids)) != len(ids) or eval_set['flights_per_model'] != len(ids):
        raise ValueError(f'{path}: an episode appears twice, or the flight count is not the episode count')
    return eval_set


def eval_starts(eval_set):
    """{label, scenario, seed (None), groups} of every episode, in the set's order."""
    return [{'label': e['id'], 'scenario': e['scenario'], 'seed': None, 'groups': e['groups']}
            for e in eval_set['episodes']]


def eval_jobs(eval_set, *, output, policy, adapter=None, note=''):
    """One drive.sh line per start: a one-flight batch into output/<label>."""
    jobs = []
    for s in eval_starts(eval_set):
        label, seed = s['label'], s['seed']
        parts = ['bash', 'scripts/scenario.sh', 'batch', '--scenario', s['scenario'],
                 *(['--adapter', str(adapter)] if adapter else []), '--observation-policy', policy, '--flights', '1',
                 *(['--start-jitter-from', str(seed)] if seed is not None else []),
                 '--output', f'{output}/{label}', '--note', note]
        jobs.append((label, shlex.join(parts)))
    return jobs


def wilson(successes, flights, z=1.96):
    if flights < 1:
        raise ValueError('A rate needs at least one flight')
    p, d = successes/flights, 1+z*z/flights
    centre, half = (p+z*z/(2*flights))/d, z*math.sqrt(p*(1-p)/flights+z*z/(4*flights*flights))/d
    return max(0., centre-half), min(1., centre+half)


BATCH_FIELDS = ('scenario_id', 'adapter', 'observation_policy', 'start_jitter_from', 'git_commit', 'git_status')


def read_flights(arm_dir, eval_set):
    """The arm's flights in the set's order, from the summary.json each start's batch wrote; a start
    without one was not flown. A flight that left no metrics is a failure (the batch records why)."""
    flights = []
    for label in (s['label'] for s in eval_starts(eval_set)):
        path = Path(arm_dir)/label/'summary.json'
        state = json.loads(path.read_text()) if path.is_file() else {}
        if state.get('flights'):
            flights.append({**state['flights'][0], 'label': label, 'batch': {key: state.get(key) for key in BATCH_FIELDS}})
    return flights


def check_arm(plan, eval_set, flights, root):
    """Each flight against the arm's plan and the set: scenario, start, adapter, policy, commit, clean tree."""
    starts = {s['label']: s for s in eval_starts(eval_set)}
    model = plan['model']
    adapter = None if isinstance(model, str) else str((Path(root)/model['path']).resolve())
    problems = []
    for f in flights:
        start = starts[f['label']]
        batch, wrong = f['batch'], []
        expected = {'scenario_id': start['scenario'], 'start_jitter_from': start['seed'],
                    'observation_policy': plan['observation_policy'], 'git_commit': plan['git_commit'], 'git_status': ''}
        wrong += [f'{key} {batch.get(key)!r} (plan: {value!r})' for key, value in expected.items() if batch.get(key) != value]
        flown = None if batch.get('adapter') is None else str(Path(batch['adapter']).resolve())
        if flown != adapter:
            wrong.append(f'adapter {flown!r} (plan: {adapter!r})')
        problems += [f"{f['label']}: {item}" for item in wrong]
    return problems


def failure_class(flight):
    route = flight.get('route') or {}
    if flight.get('success'):
        return 'success'
    if str(flight.get('failure_reason', '')).startswith('no metrics'):
        return 'no metrics'
    if flight.get('collision'):
        return 'collision'
    if str(flight.get('failure_reason', '')).startswith('program error'):
        return 'program error'
    if not flight.get('actions_executed'):
        return 'no action flown'
    stop = flight.get('model_explicit_stop')
    if route.get('route_followed') is None:   # An official episode whose route cannot be missed.
        return 'STOP beyond 20 m' if stop else 'no STOP'
    if route.get('route_followed'):
        return 'route followed, STOP beyond 20 m' if stop else 'route followed, no STOP'
    return 'wrong route, STOP' if stop else 'wrong route, no STOP'


def speed(flights):
    """Seconds per executed action and path speed (medians over flights of at least five actions), and
    same-direction and forward boundaries crossed in motion, summed: how continuous the flights were."""
    timed = [f for f in flights if (f.get('actions_executed') or 0) >= 5 and f.get('navigation_time_s')]
    total = lambda key: sum((f.get('continuity') or {}).get(key, 0) for f in flights)
    median = lambda values: statistics.median(values) if values else None
    return {'flights_with_5_or_more_actions': len(timed),
            's_per_action_median': median([f['navigation_time_s']/f['actions_executed'] for f in timed]),
            'path_speed_m_s_median': median([f['path_length_m']/f['navigation_time_s'] for f in timed]),
            'same_direction_boundaries_in_motion': [total('handed_over_in_motion'), total('same_direction_boundaries')],
            'forward_boundaries_in_motion': [total('forward_handed_over_in_motion'), total('forward_boundaries')]}


def _group(flights):
    if not flights:
        return {'flights': 0}
    count = lambda test: sum(bool(test(f)) for f in flights)
    tests = {'success': lambda f: f.get('success'), 'oracle_success': lambda f: (f.get('route') or {}).get('oracle_success'),
             'route_followed': lambda f: (f.get('route') or {}).get('route_followed'),
             'model_explicit_stop': lambda f: f.get('model_explicit_stop'), 'collision': lambda f: f.get('collision')}
    errors = [f['navigation_error_m'] for f in flights if f.get('navigation_error_m') is not None]
    group = {'flights': len(flights)}
    for name, test in tests.items():
        # Route following is a rate over the flights it applies to (None: an official episode that cannot miss it).
        counted = [f for f in flights if name != 'route_followed' or test(f) is not None]
        k, n = count(test), len(counted)
        group[name] = {'count': k, 'of': n, 'rate': k/n if n else None, 'wilson95': wilson(k, n) if n else None}
    group['navigation_error_m'] = {'mean': float(np.mean(errors)) if errors else None,
                                   'median': float(np.median(errors)) if errors else None, 'flights': len(errors)}
    group['spl_mean'] = float(np.mean([f.get('spl') or 0. for f in flights]))
    times = [f['navigation_time_s'] for f in flights if f.get('navigation_time_s') is not None]
    group['navigation_time_s_median'] = statistics.median(times) if times else None
    return group


def arm_report(eval_set, flights):
    starts = eval_starts(eval_set)
    groups = {s['label']: s['groups'] for s in starts}
    names = {}   # Group name -> its values, in the order the set first gives them.
    for s in starts:
        for name, value in s['groups'].items():
            names.setdefault(name, {}).setdefault(value, None)
    return {'planned': len(starts), 'flown': len(flights),
            'complete': [f['label'] for f in flights] == [s['label'] for s in starts],
            'all': _group(flights),
            'groups': {name: {value: _group([f for f in flights if groups.get(f['label'], {}).get(name) == value])
                              for value in values} for name, values in names.items()},
            'speed': speed(flights), 'failure_classes': dict(Counter(failure_class(f) for f in flights).most_common()),
            'batch_summary': batch_summary(flights)}

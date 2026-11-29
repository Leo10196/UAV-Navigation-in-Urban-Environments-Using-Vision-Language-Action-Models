"""Score a scenario flight, and a batch of them, from the files the flight left.

Pure functions: nothing here talks to the simulator or the model, so a run can
be rescored offline. Positions are AirSim local NED in the records; the flight's
measured global-minus-local offset and the task's CARLA origin turn them into
CARLA world metres, the frame the task's geometry is written in.
"""
import json
import math
from pathlib import Path

import numpy as np

NAVIGATION_PHASE = 'super_velocity_navigation'
# OpenFly's own evaluation (train/eval.py): success is ending within the goal radius, STOP or not; here also no collision.
OFFICIAL_PROTOCOL = 'official_episode_v1'


def to_carla(local_ned, offset, origin_carla):
    """AirSim local NED -> CARLA world: x and y keep their sense, z points up."""
    g = np.asarray(local_ned, dtype=float)+np.asarray(offset, dtype=float)
    o = np.asarray(origin_carla, dtype=float)
    return [float(o[0]+g[0]), float(o[1]+g[1]), float(o[2]-g[2])]


def path_length(points):
    points = np.asarray(points, dtype=float)
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()) if len(points) > 1 else 0.


def spread(values):
    values = [float(v) for v in values]
    if not values:
        return {'count': 0, 'median': None, 'p95': None, 'max': None}
    return {'count': len(values), 'median': float(np.median(values)),
            'p95': float(np.percentile(values, 95)), 'max': max(values)}


def route_score(task, track):
    """An official episode passes when the flight's last point is within the goal radius.
    The turn points, in order, and the closest pass are reported apart."""
    route = task['route']
    points, goal = route['waypoints_carla_xy_m'], route['waypoints_carla_xy_m'][-1]
    reached, k = [False]*(len(points)-1), 0
    for row in track:
        while k < len(reached) and math.dist(row['carla_xyz_m'][:2], points[k]) <= route['waypoint_radius_m']:
            reached[k], k = True, k+1
    closest = min((math.dist(row['carla_xyz_m'][:2], goal) for row in track), default=None)
    followed = all(reached)
    ended = bool(track) and math.dist(track[-1]['carla_xyz_m'][:2], goal) <= route['goal_radius_m']
    checks = {'ended_within_goal_radius': ended}
    # An episode of one leg has no turn point to miss, and one that starts inside its turn point's radius
    # has reached it before flying: there the route cannot be missed and is not reported.
    if not reached or (track and math.dist(track[0]['carla_xyz_m'][:2], points[0]) <= route['waypoint_radius_m']):
        followed = None
    return {'passed': all(checks.values()), 'checks': checks,
            'route': {'waypoints_reached': reached, 'route_followed': followed, 'min_goal_distance_m': closest,
                      'oracle_success': closest is not None and closest <= route['goal_radius_m']}}


def goal_error_m(task, xyz):
    """Horizontal distance from where the flight ended to the goal."""
    return math.dist(xyz[:2], task['route']['waypoints_carla_xy_m'][-1])


def _jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def failure_reason(summary, navigation, stages):
    if summary.get('collision'):
        return 'collision with ' + str(summary['collision'].get('object_name'))
    if navigation.get('error'):
        return navigation['error']
    if summary.get('errors') and navigation.get('stop_reason') is None:
        return summary['errors'][0]
    if navigation.get('stop_reason') == 'decoder_fallback_stop':
        return 'decoder fallback STOP (no explicit STOP)'
    if stages is not None and not stages['passed']:
        failed = [name for name, ok in stages['checks'].items() if not ok]
        return f"{navigation.get('stop_reason')}; stages not met: " + ', '.join(failed)
    return None


def flight_metrics(flight_dir, task):
    """metrics.json content of one flight, from flight/ records."""
    if task['evaluation_protocol'] != OFFICIAL_PROTOCOL:
        raise ValueError('Only official episodes are scored: ' + str(task['evaluation_protocol']))
    flight_dir = Path(flight_dir)
    summary = json.loads((flight_dir/'summary.json').read_text())
    navigation = summary.get('navigation') or {}
    offset, origin = summary.get('global_minus_local_ned_m'), task['origin_carla_m']
    metrics = {'schema': 'scenario_flight_metrics_v1', 'scenario_id': task['scenario_id'],
               'model_adapter': summary.get('model_adapter'), 'decision_source': summary.get('decision_source'),
               'observation_policy': summary.get('observation_policy'),
               'success': False, 'model_explicit_stop': navigation.get('stop_reason') == 'model_explicit_stop',
               'stop_reason': navigation.get('stop_reason'), 'collision': summary.get('collision') is not None,
               'collision_detail': summary.get('collision'), 'errors': summary.get('errors', [])}
    if offset is None:   # Never airborne with a scoring frame: nothing was navigated.
        metrics.update(failure_reason=failure_reason(summary, navigation, None) or 'no navigation',
                       navigation_error_m=None, path_length_m=0., spl=0., path_efficiency=None)
        return metrics
    rows = [r for r in _jsonl(flight_dir/'telemetry.jsonl') if r.get('phase') == NAVIGATION_PHASE]
    started = (navigation.get('initial_hover') or {}).get('ended_monotonic_s')
    track = [{'monotonic_s': r['monotonic_s'],
              'carla_xyz_m': to_carla([r['vehicle_pose']['position'][k] for k in ('x_val', 'y_val', 'z_val')],
                                      offset, origin)}
             for r in rows if started is not None and r['monotonic_s'] >= started]
    # Scripted qualification decisions have no camera frame and no inference.
    decisions = [d for d in navigation.get('decisions', []) if 'capture_body_pose' in d]
    observations = [{'index': d['index'], 'monotonic_s': d['capture_ended_monotonic_s'], 'sample_passed': True,
                     'carla_xyz_m': to_carla([d['capture_body_pose']['position'][k] for k in ('x_val', 'y_val', 'z_val')],
                                             offset, origin)} for d in decisions]
    terminal = navigation.get('terminal_state')
    if terminal is not None:
        observations.append({'index': len(observations), 'monotonic_s': terminal['monotonic_s'], 'sample_passed': True,
                             'carla_xyz_m': to_carla(terminal['actual_ned_m'], offset, origin)})
    stages = None
    if observations and track:
        scored_track = [r for r in track if r['monotonic_s'] >= observations[0]['monotonic_s']]
        stages = route_score(task, scored_track)
    final = track[-1]['carla_xyz_m'] if track else None
    length = path_length([r['carla_xyz_m'] for r in track])
    reference = float(task['reference_path']['length_m'])
    teacher_stop = (summary.get('decision_source') == 'offline_route_teacher'
                    and navigation.get('stop_reason') == 'scripted_sequence_completed')
    # An episode ends with the model's STOP (or an output matching no action, which eval.py reads as STOP)
    # or with its last action; a flight a program error cut short did not end it and fails.
    ended = (navigation.get('stop_reason') in ('model_explicit_stop', 'decoder_fallback_stop')
             or sum(bool(d.get('executed')) for d in navigation.get('decisions', [])) >= task['budget']['max_actions'])
    stopped = metrics['model_explicit_stop'] or teacher_stop or ended
    success = bool(stopped and stages is not None and stages['passed'] and not metrics['collision'])
    reason = None if success else failure_reason(summary, navigation, stages)
    if not success and not ended and not teacher_stop and not metrics['collision']:
        detail = navigation.get('error') or next(iter(summary.get('errors') or []), None) or navigation.get('stop_reason')
        reason = f'program error before the episode ended: {detail}'
    landing = summary.get('landing') or {}
    touchdown = landing.get('ground_position_ned_m')
    touchdown = to_carla(touchdown, offset, origin) if touchdown else None
    end = track[-1]['monotonic_s'] if track else None
    metrics.update(
        success=success, failure_reason=reason,
        stages=None if stages is None else {'passed': stages['passed'], 'checks': stages['checks']},
        landing={'performed': landing.get('landing_performed', False), 'passed': landing.get('passed', False),
                 'touchdown_carla_m': touchdown,
                 'reason': landing.get('reason') or ('; '.join(landing.get('errors', [])) or None)},
        final_carla_m=final,
        navigation_error_m=None if final is None else goal_error_m(task, final),
        path_length_m=length, reference_length_m=reference,
        path_efficiency=reference/length if length > 1e-6 else None,
        spl=float(success)*reference/max(length, reference),
        navigation_time_s=None if started is None or end is None else end-started,
        actions_executed=sum(bool(d.get('executed')) for d in navigation.get('decisions', [])),
        actions_completed=len(navigation.get('actions', [])),
        decisions=len(decisions),
        continuity=continuity(navigation.get('actions', [])),
        action_ids=[d['action_id'] for d in decisions],
        model_inference_s=spread(d['inference_s'] for d in decisions),
        capture_to_ready_s=spread(d['result_ready_monotonic_s']-d['request_began_monotonic_s'] for d in decisions),
        per_decision=[{'index': d['index'], 'action_id': d['action_id'], 'inference_s': d['inference_s'],
                       'capture_to_ready_s': d['result_ready_monotonic_s']-d['request_began_monotonic_s']}
                      for d in decisions])
    if stages is not None and 'route' in stages:
        metrics['route'] = stages['route']
    return metrics


def continuity(actions):
    """Boundaries between two consecutive forward actions or two same-direction turns, and how many were
    crossed in motion (handed over) rather than at rest, with the speed measured there."""
    same = [a for a, b in zip(actions, actions[1:])
            if a['action_id'] in (1, 8, 9) and b['action_id'] in (1, 8, 9)
            or a['action_id'] == b['action_id'] and a['action_id'] in (2, 3)]
    forward = [a for a in same if a['action_id'] in (1, 8, 9)]
    return {'same_direction_boundaries': len(same),
            'handed_over_in_motion': sum(a['completion'] == 'handoff' for a in same),
            'forward_boundaries': len(forward),
            'forward_handed_over_in_motion': sum(a['completion'] == 'handoff' for a in forward),
            'forward_boundary_speed_m_s': [a.get('boundary_speed_m_s') for a in forward]}


def batch_summary(flights):
    """Batch figures over per-flight metrics; inference times pooled over every decision."""
    count = len(flights)
    rate = lambda key: sum(bool(f.get(key)) for f in flights)
    errors = [f['navigation_error_m'] for f in flights if f.get('navigation_error_m') is not None]
    efficiencies = [f['path_efficiency'] for f in flights if f.get('path_efficiency') is not None]
    routes = [f['route'] for f in flights if f.get('route')]
    extra = {} if not routes else {'route_followed': sum(bool(r['route_followed']) for r in routes),
                                   'oracle_success': sum(bool(r['oracle_success']) for r in routes)}
    return {**extra, 'flights': count, 'success': rate('success'), 'success_rate': rate('success')/count if count else None,
            'model_explicit_stop': rate('model_explicit_stop'),
            'landing_passed': sum(bool((f.get('landing') or {}).get('passed')) for f in flights),
            'collision_flights': rate('collision'), 'collision_rate': rate('collision')/count if count else None,
            'navigation_error_m': {'per_flight': [f.get('navigation_error_m') for f in flights],
                                   'mean': float(np.mean(errors)) if errors else None,
                                   'median': float(np.median(errors)) if errors else None},
            'path_efficiency': {'per_flight': [f.get('path_efficiency') for f in flights],
                                'mean': float(np.mean(efficiencies)) if efficiencies else None},
            'spl': {'per_flight': [f.get('spl') for f in flights],
                    'mean': float(np.mean([f.get('spl', 0.) for f in flights])) if count else None},
            'model_inference_s': spread(row['inference_s'] for f in flights for row in f.get('per_decision', [])),
            'capture_to_ready_s': spread(row['capture_to_ready_s'] for f in flights for row in f.get('per_decision', [])),
            'navigation_time_s': [f.get('navigation_time_s') for f in flights],
            'continuity': [f.get('continuity') for f in flights],
            'actions_executed': [f.get('actions_executed') for f in flights],
            'process_wall_time_s': [f.get('process_wall_time_s', f.get('wall_time_s')) for f in flights],
            'failure_reasons': [f.get('failure_reason') for f in flights]}


def _yaw_ned_deg(pose):
    q = pose['orientation']
    w, x, y, z = (float(q[k]) for k in ('w_val', 'x_val', 'y_val', 'z_val'))
    return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def action_report(flight_dir):
    """How each completed action flew, from telemetry: what a qualification flight is judged on.

    A line's overshoot is how far the body went past its endpoint along the line, a turn's how
    far its heading went past the target; duration runs from commit to the settled endpoint.
    """
    flight_dir = Path(flight_dir)
    navigation = json.loads((flight_dir/'summary.json').read_text()).get('navigation') or {}
    rows = [r for r in _jsonl(flight_dir/'telemetry.jsonl') if r.get('phase') == NAVIGATION_PHASE]
    rates = navigation.get('turn_rates_deg_s', {})
    report = []
    for action in navigation.get('actions', []):
        window = [r for r in rows if action['started_monotonic_s'] <= r['monotonic_s'] <= action['ended_monotonic_s']]
        kinematics = [r['state']['kinematics_estimated'] for r in window]
        speed = [math.hypot(*(k['linear_velocity'][a] for a in ('x_val', 'y_val', 'z_val'))) for k in kinematics]
        entry = {'index': action['index'], 'action_id': action['action_id'],
                 'duration_s': action['ended_monotonic_s']-action['started_monotonic_s'],
                 'completion': action['completion'], 'target_error_m': action['target_error_m'],
                 'yaw_error_deg': action['yaw_error_deg'], 'peak_speed_m_s': max(speed, default=None)}
        if action['action_id'] in (2, 3):
            sign = 1. if action['action_id'] == 3 else -1.   # NED yaw grows clockwise: right turns.
            progress = [sign*((_yaw_ned_deg(r['vehicle_pose'])-action['target_yaw_deg']+180) % 360-180) for r in window]
            entry.update(kind='turn', turn_rate_deg_s=rates.get(str(action['index'])),
                         overshoot_deg=max(0., max(progress, default=0.)),
                         peak_yaw_rate_deg_s=max((abs(math.degrees(k['angular_velocity']['z_val'])) for k in kinematics),
                                                 default=None))
        else:
            origin, target = np.asarray(action['origin_ned_m']), np.asarray(action['target_ned_m'])
            length = float(np.linalg.norm(target-origin)); direction = (target-origin)/length
            points = np.asarray([[r['vehicle_pose']['position'][a] for a in ('x_val', 'y_val', 'z_val')] for r in window])
            along = (points-origin)@direction if len(points) else np.zeros(0)
            lateral = np.linalg.norm((points-origin)-np.outer(along, direction), axis=1) if len(points) else np.zeros(0)
            entry.update(kind='vertical' if action['action_id'] in (4, 5) else 'forward', length_m=length,
                         overshoot_m=max(0., float(along.max())-length) if len(along) else None,
                         max_lateral_deviation_m=float(lateral.max()) if len(lateral) else None)
        report.append(entry)
    return {'actions': report, 'initial_hover': navigation.get('initial_hover'),
            'stop_reason': navigation.get('stop_reason'), 'terminal_state': navigation.get('terminal_state'),
            'native_control_handoff': navigation.get('native_control_handoff'),
            'errors': navigation.get('errors', [])}

"""One Exp04 flight on the direct execution layer: take off, climb, navigate by camera, score.

The scenario is configs/scenarios/<name>/task.json: instruction, spawn, height, altitude band,
budgets and the geometry that scores the flight afterwards. Nothing of that geometry reaches
the model or triggers an action.

Each official action (3/6/9 m forward, 30 deg turn, 3 m climb or descent) is flown by the
execution bridge as a straight line or a bounded rotation. Frames come under one of three
observation policies: stop_then_infer_v1 (at rest after every action, the official use),
forward_lead_preview_v1 (forward frames early enough to chain, the instruction verbatim) and
action_start_v1 (as each action starts, with the action in flight named after the
instruction). An explicit model STOP is followed by an in-place landing unless the task
finishes in hover; any other ending hovers and the simulator closes. A new collision ends
the flight.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .action_protocol import OFFICIAL, execution_spec
from .bridge import PROTOCOL
from .camera import _json_value, _vector, collect_samples, validated_camera_extrinsics
from .navigation import Navigation, inference_lead_seconds
from .scenario_metrics import NAVIGATION_PHASE
from .sim import PROJECT_ROOT as ROOT, append_json, dump_json
from .takeoff import LongActionClient, capture_handoff_frame, check_envelope, check_position_agreement, climb_to_height, nearby_surface_contact_result, terminal_hover
from .velocity_control import DIRECT_SPEED_CEILING_M_S, execution_speed_limits


# The direct execution profile: each forward action a straight line (accelerate, hold cruise across
# boundaries of actions in one direction, brake for the last endpoint), each turn a bounded rotation.
# The two lead times make up for the vehicle's velocity lag (measured .8 s + .28 s for speed, .35 s +
# .08 s for yaw rate). execution_profile sets the turn rate and the capture limits of each flight.
SPEED_PROFILES = {
    'direct': {'forward_reference': 'line', 'cruise_speed_m_s': 1., 'max_speed_m_s': 1.3,
               'yaw_rate_deg_s': 4.5, 'velocity_gain': .5,
               'line_acceleration_m_s2': .8, 'max_acceleration_m_s2': 3., 'acceleration_lead_s': .9,
               'yaw_reference_acceleration_rad_s2': math.radians(10.),
               'max_yaw_rate_rad_s': math.radians(6.5), 'max_yaw_acceleration_rad_s2': math.radians(20.),
               'yaw_acceleration_lead_s': .3, 'max_image_age_s': 12., 'max_capture_displacement_m': 3.6,
               'max_capture_yaw_displacement_deg': 12.},
}
CAPTURE_LIMITS = ('max_image_age_s', 'max_capture_displacement_m', 'max_capture_yaw_displacement_deg')
BRIDGE_SETTINGS = ('velocity_gain', 'max_yaw_rate_rad_s', 'max_acceleration_m_s2',
                   'max_yaw_acceleration_rad_s2', 'acceleration_lead_s', 'yaw_acceleration_lead_s',
                   'line_acceleration_m_s2', 'yaw_reference_acceleration_rad_s2', *CAPTURE_LIMITS)
DIRECT_BRIDGE = (ROOT / '.venv-execution/bin/python', '-B', '-m', 'uav_nav.bridge')


def flies_by_sight(profile):
    """Whether the profile flies the bridge's line and turn references."""
    return profile.get('forward_reference') == 'line'


def resolve_speed_profile(spec):
    """Settings of profile 'direct', or of 'direct:key=value,...' with some of its numbers replaced."""
    name, _, overrides = str(spec).partition(':')
    if name not in SPEED_PROFILES:
        raise ValueError('Unknown speed profile')
    profile = dict(SPEED_PROFILES[name])
    if not overrides:
        return profile
    for item in filter(None, overrides.split(',')):
        key, _, value = item.partition('=')
        if type(profile.get(key)) not in (int, float):
            raise ValueError(f'Speed profile {name} has no number {key!r} to override')
        profile[key] = float(value)
    # Refuse here what the bridge or the coordinator would refuse after takeoff.
    may_be_zero = {'velocity_gain': 1., 'acceleration_lead_s': 2., 'yaw_acceleration_lead_s': 2.}
    for key, value in profile.items():
        if type(value) is float and (not math.isfinite(value) or value < 0
                                     or value > may_be_zero.get(key, math.inf)
                                     or value == 0 and key not in may_be_zero):
            raise ValueError(f'Speed profile value {key}={value:g} is out of range')
    execution_speed_limits(profile['cruise_speed_m_s'], profile['max_speed_m_s'], DIRECT_SPEED_CEILING_M_S)
    if profile['yaw_rate_deg_s'] > min(10., math.degrees(profile['max_yaw_rate_rad_s'])):
        raise ValueError('Speed profile yaw rate exceeds 10 deg/s or the tracker cap max_yaw_rate_rad_s')
    return profile


SCENARIOS = ROOT/'configs/scenarios'
TASK_SCHEMA = 'scenario_task_v1'
OBSERVATION_POLICY = 'stop_then_infer_v1'
# Frames in motion with the instruction verbatim: a forward action's frame as early as the measured decision
# latency needs for the next forward action to be authorised before the line starts braking, so forward
# actions chain without slowing (about 2.8 m before the endpoint at 1 m/s); a turn's frame 3 deg before its
# endpoint; a climb's or descent's at rest.
FORWARD_LEAD_POLICY = 'forward_lead_preview_v1'
# Each frame taken as an action starts, with that action named after the instruction; the decision is
# what to do once it ends. Forward actions and turns of one direction then chain in motion at any speed.
# Only an adapter trained this way flies it.
ACTION_START_POLICY = 'action_start_v1'
OBSERVATION_POLICIES = (OBSERVATION_POLICY, FORWARD_LEAD_POLICY, ACTION_START_POLICY)
# One frame at rest checks the onboard camera's binding: 1280x960, 0.5 m ahead and 0.1 m below the body
# origin, level, within 5 cm and 2 deg.
CAMERA_BINDING = {'vehicle_name': 'SimpleFlight', 'camera_name': '0', 'sample_count': 1, 'sample_interval_s': .5,
                  'image_width': 1280, 'image_height': 960, 'expected_camera_offset_m': [.5, 0., .1],
                  'expected_camera_rotation_deg': [0., 0., 0.], 'translation_tolerance_m': .05,
                  'rotation_tolerance_deg': 2., 'stationary_translation_m': .02, 'stationary_rotation_deg': 1.}
IN_FLIGHT = {None: 'none', 1: 'forward 3 m', 8: 'forward 6 m', 9: 'forward 9 m', 2: 'turn left 30 degrees',
             3: 'turn right 30 degrees', 4: 'ascend 3 m', 5: 'descend 3 m'}


def decision_instruction(instruction, in_flight_action_id):
    """What a model deciding under action_start_v1 reads: the task, then the action in flight."""
    return f'{instruction} Current action: {IN_FLIGHT[in_flight_action_id]}.'
# The public checkpoint's published Hugging Face path: upstream's OpenCV BGR frame
# handed to PIL as RGB, the raw evaluation prompt, the vlnv11 statistics (which give the vertical
# actions their range) and the official decoder.
MODEL_INPUT = {'input_protocol': 'published_hf', 'image_channel_order': 'bgr_as_rgb',
               'prompt_protocol': 'eval_raw', 'decoding_protocol': 'official_eval_v1', 'unnorm_key': 'vlnv11'}
# OpenFly's train/eval.py unnormalises the public weights' actions with the vlnv1 statistics, whose up and down
# span nothing, so a mid-range up/down output reads 0; under vlnv11 it reads 1, matches no action and decodes to
# STOP. An adapter is unnormalised with the statistics it was trained under (MODEL_INPUT, see adapter_metadata).
PUBLIC_UNNORM_KEY = 'vlnv1'
# Turns fly at 7 deg/s. In a scripted sweep a 30 deg turn took 7.7-7.9 s at 4.5 deg/s, 5.1-5.6 s at 7 and
# 4.6-4.9 s at 10, every rate settling with 0.2-0.46 deg of overshoot; 7 deg/s keeps most of the gain and
# stays clear of the loop's 10 deg/s ceiling. The tracker may command 2 deg/s above the rate for feedback.
# A frame taken at rest is used where it was taken: at most 8 s old, 2.5 m and 8 deg away.
TURN_RATE_DEG_S = 7.
STOP_THEN_INFER_LIMITS = {'max_image_age_s': 8., 'max_capture_displacement_m': 2.5,
                          'max_capture_yaw_displacement_deg': 8.}
# A forward-lead frame is used up to about 3 m from where it was taken.
CAPTURE_LIMITS_BY_POLICY = {OBSERVATION_POLICY: STOP_THEN_INFER_LIMITS,
                            FORWARD_LEAD_POLICY: {**STOP_THEN_INFER_LIMITS, 'max_capture_displacement_m': 3.6},
                            # A frame is used up to a whole action later: 9 m (about 11 s) or 30 deg away.
                            ACTION_START_POLICY: {'max_image_age_s': 16., 'max_capture_displacement_m': 10.,
                                                  'max_capture_yaw_displacement_deg': 33.}}


def execution_profile(turn_rate_deg_s=TURN_RATE_DEG_S, *, tracker_turn_rate_deg_s=None, policy=OBSERVATION_POLICY):
    """The direct profile spec and its resolved numbers for one turn rate."""
    cap = (tracker_turn_rate_deg_s or turn_rate_deg_s)+2.
    overrides = {'yaw_rate_deg_s': turn_rate_deg_s, 'max_yaw_rate_rad_s': math.radians(cap),
                 **CAPTURE_LIMITS_BY_POLICY[policy]}
    spec = 'direct:' + ','.join(f'{key}={value:.9g}' for key, value in overrides.items())
    return spec, resolve_speed_profile(spec)


def load_task(name):
    """A scenario's task.json, checked for what the flight and its scoring read."""
    path = SCENARIOS/name/'task.json'
    content = path.read_bytes()
    task = json.loads(content)
    if task.get('schema') != TASK_SCHEMA or task.get('scenario_id') != name:
        raise ValueError(f'{path} is not a {TASK_SCHEMA} task for scenario {name}')
    budget = task['budget']
    if set(budget) != {'max_actions', 'max_decisions', 'max_commanded_distance_m', 'navigation_timeout_s'}:
        raise ValueError('A task budget names max_actions, max_decisions, max_commanded_distance_m, navigation_timeout_s')
    if (type(budget['max_actions']) is not int or type(budget['max_decisions']) is not int
            or not 0 < budget['max_actions'] < budget['max_decisions']
            or not 0 < budget['max_commanded_distance_m'] or not 0 < budget['navigation_timeout_s'] <= 3600):
        raise ValueError('Invalid task budget')
    # The executor flies the task's band, at most 62 m above the landed start.
    if not .8 <= task['altitude_floor_m'] < task['setup_height_m'] < task['altitude_ceiling_m'] <= 62.:
        raise ValueError('The altitude band must hold the setup height within 0.8-62 m')
    if not isinstance(task.get('instruction'), str) or not task['instruction'].strip():
        raise ValueError('A task needs its instruction')
    if task.get('finish', 'land') not in ('land', 'hover'):
        raise ValueError('A task finishes by landing or in hover')
    if not .1 <= task.get('setup_climb_speed_m_s', .3) <= 1.:
        raise ValueError('The setup climb speed is 0.1-1.0 m/s')
    limits = task.get('start_jitter_range')
    if limits is not None and (not isinstance(limits, dict) or set(limits) != {'along_m', 'across_m', 'yaw_deg'}
                               or any(type(v) not in (int, float) or v < 0 for v in limits.values())):
        raise ValueError('A start jitter range names along_m, across_m and yaw_deg, each a number >= 0')
    if task.get('evaluation_protocol') != 'official_episode_v1':
        raise ValueError('An episode is scored as an official episode (official_episode_v1)')
    route = task.get('route') or {}
    if not route.get('waypoints_carla_xy_m') or not route.get('goal_radius_m', 0) > 0 \
            or not route.get('waypoint_radius_m', 0) > 0:
        raise ValueError('An episode needs its waypoints and positive radii')
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    task['task_file'] = {'path': str(shown), 'sha256': hashlib.sha256(content).hexdigest()}
    return task


def model_unnorm_key(metadata):
    """The statistics a model's actions are unnormalised with: the official eval's for the public weights
    (metadata None), an adapter's own otherwise."""
    return PUBLIC_UNNORM_KEY if metadata is None else metadata['unnorm_key']


def adapter_metadata(adapter):
    """An adapter must have been trained on the model input this flight sends."""
    metadata = json.loads((Path(adapter)/'adapter.json').read_text())
    mismatched = {key: metadata.get(key) for key, value in MODEL_INPUT.items() if metadata.get(key) != value}
    if mismatched or metadata.get('execution_protocol', OFFICIAL) != OFFICIAL:
        raise ValueError(f'Adapter {adapter} differs from the flight input {MODEL_INPUT}: {mismatched}')
    return metadata


def check_observation_policy(policy, metadata):
    """An adapter trained to be told the action in flight flies only that way, and any other adapter never
    does. The public weights (metadata None) fly either way, so a test set can compare the two on them."""
    if metadata is None:
        return
    trained = metadata.get('task_observation_policy')
    if (policy == ACTION_START_POLICY) != (trained == ACTION_START_POLICY):
        raise ValueError(f'Observation policy {policy} and the adapter (trained for {trained}) do not go together')


def spawn_settings(settings, task):
    """The simulator's camera settings with the task's spawn."""
    settings['Vehicles']['SimpleFlight'].update(task['airsim_vehicle_spawn'])
    return settings


def check_start(client, task, out):
    """Read-only: the CARLA frame and the landed spawn are those the task's geometry assumes."""
    import carla
    from .geometry import origin_from_pair, yaw_deg
    from .geometry import angle_difference
    result = {'passed': False, 'errors': []}
    try:
        carla_client = carla.Client('127.0.0.1', 2000)
        carla_client.set_timeout(30.)
        world = carla_client.get_world()
        result['map'] = world.get_map().name
        names = client.simListSceneObjects('.*Spectator.*')
        if result['map'].split('/')[-1] != task['map'] or len(names) != 1:
            raise RuntimeError('Unexpected map, or no unique spectator to pair the frames')
        before = world.get_spectator().get_transform().location
        ned = client.simGetObjectPose(names[0])
        after = world.get_spectator().get_transform().location
        pair = [np.array([p.x, p.y, p.z]) for p in (before, after)]
        if np.linalg.norm(pair[0]-pair[1]) > .02:
            raise RuntimeError('Spectator moved during frame pairing')
        origin = origin_from_pair(pair[0], _vector(ned.position))
        pose = client.simGetObjectPose('SimpleFlight')
        actual = origin+_vector(pose.position)*[1., 1., -1.]
        result.update(runtime_origin_carla_m=origin.tolist(), actual_drone_carla_m=actual.tolist(),
                      actual_yaw_deg=yaw_deg(pose.orientation),
                      origin_error_m=float(np.linalg.norm(origin-task['origin_carla_m'])),
                      horizontal_error_m=float(np.linalg.norm(actual[:2]-task['start_carla_m'][:2])),
                      yaw_error_deg=angle_difference(yaw_deg(pose.orientation), task['initial_yaw_deg']))
        if result['origin_error_m'] > .05 or result['horizontal_error_m'] > .1 or result['yaw_error_deg'] > 1.:
            raise RuntimeError('Landed spawn or CARLA frame differs from the task')
        result['passed'] = True
    except Exception as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    dump_json(Path(out)/'start_check.json', result)
    if not result['passed']:
        raise RuntimeError('Start check failed: ' + '; '.join(result['errors']))
    return result


class ScenarioNavigation(Navigation):
    """Every action ends at rest before the next frame is taken; the task sets budgets and altitude band.

    With a script, the scripted action IDs fly instead of the model (qualification), and
    turn_rates may give single turns their own rate.
    """

    def __init__(self, worker, config, execution, run_dir, *, task, script=None, turn_rates=None):
        super().__init__(worker, config, execution, run_dir)
        self.policy = config.get('task_observation_policy', OBSERVATION_POLICY)
        if self.policy not in OBSERVATION_POLICIES:
            raise ValueError('Unknown scenario observation policy')
        self.line_acceleration_m_s2 = execution['bridge_config']['line_acceleration_m_s2']
        budget = task['budget']
        self.config.update(navigation_timeout_s=float(budget['navigation_timeout_s']),
                           max_executed_actions=budget['max_actions'], max_decisions=budget['max_decisions'],
                           max_commanded_distance_m=float(budget['max_commanded_distance_m']))
        self.altitude_band_m = (task['altitude_floor_m'], task['altitude_ceiling_m'])
        self.script, self.turn_rates = script, dict(turn_rates or {})
        self.base_yaw_rate_deg_s = self.yaw_rate_deg_s
        self.model_used = script is None and getattr(worker, 'model_used', True)
        self.result.update(task_observation_policy=self.policy, model_used=self.model_used,
                           altitude_band_m=list(self.altitude_band_m), turn_rates_deg_s={})

    def _capture_due(self, current, state, remaining, remaining_s, *, snapshot=None):
        if self.policy == OBSERVATION_POLICY:
            return False   # The next frame waits until this action has ended at rest.
        if self.policy == ACTION_START_POLICY:
            first = not current.get('frame_requested')
            current['frame_requested'] = True
            return first
        action = current['decision']['action_id']
        if action in (1, 8, 9):   # Ask early enough to extend the line before it brakes.
            brake_m = self.cruise_speed_m_s**2/(2*self.line_acceleration_m_s2)
            return (remaining-brake_m)/self.cruise_speed_m_s <= inference_lead_seconds(self.latencies)
        if action in (2, 3):
            return remaining <= math.radians(3.)
        return False   # A climb or descent is observed at rest, as trained.

    def _instruction(self, context):
        if self.policy != ACTION_START_POLICY:
            return None
        in_flight = None if context is None or context.get('stationary') else context['current_action']['action_id']
        return decision_instruction(self.config['instruction'], in_flight)

    def _begin(self, decision, state, previous=None):
        action = decision['action_id']
        start = previous['target']['position_m'] if previous is not None else state['position_m']
        height = float(start[2])+{4: 3., 5: -3.}.get(action, 0.)
        floor, ceiling = self.altitude_band_m
        if not floor <= height <= ceiling:
            raise RuntimeError(f'Action {action} would leave the task altitude band: '
                               f'{height:.2f} m, allowed {floor:g}-{ceiling:g} m')
        return super()._begin(decision, state, previous)

    def _goal(self, target, index):
        self.yaw_rate_deg_s = self.turn_rates.get(index, self.base_yaw_rate_deg_s)
        if target['kind'] == 'yaw':
            self.result['turn_rates_deg_s'][str(index)] = self.yaw_rate_deg_s
        return super()._goal(target, index)

    def _sequence(self, first_sample, ids=None):
        return super()._sequence(first_sample, self.script if ids is None else ids)


def land_in_place(*, call, observe, origin, out, horizontal_limit):
    """Native landing straight down from a verified hover; contact is measured, not taken from the RPC."""
    result = {'protocol': 'land_in_place_after_stop_v1', 'passed': False, 'landing_performed': False,
              'ground_contact_verified': False, 'disarmed': False, 'api_control_released': False, 'errors': []}
    try:
        state, anchor, _ = observe()
        before, previous = call('simGetCollisionInfo').time_stamp, state.timestamp
        result['start_position_ned_m'] = anchor.tolist()
        call('cancelLastTask')
        future = call('landAsync', timeout_sec=60.)
        result['landing_performed'] = True
        deadline, stable = time.monotonic()+63., 0
        while time.monotonic() < deadline:
            state, position, velocity = observe()
            angular = _vector(state.kinematics_estimated.angular_velocity)
            if type(state.timestamp) is not int or state.timestamp < previous:
                raise RuntimeError('Stale telemetry during landing')
            if (not np.isfinite(np.r_[position, velocity, angular]).all()
                    or np.linalg.norm(position[:2]-anchor[:2]) > .5 or position[2] < anchor[2]-.15):
                raise RuntimeError('In-place landing left its vertical descent envelope')
            if state.timestamp == previous:
                time.sleep(.1)
                continue
            previous = state.timestamp
            contact = call('simGetCollisionInfo')
            validation = nearby_surface_contact_result(position, velocity, angular, origin, contact, before,
                                                       horizontal_limit=horizontal_limit)
            result['ground_contact_validation'] = validation
            stable = stable+1 if validation['passed'] else 0
            if stable >= 10:
                result.update(ground_contact_verified=True, ground_position_ned_m=position.tolist(),
                              ground_contact=_json_value(contact))
                break
            time.sleep(.1)
        else:
            raise TimeoutError('Fresh stationary ground contact was not confirmed within 63 s')
        result['rpc_return'] = future.get()
        if call('armDisarm', arm=False) is not True:
            raise RuntimeError('Disarm rejected after verified ground contact')
        result['disarmed'] = True
        call('enableApiControl', is_enabled=False)
        result['api_control_released'] = True
        result['passed'] = result['rpc_return'] is True
    except (Exception, KeyboardInterrupt) as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    dump_json(Path(out)/'landing.json', result)
    return result


HOVER_FINISH = 'Task finishes in hover'
NO_STOP = 'No STOP ended the navigation: hover, then the simulator closes'


def after_cleanup_hover(task, *, stopped, collided):
    """'land' after a STOP when the task ends on the ground; otherwise why the flight stays in hover."""
    if not stopped or collided:
        return NO_STOP
    return HOVER_FINISH if task.get('finish', 'land') == 'hover' else 'land'


def flight_passed(result):
    landing = result['landing']
    return bool(result['navigation_passed'] and result['lifecycle_passed']
                and (landing.get('passed') or landing.get('reason') == HOVER_FINISH))


def flight_settings(task, profile, policy=OBSERVATION_POLICY):
    """The coordinator configuration and the direct execution settings of one flight."""
    if not flies_by_sight(profile):
        raise ValueError('Scenario flights fly the direct profile')
    execution = {'cruise_speed_m_s': profile['cruise_speed_m_s'], 'yaw_rate_deg_s': profile['yaw_rate_deg_s'],
                 'forward_reference': 'line', 'bridge_command': [str(part) for part in DIRECT_BRIDGE],
                 'bridge_config': {key: profile[key] for key in ('max_speed_m_s', *BRIDGE_SETTINGS) if key in profile}}
    config = {'experiment': task['scenario_id'], 'protocol': 'model_physical_navigation_v4',
              'controller_backend': PROTOCOL, 'execution_protocol': OFFICIAL, 'execution_spec': execution_spec(OFFICIAL),
              'turn_step_deg': 30., 'instruction': task['instruction'],
              **{key: MODEL_INPUT[key] for key in ('image_channel_order', 'prompt_protocol', 'decoding_protocol')},
              'supported_action_ids': [0, 1, 2, 3, 4, 5, 8, 9], 'inference_timeout_s': 60.,
              'task_observation_policy': policy, 'observation_policy': 'action_endpoints_v1',
              **{key: profile[key] for key in CAPTURE_LIMITS},
              'moving_capture_endpoint': {'host': '127.0.0.1', 'port': 41451, 'timeout_s': 2.}}
    return config, execution


def run_task(client, airsim, output, worker, task, *, profile_spec, script=None, turn_rates=None,
             policy=OBSERVATION_POLICY):
    """Fly the task once; flight/summary.json holds the outcome, scored by scenario_metrics."""
    out = Path(output)/'flight'
    out.mkdir()
    profile = resolve_speed_profile(profile_spec)
    config, execution = flight_settings(task, profile, policy)
    budget = task['budget']
    horizontal_limit = float(budget['max_commanded_distance_m'])+5.
    result = {'passed': False, 'errors': [], 'scenario_id': task['scenario_id'], 'task_file': task['task_file'],
              'model_used': script is None, 'model_adapter': getattr(worker, 'adapter_directory', None),
              'decision_source': ('scripted_qualification' if script is not None
                                  else getattr(worker, 'decision_source', 'openfly_model')),
              'script': script, 'observation_policy': policy, 'profile_spec': profile_spec,
              'speed_profile_settings': profile, 'collision': None,
              'model_input': {**MODEL_INPUT, 'unnorm_key': getattr(worker, 'unnorm_key', None)},
              'landing': {'performed': False, 'landing_performed': False, 'passed': False},
              'pipeline': 'onboard RGB + instruction -> OpenFly -> official action IDs -> direct line/turn '
                          'references -> velocity tracker -> SimpleFlight'}
    phase, origin, offset, baseline, navigation_baseline = 'initialization', None, None, 0, None
    navigation = None
    long_client = LongActionClient(client, airsim)

    def call(method, **kwargs):
        kwargs['vehicle_name'] = 'SimpleFlight'
        append_json(out/'rpc.jsonl', {'event': 'attempt', 'method': method, 'kwargs': _json_value(kwargs),
                                      'phase': phase, 'monotonic_s': time.monotonic()})
        return getattr(long_client if method in ('takeoffAsync', 'landAsync') else client, method)(**kwargs)

    def observe():
        nonlocal navigation_baseline
        state, pose, collision = call('getMultirotorState'), call('simGetVehiclePose'), call('simGetCollisionInfo')
        position = _vector(state.kinematics_estimated.position)
        velocity = _vector(state.kinematics_estimated.linear_velocity)
        check_position_agreement(position, _vector(pose.position))
        row = {'monotonic_s': time.monotonic(), 'phase': phase, 'state': _json_value(state),
               'vehicle_pose': _json_value(pose), 'collision': _json_value(collision)}
        append_json(out/'telemetry.jsonl', row)
        if phase == NAVIGATION_PHASE:
            # AirSim's contact flag is transient; its retained timestamp still reports a contact
            # that happened between samples.
            if navigation_baseline is None:
                navigation_baseline = collision.time_stamp
            elif collision.time_stamp > navigation_baseline and result['collision'] is None:
                result['collision'] = {'object_name': collision.object_name, 'time_stamp': collision.time_stamp,
                                       'monotonic_s': row['monotonic_s'], 'position_ned_m': position.tolist()}
                raise RuntimeError('New collision during navigation: ' + collision.object_name)
            if origin[2]-position[2] < task['altitude_floor_m']:
                raise RuntimeError('Navigation body height below the task floor')
        if origin is not None and phase != 'cleanup_landing':
            check_envelope(position, velocity, origin, collision, baseline, phase, horizontal_limit=horizontal_limit,
                           upward_limit=task['altitude_ceiling_m']+.5, speed_limit=profile['max_speed_m_s']+.3)
        return state, position, velocity

    def set_phase(value):
        nonlocal phase
        phase = value

    try:
        result['start_check'] = check_start(client, task, out)
        _, origin, _ = observe()
        baseline = call('simGetCollisionInfo').time_stamp
        call('enableApiControl', is_enabled=True)
        if call('armDisarm', arm=True) is not True:
            raise RuntimeError('Arm rejected')
        phase = 'takeoff'
        takeoff = call('takeoffAsync', timeout_sec=15.)
        deadline = time.monotonic()+18.
        while time.monotonic() < deadline:
            _, position, velocity = observe()
            if .6 <= origin[2]-position[2] <= 3.5 and np.linalg.norm(velocity) < .15:
                result['physical_takeoff_observed'] = True
                break
            time.sleep(.1)
        result['takeoff_api_return'] = takeoff.get()
        if not result.get('physical_takeoff_observed'):
            raise RuntimeError('Measured takeoff target not reached')
        phase = 'setup_climb'
        result['initial_climb'] = climb_to_height(call, observe, airsim, out, origin, task['setup_height_m'],
            max_height_m=next(limit for limit in (6., 10., 42., 62.) if task['setup_height_m'] <= limit),
            speed_m_s=task.get('setup_climb_speed_m_s', .3))
        # A paired stationary global/local pose converts the records into the task's frame.
        local, world = call('simGetVehiclePose'), client.simGetObjectPose('SimpleFlight')
        offset = _vector(world.position)-_vector(local.position)
        result.update(global_minus_local_ned_m=offset.tolist(), ground_origin_local_ned_m=origin.tolist(),
                      scoring_coordinate_pair={'global_actor_pose': _json_value(world),
                                               'local_vehicle_pose': _json_value(local)})
        if hasattr(worker, 'bind_frame'):   # An offline teacher labels in the task's frame.
            worker.bind_frame(offset=offset, origin_carla=task['origin_carla_m'],
                              ground_local_ned=origin.tolist())
        call('moveByVelocityAsync', vx=0., vy=0., vz=0., duration=20., yaw_mode=airsim.YawMode(True, 0.))
        (out/'camera_binding').mkdir()
        if not collect_samples(client, airsim, out/'camera_binding', CAMERA_BINDING)['passed']:
            raise RuntimeError('Static onboard camera binding failed')
        first_sample = json.loads((out/'camera_binding/samples.jsonl').read_text().splitlines()[0])
        extrinsics = validated_camera_extrinsics(first_sample)
        navigation = ScenarioNavigation(worker, config, execution, output, task=task, script=script,
                                        turn_rates=turn_rates)
        navigation.run(call=call, observe=observe, wait_for=None, capture=None, set_phase=set_phase, airsim=airsim,
                       out=out, first_sample=first_sample, ground_origin_ned_m=origin,
                       capture_moving=lambda folder: capture_handoff_frame(
                           airsim, out/folder, CAMERA_BINDING, config['moving_capture_endpoint'], camera_extrinsics=extrinsics))
    except (Exception, KeyboardInterrupt) as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:
        if navigation is not None:
            result['navigation'] = navigation.result
        stopped = bool(navigation is not None and navigation.result.get('stop_reason')
                       in ('model_explicit_stop', 'scripted_sequence_completed'))   # Scripted: also a teacher's STOP.
        try:
            if navigation is not None and navigation.bridge is not None and navigation.bridge.process.poll() is None:
                raise RuntimeError('Native control takeover requires the previous bridge to exit')
            if origin is not None and phase != 'initialization':
                phase = 'cleanup_hover'
                # After a collision the hover only has to settle; any other new contact is an error.
                contact_epoch = (result['collision'] or {}).get('time_stamp') or navigation_baseline or baseline
                anchor, drift = None, 0.

                def cleanup_observe(**_):
                    nonlocal anchor, drift
                    state, position, velocity = observe()
                    anchor = position.copy() if anchor is None else anchor
                    drift = max(drift, float(np.linalg.norm(position-anchor)))
                    if drift > .20:
                        raise RuntimeError('Cleanup hover drift exceeded 0.20m')
                    if call('simGetCollisionInfo').time_stamp > contact_epoch:
                        raise RuntimeError('New collision during cleanup hover')
                    return state, position, velocity

                result['cleanup_hover'] = terminal_hover(call=call, observe=cleanup_observe, airsim=airsim, out=out)
                if not result['cleanup_hover']['passed']:
                    raise RuntimeError('Cleanup hover did not settle: ' + '; '.join(result['cleanup_hover']['errors']))
                ending = after_cleanup_hover(task, stopped=stopped, collided=result['collision'] is not None)
                if ending == 'land':
                    phase = 'cleanup_landing'
                    result['landing'] = land_in_place(call=call, observe=observe, origin=origin, out=out,
                                                      horizontal_limit=horizontal_limit)
                    result['errors'].extend('Landing: '+e for e in result['landing']['errors'])
                else:
                    result['landing']['reason'] = ending
        except Exception as exc:
            result['errors'].append('Cleanup: ' + repr(exc))
        long_client.close()
        result['navigation_passed'] = bool(navigation is not None and navigation.result.get('passed'))
        bridge = (result.get('navigation') or {}).get('bridge_shutdown', {})
        result['lifecycle_passed'] = not result['errors'] and bridge.get('passed') is True
        result['passed'] = flight_passed(result)
        dump_json(out/'summary.json', result)
        print('SCENARIO_FLIGHT_RESULT ' + json.dumps({key: result.get(key) for key in
              ('passed', 'errors', 'navigation_passed', 'collision')}, ensure_ascii=False), flush=True)
    return result

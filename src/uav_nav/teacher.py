"""The waypoint teacher of the Exp04 episodes, and the worker that flies it in place of the model.

The teacher gives the official action for the pose where an action starts: fly the
episode's polyline, turn at its corners, STOP near its end. It is a pure function of
the pose, so a teacher flight, a flight with wrong actions and a DAgger flight label
every state alike. Its numbers are in the scenario's teacher.json; the route is the
task's. It labels training data and drives collection flights; it never reaches a model.

Headings move on the 30 deg lattice of the official turns: the teacher keeps its
heading while the bearing to the current leg's end is within 22.5 deg of it, else
turns towards it; then takes the longest forward step that does not pass that end
by more than 1.5 m. Holding a heading up to 22.5 deg off (not 15) stops it turning
back and forth when the lattice lies half a step off the leg, as after a turned start.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time

import numpy as np

from .sim import append_json
from .camera import image_body_pose
from .openfly_actions import VECTORS, decode_details

STOP, FORWARD_3, LEFT, RIGHT, UP, DOWN, FORWARD_6, FORWARD_9 = 0, 1, 2, 3, 4, 5, 8, 9
STEPS = ((FORWARD_9, 9.), (FORWARD_6, 6.), (FORWARD_3, 3.))
# Recorded in every collection flight and training row; the name stays as recorded.
TEACHER_PROTOCOL = 'scenario_route_teacher_v1'
DECISION_LOG = 'teacher_decisions.jsonl'
PROTOCOL = 'waypoint_route_teacher_v1'
HOLD_DEG = 22.5
_MOVES = (FORWARD_3, FORWARD_6, FORWARD_9, LEFT, RIGHT)
_REQUEST_ID = re.compile(r'physical_(\d+)_attempt_(\d+)')
_WRONG_ACTIONS = (LEFT, RIGHT, FORWARD_3)


def wrap(degrees):
    return (degrees+180.) % 360.-180.


def step(pose, action):
    """Pose after an official action: (x, y, height, yaw)."""
    x, y, z, yaw = pose
    lengths = dict((a, m) for a, m in STEPS)
    if action in lengths:
        return (x+lengths[action]*math.cos(math.radians(yaw)), y+lengths[action]*math.sin(math.radians(yaw)), z, yaw)
    if action in (LEFT, RIGHT):
        return (x, y, z, wrap(yaw+(-30. if action == LEFT else 30.)))
    if action in (UP, DOWN):
        return (x, y, z+(3. if action == UP else -3.), yaw)
    return pose


class RoofGrid:
    """Highest surface (CARLA z, metres) on a regular x/y grid; unknown outside it."""

    def __init__(self, grid):
        if grid.get('schema') != 'roof_grid_v1' or 'partial' in grid:
            raise ValueError('Not a complete roof_grid_v1 (a scan that stopped part way leaves "partial")')
        self.x0, self.y0, self.step = float(grid['x0']), float(grid['y0']), float(grid['step_m'])
        self.top = np.asarray(grid['top_m'], dtype=float)

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def max_within(self, x, y, radius_m):
        low = np.floor([(x-radius_m-self.x0)/self.step, (y-radius_m-self.y0)/self.step]).astype(int)
        high = np.ceil([(x+radius_m-self.x0)/self.step, (y+radius_m-self.y0)/self.step]).astype(int)
        if (low < 0).any() or high[0] >= self.top.shape[0] or high[1] >= self.top.shape[1]:
            return math.inf
        xs = self.x0+self.step*np.arange(low[0], high[0]+1)
        ys = self.y0+self.step*np.arange(low[1], high[1]+1)
        near = np.hypot(*np.meshgrid(xs-x, ys-y, indexing='ij')) <= radius_m
        block = self.top[low[0]:high[0]+1, low[1]:high[1]+1]
        return float(block[near].max()) if near.any() else float(self.top[round((x-self.x0)/self.step),
                                                                           round((y-self.y0)/self.step)])


def _segment_distance(p, a, b):
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    t = np.clip(np.dot(p-a, b-a)/max(np.dot(b-a, b-a), 1e-9), 0., 1.)
    return float(np.linalg.norm(p-(a+t*(b-a))))


class WaypointTeacher:
    def __init__(self, config, task, roofs):
        if config.get('schema') != PROTOCOL:
            raise ValueError('Not a waypoint route teacher configuration')
        self.c, self.roofs = config, roofs
        # The route starts where the task's planned path does, never at a jittered spawn.
        start = task['reference_path']['carla_m'][0][:2]
        self.points = [tuple(start), *(tuple(p) for p in task['route']['waypoints_carla_xy_m'])]
        self.last = len(self.points)-2
        self.reach, self.stop = float(config['reach_radius_m']), float(config['stop_radius_m'])
        self.ground_z = float(task['start_carla_m'][2])-.6   # The spawn sits 0.6 m above the ground.

    @classmethod
    def load(cls, scenario_dir, task):
        config = json.loads((Path(scenario_dir)/'teacher.json').read_text())
        root = Path(scenario_dir).resolve().parents[2]
        return cls(config, task, RoofGrid.load(root/config['roofs']))

    def _nearest_leg(self, x, y):
        distances = [_segment_distance((x, y), a, b) for a, b in zip(self.points, self.points[1:])]
        return max(range(len(distances)), key=lambda k: (-round(distances[k], 6), k))

    def _passed(self, x, y, k):
        """Leg k is done near its end, or once the pose projects to within reach of the end along it."""
        a, b = np.asarray(self.points[k]), np.asarray(self.points[k+1])
        length = float(np.linalg.norm(b-a))
        along = float(np.dot(np.array([x, y])-a, (b-a)/length))
        return math.dist((x, y), b) <= self.reach or along >= length-self.reach

    def label(self, pose):
        """The teacher's action for an action starting at pose (x, y, height above start, yaw)."""
        x, y, _, yaw = pose
        k = self._nearest_leg(x, y)
        while k < self.last and self._passed(x, y, k):
            k += 1
        target = self.points[k+1]
        remaining = math.dist((x, y), target)
        if k == self.last and remaining <= self.stop:
            return STOP
        error = wrap(math.degrees(math.atan2(target[1]-y, target[0]-x))-yaw)
        if abs(error) > HOLD_DEG:
            return LEFT if error < 0 else RIGHT
        return next(action for action, metres in STEPS if metres <= remaining+1.5)

    def _clear(self, x, y, height):
        corridor = min(_segment_distance((x, y), a, b) for a, b in zip(self.points, self.points[1:]))
        roof = self.roofs.max_within(x, y, float(self.c['roof_margin_m']))
        return corridor <= float(self.c['corridor_m']) and roof <= self.ground_z+height-float(self.c['roof_clearance_m'])

    def safe_wrong_action(self, pose, action):
        """A forward step or a turn, where the teacher is not stopping, ending and passing inside the corridor
        and clear of the roofs."""
        if action not in _MOVES or self.label(pose) == STOP:
            return False
        end = step(pose, action)
        middle = ((pose[0]+end[0])/2, (pose[1]+end[1])/2)
        return self._clear(*end[:2], pose[2]) and self._clear(*middle, pose[2])

    def followable(self, pose, action):
        """Whether a policy's own action may be flown in place of the label (DAgger)."""
        return action in _MOVES and self.safe_wrong_action(pose, action)


def load_teacher(scenario_dir, task):
    """The scenario's teacher."""
    return WaypointTeacher.load(scenario_dir, task)


def teacher_files(scenario_dir):
    """Which teacher labelled a flight: its schema and the SHA256 of teacher.json and the roof grid it names."""
    folder = Path(scenario_dir).resolve()
    root = folder.parents[2]
    config = json.loads((folder/'teacher.json').read_text())
    paths = [folder/'teacher.json', *([root/config['roofs']] if config.get('roofs') else [])]
    return {'schema': config.get('schema'),
            'sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def encode_action(action_id, model_config, unnorm_key='vlnv11'):
    """Action tokens the official decoder maps back to action_id, with a decode roundtrip."""
    config = json.loads(Path(model_config).read_text())
    stats = config['norm_stats'][unnorm_key]['action']
    low, high = (np.asarray(stats[key], dtype=np.float32) for key in ('q01', 'q99'))
    normalized = np.clip(2*(VECTORS[action_id].astype(np.float32)-low)/(high-low+np.float32(1e-8))-1, -1, 1)
    normalized = np.where(np.asarray(stats['min']) == np.asarray(stats['max']), 0, normalized)
    bins = np.linspace(-1, 1, config['n_action_bins'])
    centers = (bins[:-1]+bins[1:])/2
    vocab = config['text_config']['vocab_size']-config['pad_to_multiple_of']
    tokens = vocab-np.digitize(normalized, bins)
    recovered = centers[np.clip(vocab-tokens-1, 0, len(centers)-1)]
    recovered = np.where(stats['mask'], .5*(recovered+1)*(high-low)+low, recovered)
    details = decode_details(recovered, protocol='official_eval_v1')
    if details['action_id'] != action_id or details['fallback_to_stop']:
        raise ValueError('Teacher target did not survive the official decoder')
    return {'action_id': action_id, 'action_tokens': tokens.tolist(), 'raw_action': recovered.tolist(),
            'rounded_action': details['rounded_action'], 'decoding': details,
            'action_tokens_kind': 'teacher_supervision_encoding_not_model_generation'}


class TeacherWorker:
    """Stands where the model client stands in a model flight and answers from the teacher.

    The label is for the pose where the requested decision's action will start: the approved
    endpoint of the action in flight, or the capture pose at rest. A flight may instead fly a
    random wrong action (seeded, at most two, only where safe); the label stays the teacher's.
    A delay like the model's keeps the executor's handovers as in a model flight.
    """
    model_used = False
    adapter_directory = None
    process = None
    broken = False
    decision_source = 'offline_route_teacher'

    def __init__(self, output, teacher, model_config, *, wrong_action_rate=0., seed=0, max_wrong_actions=2,
                 decision_delay=True, unnorm_key='vlnv11', follows_model=False):
        self.output, self.teacher, self.model_config = Path(output), teacher, model_config
        self.rate, self.wrong_left, self.unnorm_key = wrong_action_rate, max_wrong_actions, unnorm_key
        self.random, self.seed = random.Random(seed), seed
        self.delay = random.Random(seed+1) if decision_delay else None
        self.context = self.frame = None
        self.follows_model = follows_model   # DAgger: a resident model's proposal comes with every request.
        self.decisions = 0

    def start(self, timeout=None):
        return {'event': 'ready', 'model_used': False, 'model_process_started': False,
                'teacher_protocol': TEACHER_PROTOCOL, 'decision_source': self.decision_source,
                'wrong_action_rate': self.rate, 'seed': self.seed}

    def bind_frame(self, *, offset, origin_carla, ground_local_ned):
        self.frame = {'offset': [float(v) for v in offset], 'origin': [float(v) for v in origin_carla],
                      'ground': [float(v) for v in ground_local_ned]}

    def set_navigation_context(self, context):
        self.context = context

    def _carla(self, local_ned):
        f = self.frame
        g = [l+o for l, o in zip(local_ned, f['offset'])]
        return f['origin'][0]+g[0], f['origin'][1]+g[1], f['ground'][2]-local_ned[2]

    def _start_pose(self, images):
        if self.context is None:   # The first decision, at rest where the frame was taken.
            folder = Path(images[-1]).resolve().parent.parent
            body = image_body_pose(json.loads((folder/'samples.jsonl').read_text().splitlines()[0]))
            local = [float(body['position'][k]) for k in ('x_val', 'y_val', 'z_val')]
            w, x, y, z = (float(body['orientation'][k]) for k in ('w_val', 'x_val', 'y_val', 'z_val'))
            return (*self._carla(local), math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))))
        target, ground = self.context['current_approved_target'], self.context['ground_origin_ned_m']
        east, north, up = target['position_m']
        local = [ground[0]+north, ground[1]+east, ground[2]-up]
        return (*self._carla(local), wrap(math.degrees(math.pi/2-float(target['yaw_rad']))))

    def infer(self, request_id, instruction, images, timeout=60, *, image_channel_order='bgr_as_rgb',
              prompt_protocol='eval_raw', decoding_protocol='official_eval_v1', proposal=None):
        began = time.monotonic()
        match = _REQUEST_ID.fullmatch(request_id)
        if self.frame is None or self.broken or match is None or len(images) != 3:
            raise ValueError('The teacher needs a bound frame, a physical request id and three frames')
        pose = self._start_pose(images)
        label = self.teacher.label(pose)
        executed = label
        if proposal is not None:
            executed = proposal if proposal != label and self.teacher.followable(pose, proposal) else label
        elif self.wrong_left > 0 and label not in (STOP, DOWN) and self.random.random() < self.rate:
            options = [a for a in self.random.sample(_WRONG_ACTIONS, 3)
                       if a != label and self.teacher.safe_wrong_action(pose, a)]
            if options:
                executed = options[0]
                self.wrong_left -= 1
        if self.delay is not None:
            time.sleep(2.2 if self.delay.random() < .05 else self.delay.uniform(1., 1.5))
        images = [str(Path(path).resolve()) for path in images]
        in_flight = (None if self.context is None or self.context.get('stationary')
                     else self.context['current_action']['action_id'])
        append_json(self.output/DECISION_LOG, {
            'request_id': request_id, 'decision_index': int(match[1]), 'instruction': instruction, 'images': images,
            'label_action_id': label, 'executed_action_id': executed, 'model_proposal_action_id': proposal,
            'in_flight_action_id': in_flight, 'action_start_pose_carla': list(pose)})
        self.decisions += 1
        return {**encode_action(executed, self.model_config, self.unnorm_key), 'passed': True,
                'request_id': request_id, 'instruction': instruction, 'images': images, 'model_used': False,
                'decision_source': self.decision_source, 'teacher_protocol': TEACHER_PROTOCOL,
                'image_channel_order': image_channel_order, 'prompt_protocol': prompt_protocol,
                'decoding_protocol': decoding_protocol, 'inference_s': time.monotonic()-began}

    def close(self, pending_timeout=30):
        self.broken = True
        return {'passed': True, 'signals': [], 'pid': None, 'returncode': 0, 'model_process_started': False,
                'teacher_decisions': self.decisions}


class DaggerWorker:
    """A collection flight that follows a resident model (DAgger).

    The model infers on every frame and its action is proposed to the teacher, which flies
    it where its followable() allows and its own label elsewhere. The labels are in
    teacher_decisions.jsonl; the model's output on each frame in resident_model_comparison.jsonl.
    """
    model_used = False
    model_resident = True
    adapter_directory = None

    def __init__(self, teacher, resident, output, adapter):
        self.teacher, self.resident, self.output = teacher, resident, Path(output)
        self.decision_source = teacher.decision_source
        self.rendering_condition = {
            'model_resident': True, 'resident_adapter': str(adapter),
            'real_inference_on_each_teacher_observation': True,
            'real_model_output_used_for_navigation': True,
            'decision_source': self.decision_source, 'autonomous_navigation': False}

    @property
    def process(self):
        return self.resident.process

    @property
    def broken(self):
        return self.teacher.broken or self.resident.broken

    @broken.setter
    def broken(self, value):
        self.teacher.broken = self.resident.broken = value

    def start(self, timeout=None):
        options = {} if timeout is None else {'timeout': timeout}
        ready = self.resident.start(**options)
        return {**self.teacher.start(**options), 'model_resident': True,
                'model_process_started': True, 'resident_model_ready': ready,
                'rendering_condition': self.rendering_condition}

    def bind_frame(self, **frame):
        self.teacher.bind_frame(**frame)

    def set_navigation_context(self, context):
        self.teacher.set_navigation_context(context)

    def infer(self, request_id, instruction, images, timeout=60, **protocols):
        value = self.resident.infer(request_id, instruction, images, timeout=timeout, **protocols)
        supervision = self.teacher.infer(request_id, instruction, images, timeout=timeout,
                                         proposal=value['action_id'], **protocols)
        comparison = {'request_id': request_id, 'monotonic_s': time.monotonic(),
            **self.rendering_condition, 'model_used': False, 'images': list(images),
            'instruction': instruction, 'resident_instruction': instruction,
            'executed_action_id': supervision['action_id'], 'model_action_id': value['action_id'],
            'model_action_tokens': value['action_tokens'], 'model_inference_s': value.get('inference_s'),
            'model_result': str(self.output / 'model' / request_id / 'result.json')}
        with (self.output / 'resident_model_comparison.jsonl').open('a') as stream:
            stream.write(json.dumps(comparison, ensure_ascii=False, allow_nan=False) + '\n')
        return {**supervision, 'model_resident': True, 'real_model_output_used_for_navigation': True}

    def close(self, pending_timeout=30):
        results = {}
        for name, worker in (('teacher', self.teacher), ('resident_model', self.resident)):
            try:
                results[name] = worker.close(pending_timeout=pending_timeout)
            except Exception as exc:
                results[name] = {'passed': False, 'error': repr(exc)}
        real = results['resident_model']
        return {'passed': all(value.get('passed') is True for value in results.values()),
                'model_used': False, 'model_resident': True, 'shutdowns': results,
                'pid': real.get('pid'), 'returncode': real.get('returncode'),
                'signals': real.get('signals', [])}

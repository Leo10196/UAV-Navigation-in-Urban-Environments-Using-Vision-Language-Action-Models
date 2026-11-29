"""The waypoint teacher of the Exp04 episodes: pure pose -> action. No simulator."""
import importlib.util
import json
import math
from pathlib import Path
import random
import tempfile
import sys
import unittest

from uav_nav import teacher as T

R = T

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {'schema': 'waypoint_route_teacher_v1', 'reach_radius_m': 10, 'stop_radius_m': 6, 'corridor_m': 25,
          'roof_clearance_m': 5, 'roof_margin_m': 8}


def flat_roofs(height=0., tower=None):
    """A 3 m grid over x -60..260, y -150..60, flat, with an optional tall block ((x0, x1), (y0, y1), top)."""
    xs, ys = range(-60, 261, 3), range(-150, 61, 3)
    top = [[(tower[2] if tower and tower[0][0] <= x <= tower[0][1] and tower[1][0] <= y <= tower[1][1] else height)
            for y in ys] for x in xs]
    return T.RoofGrid({'schema': 'roof_grid_v1', 'x0': -60., 'y0': -150., 'step_m': 3., 'top_m': top})


def route_task(points=((100., 0.), (100., -60.), (180., -100.)), start=(0., 0.), height=45.):
    yaw = math.degrees(math.atan2(points[0][1]-start[1], points[0][0]-start[0]))
    corners = [list(start), *[list(p) for p in points]]
    length = sum(math.dist(a, b) for a, b in zip(corners, corners[1:]))
    return {'scenario_id': 'test-route', 'start_carla_m': [*start, .6], 'initial_yaw_deg': yaw, 'setup_height_m': height,
            'budget': {'max_actions': 60}, 'route': {'waypoints_carla_xy_m': corners[1:], 'goal_radius_m': 20.,
                                                     'waypoint_radius_m': 25.},
            'reference_path': {'carla_m': [[*c, height] for c in corners], 'length_m': length}}


def fly(teacher, task, pose, *, wrong_rate=0., seed=0):
    """Apply the teacher's actions (and up to two deliberate wrong ones) until STOP; return the poses."""
    rng, wrong_left, poses = random.Random(seed), 2, [pose]
    for _ in range(task['budget']['max_actions']):
        action = teacher.label(pose)
        if action == R.STOP:
            return poses, True
        if wrong_left and rng.random() < wrong_rate:
            options = [a for a in (R.LEFT, R.RIGHT, R.FORWARD_3) if a != action and teacher.safe_wrong_action(pose, a)]
            if options:
                action, wrong_left = rng.choice(options), wrong_left-1
        pose = R.step(pose, action)
        poses.append(pose)
    return poses, False


class RoofGridTests(unittest.TestCase):
    def test_the_highest_roof_near_a_point_and_unknown_ground_outside_the_grid(self):
        roofs = flat_roofs(tower=((30, 40), (-10, 10), 60.))
        self.assertEqual(roofs.max_within(0., 0., 8.), 0.)
        self.assertEqual(roofs.max_within(25., 0., 8.), 60.)
        self.assertEqual(roofs.max_within(258., 0., 8.), math.inf)
        self.assertEqual(roofs.max_within(0., -400., 8.), math.inf)

    def test_a_partial_scan_or_another_kind_of_grid_is_refused(self):
        grid = {'schema': 'roof_grid_v1', 'x0': 0., 'y0': 0., 'step_m': 3., 'top_m': [[0.]]}
        for bad in ({**grid, 'partial': True}, {**grid, 'schema': 'height_map'}, {k: v for k, v in grid.items() if k != 'schema'}):
            with self.subTest(bad={k: v for k, v in bad.items() if k != 'top_m'}), self.assertRaises(ValueError):
                T.RoofGrid(bad)
        self.assertEqual(T.RoofGrid.load(ROOT/'configs/maps/Town10HD/roofs.json').top.shape, (117, 97))


class WaypointTeacherTests(unittest.TestCase):
    def setUp(self):
        self.task = route_task()
        self.teacher = T.WaypointTeacher(CONFIG, self.task, flat_roofs())
        self.start = (0., 0., 45., self.task['initial_yaw_deg'])

    def assert_route(self, poses, stopped, task=None):
        task = task or self.task
        points = task['route']['waypoints_carla_xy_m']
        self.assertTrue(stopped)
        self.assertLessEqual(math.dist(poses[-1][:2], points[-1]), 6.)
        first = next(i for i, p in enumerate(poses) if math.dist(p[:2], points[0]) <= 10.)
        self.assertTrue(any(math.dist(p[:2], points[1]) <= 10. for p in poses[first:]))

    def test_from_the_start_it_passes_both_turn_points_and_stops_at_the_goal(self):
        self.assert_route(*fly(self.teacher, self.task, self.start))

    def test_from_offset_starts_and_with_wrong_actions_it_still_reaches_the_goal(self):
        for seed in range(60):
            rng = random.Random(seed)
            pose = (rng.uniform(-6, 6), rng.uniform(-1.5, 1.5), 45., self.task['initial_yaw_deg']+rng.uniform(-15, 15))
            with self.subTest(seed=seed):
                poses, stopped = fly(self.teacher, self.task, pose, wrong_rate=.2, seed=seed)
                self.assert_route(poses, stopped)
                self.assertLessEqual(len(poses), 45)   # No turn-back-and-forth: about 36 actions without offsets.

    def test_far_from_the_route_or_off_the_roof_grid_no_wrong_action_is_safe(self):
        for pose in ((0., -80., 45., 0.), (250., 0., 45., 0.), (50., 0., 45., 0.)):
            self.assertIn(self.teacher.label(pose), (R.STOP, R.FORWARD_3, R.LEFT, R.RIGHT, R.FORWARD_6, R.FORWARD_9))
        self.assertFalse(self.teacher.safe_wrong_action((0., -80., 45., 0.), R.FORWARD_9))
        self.assertFalse(self.teacher.safe_wrong_action((250., 0., 45., 0.), R.FORWARD_3))
        self.assertTrue(self.teacher.safe_wrong_action((50., 0., 45., 0.), R.FORWARD_9))

    def test_a_wrong_action_towards_a_tall_roof_or_a_vertical_one_is_never_safe(self):
        teacher = T.WaypointTeacher(CONFIG, self.task, flat_roofs(tower=((55, 70), (-20, 20), 42.)))
        self.assertFalse(teacher.safe_wrong_action((50., 0., 45., 0.), R.FORWARD_9))
        for action in (R.UP, R.DOWN, R.STOP):
            self.assertFalse(self.teacher.safe_wrong_action((50., 0., 45., 0.), action))
            self.assertFalse(self.teacher.followable((50., 0., 45., 0.), action))
        self.assertTrue(self.teacher.followable((50., 0., 45., 0.), R.RIGHT))


class EpisodeTeacherTests(unittest.TestCase):
    """Every Exp04 episode, its own teacher.json and the surveyed roof grid."""

    @classmethod
    def setUpClass(cls):
        from uav_nav.scenario_flight import load_task
        scenario = importlib.util.spec_from_file_location('scenario_entry_t', ROOT/'scripts/scenario.py')
        sys.path.insert(0, str(ROOT/'scripts'))
        cls.entry = importlib.util.module_from_spec(scenario); scenario.loader.exec_module(cls.entry)
        cls.tasks = [load_task(folder.name) for folder in sorted((ROOT/'configs/scenarios').glob('town10hd-ep-*'))]

    def check(self, task, teacher, pose, **flight):
        poses, stopped = fly(teacher, task, pose, **flight)
        points = task['route']['waypoints_carla_xy_m']
        self.assertTrue(stopped, f'no STOP in {task["budget"]["max_actions"]} actions')
        self.assertLessEqual(math.dist(poses[-1][:2], points[-1]), teacher.stop)
        if len(points) > 1:   # Corners are cut by up to the 10 m reach plus heading-hold drift; scoring allows 25 m.
            first = next(i for i, p in enumerate(poses) if math.dist(p[:2], points[0]) <= 15.)
            self.assertTrue(any(math.dist(p[:2], points[1]) <= 15. for p in poses[first:]))
        self.assertLessEqual(len(poses)-1, task['budget']['max_actions'])

    def test_the_teacher_flies_every_episode_from_nominal_and_disturbed_starts(self):
        for task in self.tasks:
            teacher = T.load_teacher(ROOT/'configs/scenarios'/task['scenario_id'], task)
            start = (*task['start_carla_m'][:2], task['setup_height_m'], task['initial_yaw_deg'])
            with self.subTest(episode=task['scenario_id']):
                self.check(task, teacher, start)
            for seed in range(10):
                moved = self.entry.jittered(task, seed)
                pose = (*moved['start_carla_m'][:2], task['setup_height_m'], moved['initial_yaw_deg'])
                with self.subTest(episode=task['scenario_id'], seed=seed):
                    self.check(task, teacher, pose, wrong_rate=.2 if seed % 2 else 0., seed=seed)

    def test_the_teacher_stops_within_twelve_metres_on_the_last_leg(self):
        # A 9 m step from 20 m out lands within 12 m: one action start inside, 8 m short of the scored 20 m.
        for task in self.tasks:
            teacher = T.load_teacher(ROOT/'configs/scenarios'/task['scenario_id'], task)
            (ax, ay), (gx, gy) = teacher.points[-2], teacher.points[-1]
            yaw = math.degrees(math.atan2(gy-ay, gx-ax))
            back = lambda metres: (gx-metres*math.cos(math.radians(yaw)), gy-metres*math.sin(math.radians(yaw)),
                                   task['setup_height_m'], yaw)
            with self.subTest(episode=task['scenario_id']):
                self.assertEqual(teacher.label(back(11.)), T.STOP)
                self.assertNotEqual(teacher.label(back(13.)), T.STOP)
                self.assertNotEqual(teacher.label((*task['start_carla_m'][:2], task['setup_height_m'],
                                                   task['initial_yaw_deg'])), T.STOP)
                if len(teacher.points) > 2:
                    self.assertNotEqual(teacher.label((*teacher.points[1], task['setup_height_m'], yaw)), T.STOP)

    def test_a_teacher_loaded_for_a_jittered_flight_follows_the_nominal_route(self):
        # Collection hands the teacher the jittered task; its route must still start at the nominal start.
        for task in self.tasks[::10]:
            folder = ROOT/'configs/scenarios'/task['scenario_id']
            nominal = T.load_teacher(folder, task)
            self.assertEqual(nominal.points[0], tuple(task['reference_path']['carla_m'][0][:2]))
            for seed in (102, 305, 711):
                moved = self.entry.jittered(task, seed)
                teacher = T.load_teacher(folder, moved)
                start = (*moved['start_carla_m'][:2], task['setup_height_m'], moved['initial_yaw_deg'])
                poses, _ = fly(nominal, task, start, wrong_rate=.2, seed=seed)
                with self.subTest(episode=task['scenario_id'], seed=seed):
                    self.assertEqual(teacher.points, nominal.points)
                    self.assertEqual([teacher.label(p) for p in poses], [nominal.label(p) for p in poses])

    def test_the_teacher_files_name_the_schema_and_hash_each_file(self):
        import hashlib
        digest = lambda path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
        files = T.teacher_files(ROOT/'configs/scenarios/town10hd-ep-e1e2-045')
        self.assertEqual(files['schema'], 'waypoint_route_teacher_v1')
        self.assertEqual(files['sha256'], {path: digest(path) for path in (
            'configs/scenarios/town10hd-ep-e1e2-045/teacher.json', 'configs/maps/Town10HD/roofs.json')})


class DaggerWorkerTests(unittest.TestCase):
    """A collection flight that follows a resident model: the model asks, the teacher decides what flies."""

    class Teacher:
        decision_source, follows_model, broken = 'offline_route_teacher', True, False

        def __init__(self):
            self.frames, self.proposals = [], []

        def start(self, timeout=None):
            return {'event': 'ready', 'teacher': True}

        def bind_frame(self, **frame):
            self.frames.append(frame)

        def set_navigation_context(self, context):
            self.context = context

        def infer(self, request_id, instruction, images, timeout=60, *, proposal=None, **protocols):
            self.proposals.append(proposal)
            return {'action_id': 9 if proposal == 2 else proposal, 'request_id': request_id, 'passed': True}

        def close(self, pending_timeout=30):
            return {'passed': True}

    class Resident:
        process, broken = 'resident-process', False

        def __init__(self, action):
            self.action, self.asked = action, []

        def start(self, timeout=None):
            return {'event': 'ready'}

        def infer(self, request_id, instruction, images, timeout=60, **protocols):
            self.asked.append(instruction)
            return {'action_id': self.action, 'action_tokens': [1]*8, 'inference_s': .5}

        def close(self, pending_timeout=30):
            return {'passed': True, 'pid': 7, 'returncode': 0, 'signals': []}

    def test_the_model_proposes_on_every_frame_and_the_teacher_answers(self):
        teacher, resident = self.Teacher(), self.Resident(2)
        with tempfile.TemporaryDirectory() as folder:
            worker = T.DaggerWorker(teacher, resident, folder, Path('/adapter'))
            self.assertTrue(worker.start()['model_resident'])
            worker.bind_frame(offset=[0., 0., 0.], origin_carla=[0., 0., 0.], ground_local_ned=[0., 0., 0.])
            self.assertEqual(len(teacher.frames), 1)
            answer = worker.infer('physical_00_attempt_000', 'Fly to the park.', ['a', 'b', 'c'])
            self.assertEqual((teacher.proposals, resident.asked), ([2], ['Fly to the park.']))
            self.assertEqual((answer['action_id'], answer['real_model_output_used_for_navigation']), (9, True))
            row = json.loads((Path(folder)/'resident_model_comparison.jsonl').read_text())
            self.assertEqual((row['executed_action_id'], row['model_action_id'], row['model_used']), (9, 2, False))
            self.assertEqual(worker.process, 'resident-process')
            worker.broken = True
            self.assertTrue(teacher.broken and resident.broken)
            closed = worker.close()
            self.assertEqual((closed['passed'], closed['pid'], closed['model_resident']), (True, 7, True))


if __name__ == '__main__':
    unittest.main()

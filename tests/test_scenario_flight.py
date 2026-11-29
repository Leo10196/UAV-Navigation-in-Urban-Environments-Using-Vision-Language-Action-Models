"""Scenario flights on the direct layer: task files, coordinator and scoring. No simulator or model."""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from uav_nav import scenario_flight as F
from uav_nav import scenario_metrics as M
from uav_nav import navigation as nav
from test_navigation import mock_commit_receipt, observation, state

TASK = 'town10hd-ep-e1e2-045'


class TaskFileTests(unittest.TestCase):

    def test_a_task_out_of_the_executor_envelope_or_with_unknown_budgets_is_refused(self):
        good = json.loads((F.SCENARIOS/TASK/'task.json').read_text())
        for change in ({'altitude_ceiling_m': 63.}, {'altitude_floor_m': .5}, {'setup_height_m': 13.},
                       {'budget': {**good['budget'], 'extra': 1}}, {'budget': {**good['budget'], 'max_actions': 200}},
                       {'schema': 'other_task_v1'}, {'instruction': ' '}, {'evaluation_protocol': 'landmark_route_v1'}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as folder:
                (Path(folder)/TASK).mkdir()
                (Path(folder)/TASK/'task.json').write_text(json.dumps({**good, **change}))
                with patch.object(F, 'SCENARIOS', Path(folder)), self.assertRaises(ValueError):
                    F.load_task(TASK)

    def route_task(self, **change):
        good = json.loads((F.SCENARIOS/TASK/'task.json').read_text())
        return {**good, 'evaluation_protocol': 'official_episode_v1', 'setup_height_m': 45., 'altitude_floor_m': 41.5,
                'altitude_ceiling_m': 54.5, 'finish': 'hover', 'setup_climb_speed_m_s': 1.,
                'route': {'waypoints_carla_xy_m': [[0., 0.], [10., 0.]], 'goal_radius_m': 20., 'waypoint_radius_m': 25.},
                **change}

    def load(self, content):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/TASK).mkdir()
            (Path(folder)/TASK/'task.json').write_text(json.dumps(content))
            with patch.object(F, 'SCENARIOS', Path(folder)):
                return F.load_task(TASK)

    def test_an_official_episode_needs_its_route(self):
        self.assertEqual(self.load(self.route_task())['evaluation_protocol'], 'official_episode_v1')
        with self.assertRaises(ValueError):
            self.load(self.route_task(route=None))

    def test_an_episode_that_hovers_at_the_end_loads(self):
        task = self.load(self.route_task())
        self.assertEqual((task['finish'], task['setup_climb_speed_m_s']), ('hover', 1.))

    def test_an_episode_without_its_route_or_out_of_its_limits_is_refused(self):
        bad = [self.route_task(route=None), self.route_task(route={'waypoints_carla_xy_m': [], 'goal_radius_m': 20.,
                                                                    'waypoint_radius_m': 25.}),
               self.route_task(route={'waypoints_carla_xy_m': [[0., 0.]], 'goal_radius_m': 0., 'waypoint_radius_m': 25.}),
               self.route_task(finish='orbit'), self.route_task(setup_climb_speed_m_s=1.5),
               self.route_task(setup_climb_speed_m_s=0.), self.route_task(altitude_ceiling_m=63.),
               self.route_task(start_jitter_range={'along_m': -1., 'across_m': 1.5, 'yaw_deg': 15.}),
               self.route_task(start_jitter_range={'along_m': 6., 'across_m': 1.5}),
               self.route_task(start_jitter_range={'along_m': '6', 'across_m': 1.5, 'yaw_deg': 15.}),
               self.route_task(start_jitter_range={'along_m': 6., 'across_m': 1.5, 'yaw_deg': 15., 'up_m': 1.})]
        for content in bad:
            with self.subTest(content={k: content.get(k) for k in ('route', 'finish', 'setup_climb_speed_m_s',
                                                                   'altitude_ceiling_m', 'start_jitter_range')}), \
                    self.assertRaises(ValueError):
                self.load(content)


    def test_only_an_adapter_trained_on_this_input_may_fly(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'adapter.json').write_text(json.dumps(F.MODEL_INPUT))
            self.assertEqual(F.adapter_metadata(folder)['unnorm_key'], 'vlnv11')
            (Path(folder)/'adapter.json').write_text(json.dumps({**F.MODEL_INPUT, 'unnorm_key': 'vlnv1'}))
            with self.assertRaisesRegex(ValueError, 'vlnv1'):
                F.adapter_metadata(folder)


class ProfileTests(unittest.TestCase):
    def test_the_profile_is_the_released_direct_one_with_rest_capture_limits_and_the_turn_rate(self):
        spec, profile = F.execution_profile(7.)
        self.assertTrue(spec.startswith('direct:'))
        self.assertEqual((profile['cruise_speed_m_s'], profile['yaw_rate_deg_s']), (1., 7.))
        self.assertAlmostEqual(math.degrees(profile['max_yaw_rate_rad_s']), 9.)
        self.assertEqual({key: profile[key] for key in F.STOP_THEN_INFER_LIMITS}, F.STOP_THEN_INFER_LIMITS)
        _, sweep = F.execution_profile(4.5, tracker_turn_rate_deg_s=10.)
        self.assertAlmostEqual(math.degrees(sweep['max_yaw_rate_rad_s']), 12.)
        config, execution = F.flight_settings(F.load_task(TASK), profile)
        self.assertEqual(config['task_observation_policy'], 'stop_then_infer_v1')
        self.assertEqual(config['image_channel_order'], 'bgr_as_rgb')
        self.assertEqual(config['supported_action_ids'], [0, 1, 2, 3, 4, 5, 8, 9])
        self.assertEqual(execution['forward_reference'], 'line')
        self.assertEqual(execution['bridge_config']['max_capture_displacement_m'], 2.5)


class Plant:
    """A synthetic bridge that settles a little off each target; tests the coordinator, not flight."""
    def __init__(self, goals):
        self.goals, self.now, self.token, self.pending, self.target = goals, 0., 0, None, None
        self.p, self.yaw = np.array([0., 0., 45.]), 0.

    def sleep(self, dt):
        self.now += dt

    def request(self, op, **kwargs):
        if op == 'goal':
            self.goals.append(kwargs)
            self.token += 1; self.pending = {'goal': {**kwargs, 'token': self.token}, 'phase': 'ready'}
            return {'submitted': True, 'goal_token': self.token, 'control_epoch': 1}
        if op == 'commit_goal':
            self.target = self.pending['goal']; self.pending = None
            receipt = mock_commit_receipt(self.token, self.target['goal_id'], state(self.p, self.yaw))
            self.p = np.asarray(self.target['position_m'])+[.04, -.05, .03]
            self.yaw = self.target['yaw_rad']+math.radians(.2)
            return receipt
        if op == 'status':
            goal = None if self.target is None else {'goal_id': self.target['goal_id'], 'kind': self.target['kind'],
                                                     'token': self.token}
            return {'fault': None, 'state_age_s': 0., 'pending_goal': self.pending, 'goal': goal,
                    'progress': {'yaw_reference_goal_token': self.token, 'yaw_reference_complete': True},
                    'state': state(self.p, self.yaw)}
        raise AssertionError(op)


class NavigationTests(unittest.TestCase):
    def navigation(self, folder, script, task=None, turn_rates=None):
        task = task or F.load_task(TASK)
        config, execution = F.flight_settings(task, F.execution_profile(4.5)[1])
        owner = F.ScenarioNavigation(None, config, execution, folder, task=task, script=script, turn_rates=turn_rates)
        owner.out, owner.ground = Path(folder), np.zeros(3)
        return owner

    def fly(self, owner):
        goals = []
        plant = Plant(goals); owner.bridge = plant
        owner.observe = lambda: observation(state(plant.p, plant.yaw))
        with patch.object(nav.time, 'monotonic', side_effect=lambda: plant.now), \
             patch.object(nav.time, 'sleep', side_effect=plant.sleep):
            owner._sequence({})
        return goals

    def test_budgets_come_from_the_task_and_frames_wait_for_rest(self):
        with tempfile.TemporaryDirectory() as folder:
            task = F.load_task(TASK)
            task['budget'] = {'max_actions': 7, 'max_decisions': 8, 'max_commanded_distance_m': 40.,
                              'navigation_timeout_s': 300.}
            owner = self.navigation(folder, None, task)
            self.assertEqual([owner.config[key] for key in ('max_executed_actions', 'max_decisions',
                                                            'max_commanded_distance_m', 'navigation_timeout_s')],
                             [7, 8, 40., 300.])
            self.assertTrue(owner.model_used)
            self.assertFalse(owner._capture_due({'decision': {'action_id': 9}}, state(), .1, .1))
            self.assertIsNone(owner._instruction({'current_action': {'action_id': 1}}))   # Verbatim instruction.

    def test_climbs_and_descents_fly_as_vertical_lines_and_turns_take_their_own_rates(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = self.navigation(folder, [4, 2, 5, 1, 0], turn_rates={1: 7.})
            goals = self.fly(owner)
            self.assertEqual(owner.result['stop_reason'], 'scripted_sequence_completed')
            self.assertEqual([goal['kind'] for goal in goals], ['line', 'yaw', 'line', 'line'])
            np.testing.assert_allclose([goals[0]['origin_m'], goals[0]['position_m']], [[0., 0., 45.], [0., 0., 48.]])
            # A descent starts on the approved endpoint before it, not on the pose measured there.
            np.testing.assert_allclose([goals[2]['origin_m'], goals[2]['position_m']], [[0., 0., 48.], [0., 0., 45.]])
            self.assertEqual([goal['yaw_rate_deg_s'] for goal in goals], [4.5, 7., 4.5, 4.5])
            self.assertEqual(owner.result['turn_rates_deg_s'], {'1': 7.})
            self.assertEqual(len(owner.result['actions']), 4)

    def test_forward_lead_frames_come_early_enough_to_chain_and_turn_frames_where_trained(self):
        with tempfile.TemporaryDirectory() as folder:
            task = F.load_task(TASK)
            _, profile = F.execution_profile(policy=F.FORWARD_LEAD_POLICY)
            self.assertEqual(profile['max_capture_displacement_m'], 3.6)
            config, execution = F.flight_settings(task, profile, F.FORWARD_LEAD_POLICY)
            owner = F.ScenarioNavigation(None, config, execution, folder, task=task)
            owner.latencies = [1.6, 1.7]   # Lead 2.2 s: 2.2 m before the 0.625 m brake at 1 m/s.
            due = lambda action, remaining: owner._capture_due({'decision': {'action_id': action}}, state(), remaining, 0.)
            self.assertFalse(due(9, 2.9)); self.assertTrue(due(9, 2.8))
            self.assertFalse(due(2, math.radians(3.5))); self.assertTrue(due(2, math.radians(2.9)))
            self.assertFalse(due(5, 0.))
            self.assertEqual(owner.result['task_observation_policy'], F.FORWARD_LEAD_POLICY)

    def test_an_action_out_of_the_altitude_band_ends_the_flight_before_any_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = self.navigation(folder, [5, 5, 0])   # 45 m -> 42 m -> 39 m: the second is below 41.5 m.
            with self.assertRaisesRegex(RuntimeError, 'altitude band'):
                goals = []
                plant = Plant(goals); owner.bridge = plant
                owner.observe = lambda: observation(state(plant.p, plant.yaw))
                with patch.object(nav.time, 'monotonic', side_effect=lambda: plant.now), \
                     patch.object(nav.time, 'sleep', side_effect=plant.sleep):
                    owner._sequence({})
            self.assertEqual(len(goals), 1)

    def test_an_episode_flies_its_band_at_45_m(self):
        task = {**F.load_task(TASK), 'setup_height_m': 45., 'altitude_floor_m': 41.5, 'altitude_ceiling_m': 54.5}
        with tempfile.TemporaryDirectory() as folder:
            owner = self.navigation(folder, [9, 4, 5, 2, 0], task=task)
            goals = []
            plant = Plant(goals); plant.p = np.array([0., 0., 45.]); owner.bridge = plant
            owner.observe = lambda: observation(state(plant.p, plant.yaw))
            with patch.object(nav.time, 'monotonic', side_effect=lambda: plant.now), \
                 patch.object(nav.time, 'sleep', side_effect=plant.sleep):
                owner._sequence({})
        self.assertEqual([round(g['position_m'][2]) for g in goals], [45, 48, 45, 45])

    def test_a_stop_lands_unless_the_task_finishes_in_hover(self):
        land, hover = {'finish': 'land'}, {'finish': 'hover'}
        self.assertEqual(F.after_cleanup_hover({}, stopped=True, collided=False), 'land')
        self.assertEqual(F.after_cleanup_hover(land, stopped=True, collided=False), 'land')
        self.assertEqual(F.after_cleanup_hover(hover, stopped=True, collided=False), F.HOVER_FINISH)
        for task, stopped, collided in ((hover, False, False), (land, True, True), (land, False, False)):
            self.assertNotIn(F.after_cleanup_hover(task, stopped=stopped, collided=collided), ('land', F.HOVER_FINISH))

    def test_a_hover_finish_passes_without_a_landing_and_a_failed_landing_does_not(self):
        good = {'navigation_passed': True, 'lifecycle_passed': True}
        self.assertTrue(F.flight_passed({**good, 'landing': {'passed': False, 'reason': F.HOVER_FINISH}}))
        self.assertTrue(F.flight_passed({**good, 'landing': {'passed': True}}))
        self.assertFalse(F.flight_passed({**good, 'landing': {'passed': False, 'reason': 'No STOP ended the navigation'}}))
        self.assertFalse(F.flight_passed({**good, 'lifecycle_passed': False,
                                          'landing': {'passed': False, 'reason': F.HOVER_FINISH}}))


    def test_without_a_task_band_the_navigation_keeps_the_12_m_ceiling(self):
        self.assertEqual(nav.Navigation.altitude_band_m, (.8, 12.))

    def test_a_lateral_action_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = self.navigation(folder, [6, 0])
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                self.fly(owner)


class ActionStartTests(unittest.TestCase):
    def test_frames_come_once_as_each_action_starts_and_name_the_action_in_flight(self):
        with tempfile.TemporaryDirectory() as folder:
            task = F.load_task(TASK)
            _, profile = F.execution_profile(policy=F.ACTION_START_POLICY)
            self.assertEqual((profile['max_capture_displacement_m'], profile['max_image_age_s']), (10., 16.))
            config, execution = F.flight_settings(task, profile, F.ACTION_START_POLICY)
            owner = F.ScenarioNavigation(None, config, execution, folder, task=task)
            current = {'decision': {'action_id': 9}}
            self.assertTrue(owner._capture_due(current, state(), 9., 9.))
            self.assertFalse(owner._capture_due(current, state(), 4., 4.))
            self.assertEqual(owner._instruction({'current_action': {'action_id': 5}}),
                             task['instruction'] + ' Current action: descend 3 m.')
            self.assertTrue(owner._instruction(None).endswith('Current action: none.'))
            self.assertTrue(owner._instruction({'stationary': True, 'current_action': {'action_id': 2}})
                            .endswith('Current action: none.'))

    def test_the_public_weights_decode_with_the_statistics_the_official_eval_uses(self):
        reference = Path(__file__).resolve().parents[1]/'third_party/openfly_reference'
        self.assertIn('unnorm_key="vlnv1"', next(reference.glob('*/train/eval.py')).read_text())
        self.assertEqual(F.model_unnorm_key(None), 'vlnv1')
        self.assertEqual(F.model_unnorm_key({'unnorm_key': 'vlnv11'}), 'vlnv11')   # An adapter: as it was trained.

    def test_an_adapter_flies_only_its_trained_policy_and_the_public_weights_fly_either(self):
        for policy in (F.OBSERVATION_POLICY, F.ACTION_START_POLICY):
            F.check_observation_policy(policy, None)   # Public weights: the stop-go and continuous arms of one test set.
        F.check_observation_policy(F.ACTION_START_POLICY, {'task_observation_policy': F.ACTION_START_POLICY})
        F.check_observation_policy(F.OBSERVATION_POLICY, {'task_observation_policy': F.OBSERVATION_POLICY})
        F.check_observation_policy(F.OBSERVATION_POLICY, {})   # Adapters from before the field existed.
        for policy, metadata in ((F.OBSERVATION_POLICY, {'task_observation_policy': F.ACTION_START_POLICY}),
                                 (F.ACTION_START_POLICY, {'task_observation_policy': F.OBSERVATION_POLICY}),
                                 (F.ACTION_START_POLICY, {})):
            with self.subTest(policy=policy, metadata=metadata), self.assertRaisesRegex(ValueError, 'do not go together'):
                F.check_observation_policy(policy, metadata)


class TeacherEncodingTests(unittest.TestCase):
    def test_teacher_actions_survive_the_official_decoder_with_vertical_statistics(self):
        from uav_nav.teacher import encode_action
        config = F.ROOT/'models/openfly-agent-7b/21dcce235f1f2d40fc23c76998051abc5434cc99/config.json'
        if not config.is_file():
            self.skipTest('Public model config is not on this machine')
        for action in (0, 1, 2, 3, 4, 5, 8, 9):
            self.assertEqual(encode_action(action, config)['action_id'], action)


class DatasetTests(unittest.TestCase):
    def test_rows_take_the_teacher_label_and_the_instruction_the_flight_sent(self):
        from uav_nav import scenario_dataset as D
        from uav_nav.teacher import TEACHER_PROTOCOL
        task = F.load_task(TASK)
        with tempfile.TemporaryDirectory() as folder:
            runs = []
            for name, success in (('collect-a', True), ('collect-b', False)):
                run = Path(folder)/name; (run/'flight').mkdir(parents=True); runs.append(run)
                (run/'model_ready.json').write_text(json.dumps({'teacher_protocol': TEACHER_PROTOCOL}))
                (run/'metrics.json').write_text(json.dumps({'success': success}))
                decisions, log = [], []
                for index, (in_flight, label, executed) in enumerate(((None, 9, 9), (9, 9, 2), (2, 3, 3))):
                    images = [f'/f/{name}/{index}/{k}.png' for k in range(3)]
                    text = F.decision_instruction(task['instruction'], in_flight)
                    decisions.append({'index': index, 'ipc_request_id': f'physical_{index:02d}_attempt_000',
                                      'images': images, 'instruction': text})
                    log.append({'request_id': f'physical_{index:02d}_attempt_000', 'images': images, 'instruction': text,
                                'label_action_id': label, 'executed_action_id': executed, 'in_flight_action_id': in_flight})
                (run/'flight/summary.json').write_text(json.dumps({'observation_policy': 'action_start_v1',
                                                                    'navigation': {'decisions': decisions}}))
                (run/'teacher_decisions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in log))
            report = D.build_dataset(runs[:1], Path(folder)/'rows.json', task, validation_runs=runs[1:])
            rows = json.loads((Path(folder)/'rows.json').read_text())
            self.assertEqual((report['rows'], report['skipped_incomplete_flights']), (3, ['collect-b']))
            self.assertEqual([r['action_id'] for r in rows], [9, 9, 3])   # Labels, never the wrong action flown.
            self.assertTrue(rows[1]['instruction'].endswith('Current action: forward 9 m.'))
            self.assertEqual({r['split'] for r in rows}, {'train'})

    def test_rows_of_several_scenarios_take_each_scenario_task_and_teacher(self):
        from uav_nav import scenario_dataset as D
        from uav_nav.teacher import TEACHER_PROTOCOL
        tasks = {name: {**F.load_task(TASK), 'scenario_id': name, 'instruction': f'Fly to {name}.'} for name in ('a', 'b')}
        teachers = {'a': type('Teacher', (), {'label': lambda self, pose: 8})(),
                    'b': type('Teacher', (), {'label': lambda self, pose: 1})()}
        with tempfile.TemporaryDirectory() as folder:
            runs = []
            for name in ('a', 'b'):
                run = Path(folder)/name/'collect-1'; (run/'flight').mkdir(parents=True); runs.append(run)
                (run/'model_ready.json').write_text(json.dumps({'teacher_protocol': TEACHER_PROTOCOL}))
                (run/'metrics.json').write_text(json.dumps({'success': True}))
                text = F.decision_instruction(tasks[name]['instruction'], None)
                images = [f'/f/{name}/{k}.png' for k in range(3)]
                (run/'flight/summary.json').write_text(json.dumps({'observation_policy': 'action_start_v1', 'navigation': {
                    'decisions': [{'index': 0, 'ipc_request_id': 'physical_00_attempt_000', 'images': images,
                                   'instruction': text}]}}))
                (run/'teacher_decisions.jsonl').write_text(json.dumps({
                    'request_id': 'physical_00_attempt_000', 'images': images, 'instruction': text, 'label_action_id': 9,
                    'executed_action_id': 9, 'in_flight_action_id': None, 'action_start_pose_carla': [0, 0, 45, 0]})+'\n')
            report = D.build_dataset(runs, Path(folder)/'rows.json', tasks, teacher_now=teachers)
            rows = json.loads((Path(folder)/'rows.json').read_text())
        self.assertEqual(report['rows'], 2)
        self.assertEqual([(r['task'], r['action_id']) for r in rows], [('a', 8), ('b', 1)])
        self.assertEqual([r['instruction'] for r in rows], ['Fly to a. Current action: none.', 'Fly to b. Current action: none.'])

    @staticmethod
    def one_decision_run(folder, scenario, name, metrics, instruction):
        from uav_nav.teacher import TEACHER_PROTOCOL
        run = Path(folder)/scenario/name; (run/'flight').mkdir(parents=True)
        (run/'model_ready.json').write_text(json.dumps({'teacher_protocol': TEACHER_PROTOCOL}))
        (run/'metrics.json').write_text(json.dumps(metrics))
        text = F.decision_instruction(instruction, None)
        images = [f'/f/{scenario}/{name}/{k}.png' for k in range(3)]
        (run/'flight/summary.json').write_text(json.dumps({'observation_policy': 'action_start_v1', 'navigation': {
            'decisions': [{'index': 0, 'ipc_request_id': 'physical_00_attempt_000', 'images': images, 'instruction': text}]}}))
        (run/'teacher_decisions.jsonl').write_text(json.dumps({
            'request_id': 'physical_00_attempt_000', 'images': images, 'instruction': text, 'label_action_id': 9,
            'executed_action_id': 9, 'model_proposal_action_id': 9, 'in_flight_action_id': None,
            'action_start_pose_carla': [0, 0, 45, 0]})+'\n')
        return run

    def test_a_run_of_a_scenario_without_its_task_or_teacher_is_named(self):
        from uav_nav import scenario_dataset as D
        tasks = {name: {**F.load_task(TASK), 'scenario_id': name, 'instruction': f'Fly to {name}.'} for name in ('a', 'b')}
        teacher = type('Teacher', (), {'label': lambda self, pose: 8})()
        with tempfile.TemporaryDirectory() as folder:
            runs = [self.one_decision_run(folder, name, 'collect-1', {'success': True}, tasks[name]['instruction'])
                    for name in ('a', 'b')]
            for given, teachers in (({'a': tasks['a']}, None), (tasks, {'a': teacher})):
                with self.subTest(tasks=sorted(given), teachers=teachers), \
                        self.assertRaisesRegex(ValueError, r'b/collect-1'):
                    D.build_dataset(runs, Path(folder)/'rows.json', given, teacher_now=teachers)

    def test_a_dagger_flight_gives_teacher_rows_unless_it_collided(self):
        from uav_nav import scenario_dataset as D
        task = {**F.load_task(TASK), 'scenario_id': 'a', 'instruction': 'Fly to a.'}
        teacher = type('Teacher', (), {'label': lambda self, pose: 3})()
        with tempfile.TemporaryDirectory() as folder:
            budget = self.one_decision_run(folder, 'a', 'collect-budget', {'success': False, 'collision': None}, 'Fly to a.')
            crash = self.one_decision_run(folder, 'a', 'collect-crash', {'success': False, 'collision': {'object': 'x'}},
                                          'Fly to a.')
            report = D.build_dataset([budget, crash], Path(folder)/'rows.json', {'a': task},
                                     incomplete_runs=[budget, crash], teacher_now={'a': teacher})
            rows = json.loads((Path(folder)/'rows.json').read_text())
        self.assertEqual(report['skipped_incomplete_flights'], ['collect-crash'])
        self.assertEqual([(r['episode'], r['action_id']) for r in rows], [('collect-budget', 3)])

    def test_runs_of_several_scenarios_with_a_single_teacher_are_refused(self):
        from uav_nav import scenario_dataset as D
        tasks = {name: {**F.load_task(TASK), 'scenario_id': name, 'instruction': f'Fly to {name}.'} for name in ('a', 'b')}
        teacher = type('Teacher', (), {'label': lambda self, pose: 8})()
        with tempfile.TemporaryDirectory() as folder:
            runs = [self.one_decision_run(folder, name, 'collect-1', {'success': True}, tasks[name]['instruction'])
                    for name in ('a', 'b')]
            with self.assertRaisesRegex(ValueError, 'one teacher per scenario'):
                D.build_dataset(runs, Path(folder)/'rows.json', tasks, teacher_now=teacher)

    def test_a_flight_of_a_reserved_or_unrecorded_seed_gives_no_rows_but_an_error(self):
        from uav_nav import scenario_dataset as D
        task = {**F.load_task(TASK), 'scenario_id': 'a', 'instruction': 'Fly to a.'}
        with tempfile.TemporaryDirectory() as folder:
            kept = self.one_decision_run(folder, 'a', 'collect-kept', {'success': True}, 'Fly to a.')
            (kept/'run_manifest.json').write_text(json.dumps({'teacher': {'seed': 102}}))
            report = D.build_dataset([kept], Path(folder)/'rows.json', {'a': task}, reserved_seeds={811, 812})
            self.assertEqual(report['rows'], 1)
            held = self.one_decision_run(folder, 'a', 'collect-held', {'success': True}, 'Fly to a.')
            for manifest, pattern in (({'teacher': {'seed': 811}}, r'a/collect-held.*811'), ({'teacher': None}, r'a/collect-held')):
                (held/'run_manifest.json').write_text(json.dumps(manifest))
                with self.subTest(manifest=manifest), self.assertRaisesRegex(ValueError, pattern):
                    D.build_dataset([kept], Path(folder)/'rows.json', {'a': task}, validation_runs=[held],
                                    reserved_seeds={811, 812})

    def test_collection_flights_are_sorted_into_teacher_and_dagger_flights(self):
        from uav_nav import scenario_dataset as D
        with tempfile.TemporaryDirectory() as folder:
            made = {}
            for name, seed, follow, metrics in (('collect-1', 103, None, {'success': True}),
                                                ('collect-2', 102, None, {'success': True}),
                                                ('collect-3', 111, 'outputs/x/train-v1/epoch-3', {'success': False}),
                                                ('collect-4', 104, None, None)):
                run = Path(folder)/'a'/name; run.mkdir(parents=True); made[name] = run
                (run/'run_manifest.json').write_text(json.dumps({'teacher': {'seed': seed, 'follow_model': follow}}))
                if metrics is not None:
                    (run/'metrics.json').write_text(json.dumps(metrics))
            (Path(folder)/'a'/'flight-1').mkdir()   # A model flight, never a collection.
            found = D.select_runs([Path(folder)/'a'], validation_scenarios=set())
        self.assertEqual(found['runs'], [made['collect-1'], made['collect-2'], made['collect-3']])
        self.assertEqual(found['validation_runs'], [])
        self.assertEqual(found['incomplete_runs'], [made['collect-3']])
        self.assertEqual([(f['run'], f['seed'], f['kind']) for f in found['flights']],
                         [('a/collect-1', 103, 'teacher'), ('a/collect-2', 102, 'teacher'), ('a/collect-3', 111, 'dagger'),
                          ('a/collect-4', 104, 'no metrics')])

    def test_validation_flights_are_those_of_validation_episodes(self):
        from uav_nav import scenario_dataset as D
        with tempfile.TemporaryDirectory() as folder:
            made = {}
            for scenario, seed in (('ep-a', 1002), ('ep-b', 1003), ('ep-b', 1102)):
                run = Path(folder)/scenario/f'collect-{seed}'; run.mkdir(parents=True); made[seed] = run
                (run/'run_manifest.json').write_text(json.dumps({'teacher': {'seed': seed, 'follow_model': None}}))
                (run/'metrics.json').write_text(json.dumps({'success': True}))
            found = D.select_runs([Path(folder)/'ep-a', Path(folder)/'ep-b'], validation_scenarios={'ep-b'})
        self.assertEqual(found['runs'], [made[1002]])
        self.assertEqual(found['validation_runs'], [made[1003], made[1102]])


    def test_an_adapter_of_several_scenarios_names_each_with_its_instruction(self):
        from uav_nav import scenario_dataset as D
        one = F.load_task(TASK)
        self.assertEqual(D.scenario_fields([one]), {'scenario_id': TASK, 'instruction': one['instruction']})
        two = {**one, 'scenario_id': 'other', 'instruction': 'Fly to the tower.'}
        self.assertEqual(D.scenario_fields([one, two]), {'scenario_id': f'{TASK}+other', 'instruction': one['instruction'],
                                                         'scenarios': {TASK: one['instruction'], 'other': 'Fly to the tower.'}})

    @unittest.skipUnless(__import__('importlib').util.find_spec('torch'), 'needs the model environment')
    def test_the_runtime_accepts_a_scenario_adapter_only_with_its_contract(self):
        from uav_nav.action_protocol import execution_spec
        from uav_nav.openfly_lora import metadata_scenario_contract
        meta = {'teacher_protocol': 'scenario_route_teacher_v1', 'format': 'openfly_language_lora_v2',
                'base_revision': '21dcce235f1f2d40fc23c76998051abc5434cc99', 'target_scope': 'language_all_linear',
                'rank': 8, 'alpha': 16, 'history_frames': 3, 'input_protocol': 'published_hf', 'unnorm_key': 'vlnv11',
                'execution_protocol': 'official_step_v1', 'action_execution_spec': execution_spec('official_step_v1'),
                'precision_requested': 'nf4', 'vision_device': 'cpu', 'task_observation_policy': 'action_start_v1',
                'label_application_protocol': 'approved_action_endpoint_v1', 'smoke_only': False,
                'qualification_allowed': False, 'navigation_validated': False, 'scenario_id': TASK,
                'prompt_protocol': 'eval_raw', 'image_channel_order': 'bgr_as_rgb', 'vision_history_pooling': 'cls',
                'image_normalization_protocol': 'persisted_hf_v1', 'decoding_protocol': 'official_eval_v1'}
        self.assertIsNotNone(metadata_scenario_contract(meta))
        self.assertIsNotNone(metadata_scenario_contract({**meta, 'scenario_id': f'{TASK}+other',
                                                         'scenarios': {TASK: 'a', 'other': 'b'}}))
        for change in ({'unnorm_key': 'vlnv1'}, {'task_observation_policy': 'stop_then_infer_v1'}, {'scenario_id': ''}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                metadata_scenario_contract({**meta, **change})


class MetricsTests(unittest.TestCase):
    REGIONS = [[[35., 60.], [125., 128.]], [[35., 60.], [143., 146.]]]


    def test_frames_lengths_and_spreads(self):
        self.assertEqual(M.to_carla([1., 2., -6.], [10., 20., .5], [-100., 50., 30.]), [-89., 72., 35.5])
        self.assertAlmostEqual(M.path_length([[0, 0, 0], [3, 4, 0], [3, 4, 2]]), 7.)
        self.assertEqual(M.path_length([[1, 2, 3]]), 0.)
        values = M.spread([1., 2., 3., 4.])
        self.assertEqual((values['count'], values['median'], values['max']), (4, 2.5, 4.))
        self.assertAlmostEqual(values['p95'], 3.85)
        self.assertEqual(M.spread([])['median'], None)

    def flight(self, folder, *, stop='model_explicit_stop', collision=None, end=(47., 126.)):
        """A flight that flies the reference corners by teleport; only the records' shapes matter."""
        task = F.load_task(TASK)
        origin = np.asarray(task['origin_carla_m'])
        local = lambda carla: [carla[0]-origin[0], carla[1]-origin[1], origin[2]-carla[2]]   # Offset 0.
        corners = task['reference_path']['carla_m'][:-1]+[[end[0], end[1], 3.1]]
        rows = [{'monotonic_s': 10.+i, 'phase': M.NAVIGATION_PHASE,
                 'vehicle_pose': {'position': dict(zip(('x_val', 'y_val', 'z_val'), local(p)))}}
                for i, p in enumerate(corners)]
        (Path(folder)/'telemetry.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        decisions = [{'index': i, 'action_id': a, 'executed': a != 0, 'capture_ended_monotonic_s': 10.+i,
                      'capture_body_pose': {'position': dict(zip(('x_val', 'y_val', 'z_val'), local(corners[i])))},
                      'inference_s': .5+.1*i, 'request_began_monotonic_s': 9.+i, 'result_ready_monotonic_s': 10.+i}
                     for i, a in enumerate([9, 9, 5, 9, 0])]
        navigation = {'stop_reason': stop, 'decisions': decisions, 'actions': [],
                      'initial_hover': {'ended_monotonic_s': 9.5},
                      'terminal_state': {'monotonic_s': 14., 'actual_ned_m': local(corners[-1])}}
        summary = {'global_minus_local_ned_m': [0., 0., 0.], 'navigation': navigation, 'collision': collision,
                   'start_check': {'actual_drone_carla_m': [-47.9, 87., .2]}, 'errors': [],
                   'landing': {'landing_performed': True, 'passed': True, 'ground_position_ned_m': local([end[0], end[1], .2])}}
        (Path(folder)/'summary.json').write_text(json.dumps(summary))
        return task


    def test_continuity_counts_same_direction_boundaries_crossed_in_motion(self):
        rows = [{'action_id': a, 'completion': c, 'boundary_speed_m_s': v} for a, c, v in
                ((9, 'handoff', 1.), (9, 'stopped', 0.), (1, 'stopped', 0.), (2, 'handoff', 0.), (2, 'stopped', 0.), (5, 'stopped', 0.))]
        value = M.continuity(rows)
        self.assertEqual((value['same_direction_boundaries'], value['handed_over_in_motion']), (3, 2))
        self.assertEqual((value['forward_boundaries'], value['forward_handed_over_in_motion']), (2, 1))
        self.assertEqual(value['forward_boundary_speed_m_s'], [1., 0.])

    def test_the_batch_pools_decisions_and_counts_flights(self):
        flights = [{'success': True, 'model_explicit_stop': True, 'collision': False, 'navigation_error_m': 0.,
                    'path_efficiency': .9, 'spl': .9, 'landing': {'passed': True},
                    'per_decision': [{'inference_s': 1., 'capture_to_ready_s': 2.}]},
                   {'success': False, 'model_explicit_stop': False, 'collision': True, 'navigation_error_m': 10.,
                    'path_efficiency': None, 'spl': 0., 'landing': {'passed': False},
                    'per_decision': [{'inference_s': 3., 'capture_to_ready_s': 4.}], 'failure_reason': 'collision'}]
        report = M.batch_summary(flights)
        self.assertEqual((report['success'], report['collision_rate'], report['landing_passed']), (1, .5, 1))
        self.assertEqual(report['navigation_error_m']['mean'], 5.)
        self.assertEqual(report['path_efficiency']['mean'], .9)
        self.assertEqual(report['spl']['mean'], .45)
        self.assertEqual((report['model_inference_s']['count'], report['model_inference_s']['median']), (2, 2.))


if __name__ == '__main__':
    unittest.main()

"""The Exp04 test set: jobs, intervals and per-arm reports. No simulator."""
import json
from pathlib import Path
import shlex
import tempfile
import unittest

from uav_nav import scenario_eval as E

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT/'experiments/exp04-official-episodes/eval-test-v1.json'


def flight(label, *, success=False, oracle=False, followed=False, stop=False, collision=False, error=50., spl=0.):
    return {'label': label, 'success': success, 'model_explicit_stop': stop, 'collision': collision,
            'navigation_error_m': error, 'spl': spl, 'route': {'oracle_success': oracle, 'route_followed': followed}}


def write_batch(arm, label, entry, **state):
    """An episode's summary.json as scripts/scenario.py batch writes it, one flight."""
    folder = Path(arm)/label; folder.mkdir(parents=True)
    (folder/'summary.json').write_text(json.dumps({
        'scenario_id': f'town10hd-ep-{label}', 'adapter': None, 'observation_policy': 'stop_then_infer_v1',
        'start_jitter_from': None, 'git_commit': 'c1', 'git_status': '', **state, 'flights': [{'number': 1, **entry}]}))


class EvalSetTests(unittest.TestCase):
    def setUp(self):
        self.test = E.load_eval_set(TEST)
        self.ids = [e['id'] for e in json.loads(TEST.read_text())['episodes']]

    def test_the_test_set_gives_one_job_per_episode_in_its_order(self):
        jobs = E.eval_jobs(self.test, output='O', policy='action_start_v1', adapter='A')
        self.assertEqual([label for label, _ in jobs], self.ids)
        self.assertEqual(len(jobs), 100)
        command = shlex.split(dict(jobs)[self.ids[0]])
        for part in (['--scenario', 'town10hd-ep-'+self.ids[0]], ['--flights', '1'], ['--adapter', 'A'],
                     ['--observation-policy', 'action_start_v1'], ['--output', 'O/'+self.ids[0]]):
            with self.subTest(part=part):
                self.assertIn(part, [command[i:i+2] for i in range(len(command))])
        self.assertEqual(command[:3], ['bash', 'scripts/scenario.sh', 'batch'])
        self.assertFalse(any('--start-jitter-from' in c for _, c in jobs))

    def test_the_public_weights_fly_without_an_adapter(self):
        jobs = E.eval_jobs(self.test, output='O', policy='stop_then_infer_v1')
        self.assertEqual(len(jobs), 100)
        self.assertFalse(any('--adapter' in command for _, command in jobs))
        self.assertTrue(all('--observation-policy stop_then_infer_v1' in command for _, command in jobs))

    def test_a_set_of_another_schema_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'set.json'; path.write_text(json.dumps({**json.loads(TEST.read_text()), 'schema': 'other'}))
            with self.assertRaises(ValueError):
                E.load_eval_set(path)


def episode_set(folder, ids=('a-035', 'ab-045', 'b-055'), repeat=False):
    """A three-episode Exp04-style test set in folder."""
    episodes = [{'id': i, 'scenario': f'town10hd-ep-{i}', 'groups': {'legs': str(len(i.split('-')[0])), 'novel': 'no'}}
                for i in ids]
    if repeat:
        episodes.append(episodes[0])
    path = Path(folder)/'set.json'
    path.write_text(json.dumps({'schema': 'exp04_eval_set_v1', 'id': 'eval-test-x', 'flights_per_model': len(episodes),
                                'episodes': episodes, 'success': 's', 'rules': ['r']}))
    return path


class EpisodeSetTests(unittest.TestCase):
    def test_an_episode_set_gives_one_job_per_episode_without_jitter(self):
        with tempfile.TemporaryDirectory() as folder:
            episodes = E.load_eval_set(episode_set(folder))
        jobs = E.eval_jobs(episodes, output='O', policy='stop_then_infer_v1')
        self.assertEqual([label for label, _ in jobs], ['a-035', 'ab-045', 'b-055'])
        command = shlex.split(dict(jobs)['ab-045'])
        self.assertIn(['--scenario', 'town10hd-ep-ab-045'], [command[i:i+2] for i in range(len(command))])
        self.assertIn(['--output', 'O/ab-045'], [command[i:i+2] for i in range(len(command))])
        self.assertFalse(any('--start-jitter-from' in c or '--adapter' in c for _, c in jobs))

    def test_episode_groups_are_counted_apart(self):
        with tempfile.TemporaryDirectory() as folder:
            episodes = E.load_eval_set(episode_set(folder))
        report = E.arm_report(episodes, [flight('a-035', success=True), flight('ab-045'), flight('b-055', success=True)])
        self.assertEqual((report['groups']['legs']['1']['success']['count'], report['groups']['legs']['1']['flights']), (2, 2))
        self.assertEqual(report['groups']['legs']['2']['flights'], 1)
        self.assertEqual(report['groups']['novel']['no']['success']['count'], 2)
        self.assertTrue(report['complete'])

    def test_a_repeated_episode_id_is_refused(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            E.load_eval_set(episode_set(folder, repeat=True))

    def test_an_unfinished_episode_arm_is_marked_in_every_table(self):
        cli = CommandTests.cli(None)
        with tempfile.TemporaryDirectory() as folder:
            path = episode_set(folder)
            arm = Path(folder)/'short'; arm.mkdir()
            (arm/'plan.json').write_text(json.dumps({
                'arm': 'short', 'model': 'public OpenFly weights, no adapter', 'observation_policy': 'stop_then_infer_v1',
                'git_commit': 'c1', 'eval_set': {'path': str(path), 'sha256': 'x'}}))
            folder_of = arm/'a-035'; folder_of.mkdir()
            (folder_of/'summary.json').write_text(json.dumps({
                'scenario_id': 'town10hd-ep-a-035', 'adapter': None, 'observation_policy': 'stop_then_infer_v1',
                'start_jitter_from': None, 'git_commit': 'c1', 'git_status': '', 'flights': [{'number': 1, **flight('a-035')}]}))
            out = Path(folder)/'out'
            cli.report(cli.parser().parse_args(['report', '--eval-set', str(path), '--arm', str(arm), '--output', str(out)]))
            text = (out/'compare.md').read_text()
            checks = json.loads((out/'compare.json').read_text())['checks']
        rows = [line for line in text.splitlines() if line.startswith('| short')]
        self.assertEqual(len(rows), 5)   # Main, legs, novel, speed, outcomes.
        self.assertTrue(all('未完成' in line for line in rows), rows)
        self.assertFalse([c for c in checks if 'scenario_id' in c or 'start_jitter' in c], checks)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.seen = E.load_eval_set(TEST)
        self.labels = [start['label'] for start in E.eval_starts(self.seen)]

    def test_wilson_interval(self):
        for (k, n), expected in (((0, 30), (0., .114)), ((20, 30), (.488, .808))):
            with self.subTest(k=k, n=n):
                for got, want in zip(E.wilson(k, n), expected):
                    self.assertAlmostEqual(got, want, delta=.001)
        with self.assertRaises(ValueError):
            E.wilson(0, 0)

    def test_an_arm_that_stopped_early_is_incomplete(self):
        report = E.arm_report(self.seen, [flight(label) for label in self.labels[:10]])
        self.assertEqual((report['planned'], report['flown'], report['complete']), (100, 10, False))
        self.assertEqual(report['all']['flights'], 10)
        self.assertTrue(E.arm_report(self.seen, [flight(label) for label in self.labels])['complete'])

    def test_flights_are_read_from_each_starts_batch_summary_in_set_order(self):
        with tempfile.TemporaryDirectory() as folder:
            arm = Path(folder)
            first, second, third = self.labels[:3]
            write_batch(arm, second, {'success': False, 'failure_reason': 'no metrics (exit 1)'})
            write_batch(arm, first, flight('ignored', success=True))
            (arm/third).mkdir()   # Started but halted before any flight: no summary.json.
            flights = E.read_flights(arm, self.seen)
        self.assertEqual([(f['label'], f['success']) for f in flights], [(first, True), (second, False)])
        self.assertEqual(flights[1]['failure_reason'], 'no metrics (exit 1)')
        self.assertEqual(flights[0]['batch']['scenario_id'], 'town10hd-ep-'+first)
        report = E.arm_report(self.seen, flights)
        self.assertEqual((report['all']['success']['count'], report['all']['flights'], report['complete']), (1, 2, False))

    def test_a_flight_that_does_not_match_its_plan_is_named(self):
        plan = {'model': 'public OpenFly weights, no adapter', 'observation_policy': 'stop_then_infer_v1', 'git_commit': 'c1'}
        good = lambda start: {**flight(start['label']), 'batch': {
            'scenario_id': start['scenario'], 'adapter': None, 'observation_policy': 'stop_then_infer_v1',
            'start_jitter_from': None, 'git_commit': 'c1', 'git_status': ''}}
        flights = [good(s) for s in E.eval_starts(self.seen)]
        self.assertEqual(E.check_arm(plan, self.seen, flights, ROOT), [])
        changes = {'scenario_id': 'town10hd-ep-'+self.labels[0], 'start_jitter_from': 812, 'adapter': '/x/train-v3/epoch-3',
                   'observation_policy': 'action_start_v1', 'git_commit': 'c2', 'git_status': ' M src/x.py'}
        for key, value in changes.items():
            broken = [dict(f, batch=dict(f['batch'])) for f in flights]
            broken[6]['batch'][key] = value
            with self.subTest(key=key):
                problems = E.check_arm(plan, self.seen, broken, ROOT)
                self.assertEqual(len(problems), 1)
                self.assertIn(self.labels[6], problems[0])
        adapter = {**plan, 'model': {'path': 'outputs/a/epoch-3'}, 'observation_policy': 'action_start_v1'}
        fitted = [dict(f, batch={**f['batch'], 'adapter': str(ROOT/'outputs/a/epoch-3'), 'observation_policy': 'action_start_v1'})
                  for f in flights]
        self.assertEqual(E.check_arm(adapter, self.seen, fitted, ROOT), [])

    def test_the_navigation_time_median_is_the_median(self):
        flights = [{**flight(label), 'navigation_time_s': t} for label, t in zip(self.labels, (1., 2., 3., 10.))]
        self.assertEqual(E.arm_report(self.seen, flights)['all']['navigation_time_s_median'], 2.5)

    def test_speed_counts_flights_of_five_actions_and_every_boundary(self):
        def moving(label, actions, seconds, metres, same, handed):
            return {**flight(label), 'actions_executed': actions, 'navigation_time_s': seconds, 'path_length_m': metres,
                    'continuity': {'same_direction_boundaries': same, 'handed_over_in_motion': handed,
                                   'forward_boundaries': same, 'forward_handed_over_in_motion': handed}}
        flights = [moving(self.labels[0], 10, 100., 80., 6, 6), moving(self.labels[1], 20, 160., 100., 10, 4),
                   moving(self.labels[2], 2, 90., 9., 1, 0)]
        speed = E.arm_report(self.seen, flights)['speed']
        self.assertEqual(speed['flights_with_5_or_more_actions'], 2)
        self.assertAlmostEqual(speed['s_per_action_median'], 9.)
        self.assertAlmostEqual(speed['path_speed_m_s_median'], (.8+.625)/2)
        self.assertEqual(speed['same_direction_boundaries_in_motion'], [10, 17])
        self.assertEqual(speed['forward_boundaries_in_motion'], [10, 17])

    def test_each_flight_falls_in_one_failure_class(self):
        cases = [(flight('a', success=True), 'success'),
                 ({'label': 'b', 'success': False, 'failure_reason': 'no metrics (exit 1)'}, 'no metrics'),
                 ({**flight('c', collision=True), 'actions_executed': 9}, 'collision'),
                 ({**flight('d'), 'actions_executed': 0}, 'no action flown'),
                 ({**flight('e', followed=True, stop=True), 'actions_executed': 9}, 'route followed, STOP beyond 20 m'),
                 ({**flight('f', followed=True), 'actions_executed': 9}, 'route followed, no STOP'),
                 ({**flight('g', stop=True), 'actions_executed': 9}, 'wrong route, STOP'),
                 ({**flight('h'), 'actions_executed': 9}, 'wrong route, no STOP'),
                 ({**flight('i', followed=None, stop=True), 'actions_executed': 9}, 'STOP beyond 20 m'),
                 ({**flight('j', followed=None), 'actions_executed': 9}, 'no STOP'),
                 ({**flight('k', followed=True), 'actions_executed': 0,
                   'failure_reason': 'program error before the episode ended: camera'}, 'program error')]
        for case, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(E.failure_class(case), expected)
        report = E.arm_report(self.seen, [case for case, _ in cases])
        self.assertEqual(sum(report['failure_classes'].values()), 11)

    def test_route_following_is_a_rate_over_the_flights_it_applies_to(self):
        group = E._group([flight('a', followed=True), flight('b', followed=False), flight('c', followed=None)])
        self.assertEqual((group['route_followed']['count'], group['route_followed']['of']), (1, 2))
        self.assertEqual(group['success']['of'], 3)
        none = E._group([flight('a', followed=None)])
        self.assertEqual((none['route_followed']['count'], none['route_followed']['of']), (0, 0))
        self.assertIsNone(none['route_followed']['wilson95'])


class CommandTests(unittest.TestCase):
    def cli(self):
        import importlib.util
        import sys
        spec = importlib.util.spec_from_file_location('scenario_eval_cli', ROOT/'scripts/scenario_eval.py')
        sys.path.insert(0, str(ROOT/'scripts'))
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        return cli

    def test_an_incomplete_arm_is_marked_in_every_table_and_mixed_commits_are_flagged(self):
        cli, seen = self.cli(), E.load_eval_set(TEST)
        labels = [start['label'] for start in E.eval_starts(seen)]
        with tempfile.TemporaryDirectory() as folder:
            arms = []
            for name, commit, count in (('full', 'c1', 100), ('short', 'c2', 10)):
                arm = Path(folder)/name; arm.mkdir(); arms.append(arm)
                (arm/'plan.json').write_text(json.dumps({
                    'arm': name, 'model': 'public OpenFly weights, no adapter', 'observation_policy': 'stop_then_infer_v1',
                    'git_commit': commit, 'eval_set': {'path': str(TEST), 'sha256': 'same'}}))
                for label in labels[:count]:
                    write_batch(arm, label, {**flight(label), 'actions_executed': 6, 'navigation_time_s': 60.,
                                             'path_length_m': 40.}, git_commit=commit)
            out = Path(folder)/'out'
            cli.report(cli.parser().parse_args(['report', '--eval-set', str(TEST), '--arm', *map(str, arms), '--output', str(out)]))
            text = (out/'compare.md').read_text()
            checks = json.loads((out/'compare.json').read_text())['checks']
        rows = [line for line in text.splitlines() if line.startswith('| short')]
        self.assertGreaterEqual(len(rows), 5)
        self.assertTrue(all('未完成' in line for line in rows), rows)
        self.assertTrue(any('commit' in c for c in checks), checks)

    def test_plan_refuses_an_existing_folder_or_a_changed_tree(self):
        cli = self.cli()
        with tempfile.TemporaryDirectory() as folder:
            args = lambda out: cli.parser().parse_args(['plan', '--eval-set', str(TEST), '--arm', 'a', '--output', str(out),
                                                        '--observation-policy', 'stop_then_infer_v1', '--what', 'w'])
            existing = Path(folder)/'there'; existing.mkdir()
            with self.assertRaisesRegex(SystemExit, 'exists'):
                cli.plan(args(existing))
            cli.git = lambda *a: ' M src/x.py\n' if a[0] == 'status' else 'c1\n'
            with self.assertRaisesRegex(SystemExit, 'changes'):
                cli.plan(args(Path(folder)/'new'))
            self.assertFalse((Path(folder)/'new').exists())

    def test_an_arm_may_be_planned_under_every_observation_policy_a_flight_knows(self):
        import importlib.util
        import sys
        from uav_nav.scenario_flight import OBSERVATION_POLICIES
        spec = importlib.util.spec_from_file_location('scenario_eval_cli', ROOT/'scripts/scenario_eval.py')
        sys.path.insert(0, str(ROOT/'scripts'))
        cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
        for policy in OBSERVATION_POLICIES:
            with self.subTest(policy=policy):
                args = cli.parser().parse_args(['plan', '--eval-set', 'S', '--arm', 'a', '--output', 'O',
                                                '--observation-policy', policy, '--what', 'w'])
                self.assertEqual(args.observation_policy, policy)
        with self.assertRaises(SystemExit):
            cli.parser().parse_args(['plan', '--eval-set', 'S', '--arm', 'a', '--output', 'O',
                                     '--observation-policy', 'other', '--what', 'w'])


if __name__ == '__main__':
    unittest.main()

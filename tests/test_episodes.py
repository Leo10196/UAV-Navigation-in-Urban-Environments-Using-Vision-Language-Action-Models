"""Official-style episodes from the landmark and leg table: geometry, words, splits and scenario files. No simulator."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from uav_nav import episodes as P
from uav_nav import scenario_flight as F
from uav_nav.teacher import STOP, RoofGrid, WaypointTeacher

ROOT = Path(__file__).resolve().parents[1]
LEGS = ROOT/'configs/maps/Town10HD/landmarks.json'
ROOFS = ROOT/'configs/maps/Town10HD/roofs.json'


def flat_roofs(top=0., hole=None):
    """A 300 x 300 m roof grid of one height; hole=(x, y, height) raises one 30 m square."""
    grid = [[top]*101 for _ in range(101)]
    if hole:
        x, y, height = hole
        for i in range(101):
            for j in range(101):
                if abs(-150+3*i-x) <= 15 and abs(-150+3*j-y) <= 15:
                    grid[i][j] = height
    return RoofGrid({'schema': 'roof_grid_v1', 'x0': -150., 'y0': -150., 'step_m': 3., 'top_m': grid})


def table(**legs):
    """A leg table from {id: (from_xy, to_xy, phrase)}; anchors are named after their coordinates."""
    anchors, rows = {}, []
    for leg_id, (a, b, phrase) in legs.items():
        for xy in (a, b):
            anchors[f'{xy[0]}_{xy[1]}'] = {'xy': list(xy), 'phrase': 'the place'}
        rows.append({'id': leg_id, 'from': f'{a[0]}_{a[1]}', 'to': f'{b[0]}_{b[1]}', 'phrase': phrase, 'source': 'test'})
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'legs.json'
        path.write_text(json.dumps({'schema': P.SCHEMA, 'origin_carla_m': [0., 0., 0.], 'anchors': anchors, 'legs': rows}))
        return P.load_legs(path)


def candidate(episode_id, legs, d, start, yaw=0.):
    return {'id': episode_id, 'legs': legs, 'grid': 'train' if d % 10 == 0 else 'test', 'start_xy': list(start),
            'yaw_deg': yaw, 'groups': {'legs': str(len(legs)), 'turn': 'none'}}


class WordsTests(unittest.TestCase):


    def test_instructions_read_like_the_official_ones(self):
        legs = P.load_legs(LEGS)['legs']
        self.assertEqual(P.instruction([legs['e1']], 0),
                         'Fly straight along the street to the white classical building with columns.')
        self.assertEqual(P.instruction([legs['e1'], legs['e2']], 1),
                         'Move forward along the street to the white classical building with columns, '
                         'then turn left and go straight to the round building.')
        straight = table(a=((0, 0), (50, 0), 'to the first place'), b=((50, 0), (100, 2), 'to the second place'))['legs']
        self.assertEqual(P.instruction([straight['a'], straight['b']], 2),
                         'Proceed to the first place, then continue straight to the second place.')

    def test_a_leg_table_with_an_unknown_anchor_or_a_repeated_leg_is_refused(self):
        content = json.loads(LEGS.read_text())
        bad = [{**content, 'schema': 'other'},
               {**content, 'legs': [*content['legs'], {**content['legs'][0], 'to': 'nowhere'}]},
               {**content, 'legs': [*content['legs'], content['legs'][0]]}]
        for value in bad:
            with tempfile.TemporaryDirectory() as folder, self.subTest(value=value['legs'][-1]):
                (Path(folder)/'legs.json').write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    P.load_legs(Path(folder)/'legs.json')


class CandidateTests(unittest.TestCase):
    def test_no_episode_starts_within_thirty_metres_of_its_goal_or_runs_past_170_metres(self):
        found = P.candidates(P.load_legs(LEGS), RoofGrid.load(ROOFS))
        self.assertGreater(len(found), 100)
        self.assertEqual(len({c['id'] for c in found}), len(found))
        for c in found:
            with self.subTest(episode=c['id']):
                self.assertGreaterEqual(math.dist(c['start_xy'], c['points'][-1]), 30.)
                self.assertTrue(30. <= c['length_m'] <= 170.)
                self.assertIn(c['height_m'], P.HEIGHTS)
                self.assertEqual(c['grid'], 'train' if int(c['id'][-3:]) % 10 == 0 else 'test')

    def test_a_leg_through_a_roof_gives_no_episode(self):
        legs = table(a=((0, 0), (100, 0), 'to the place'))
        self.assertTrue(P.candidates(legs, flat_roofs()))
        self.assertEqual(P.candidates(legs, flat_roofs(hole=(60., 0., 60.))), [])

    def test_a_leg_whose_end_names_no_place_is_only_a_first_leg(self):
        found = P.candidates(P.load_legs(LEGS), RoofGrid.load(ROOFS))
        self.assertFalse([c for c in found if c['legs'][-1] in ('n1', 'n2', 'b1')])
        self.assertTrue([c for c in found if c['legs'][0] == 'b1'])

    def test_a_start_with_anything_standing_in_its_rectangle_is_refused(self):
        good = {'ground_z_m': .1, 'min_z_m': 0., 'max_z_m': .9, 'half_along': 3., 'half_across': 2.5}
        self.assertTrue(P.start_ok(good))
        for change in ({'max_z_m': 1.2}, {'min_z_m': -.5}, {'ground_z_m': 3.5, 'min_z_m': 3.4, 'max_z_m': 3.6}):
            self.assertFalse(P.start_ok({**good, **change}), change)

    def test_the_take_off_rectangle_is_the_start_jitter_and_a_metre(self):
        self.assertEqual(P.TAKEOFF, {'half_along': 3., 'half_across': 2.5, 'ceiling': 60.})
        good = {'ground_z_m': .1, 'min_z_m': 0., 'max_z_m': .9, 'half_along': 7., 'half_across': 2.5}
        self.assertTrue(P.start_ok(good))
        for change in ({'half_along': 2.5}, {'half_across': 2.}):
            self.assertFalse(P.start_ok({**good, **change}), change)

    def test_novel_pairs_are_every_fourth_pair_whose_legs_train_elsewhere(self):
        pool = [candidate(f'{a}{b}-020', [a, b], 20, (0, 0)) for a, b in
                (('p', 'q'), ('q', 'r'), ('r', 's'), ('s', 't'), ('t', 'u'), ('u', 'v'))]
        pool += [candidate(f'{x}-030', [x], 30, (0, 0)) for x in 'qrstuv']
        self.assertEqual(P.novel_pairs(pool), ['q+r', 't+u'])


    def test_new_legs_are_the_reverses_that_end_at_a_landmark_clear_of_roofs(self):
        legs = table(a=((0, 0), (100, 0), 'to the place'), b=((100, 0), (100, 60), 'to the other place'))
        legs['anchors']['0_0'].pop('phrase')
        found = P.new_legs(legs, flat_roofs())
        self.assertEqual([(leg['id'], leg['from'], leg['to'], leg['phrase']) for leg in found],
                         [('x01', '100_60', '100_0', 'to the place')])
        self.assertEqual(found[0]['source'], 'exp04 candidate')
        self.assertEqual(P.new_legs(legs, flat_roofs(hole=(100., 30., 60.))), [])

class AssignTests(unittest.TestCase):
    def pool(self):
        return [candidate(f'a-{d:03d}', ['a'], d, (100-d, 0)) for d in range(30, 100, 5)] + \
               [candidate(f'ab-{d:03d}', ['a', 'b'], d, (100-d, 0)) for d in range(20, 100, 5)] + \
               [candidate(f'b-{d:03d}', ['b'], d, (100, 100-d), 90.) for d in range(30, 100, 5)] + \
               [candidate(f'ba-{d:03d}', ['b', 'a'], d, (100, 100-d), 90.) for d in range(20, 100, 5)]

    def test_test_and_train_episodes_never_share_a_start(self):
        found = P.assign(P.candidates(P.load_legs(LEGS), RoofGrid.load(ROOFS)), novel_pairs=[], test=30, one_leg=12,
                         validation=4)
        tests = [e for e in found if e['split'] == 'test']
        trained = [e for e in found if e['split'] != 'test']
        self.assertEqual((len(tests), sum(e['groups']['legs'] == '1' for e in tests)), (30, 12))
        self.assertEqual(sum(e['split'] == 'validation' for e in found), 4)
        for e in tests:   # Same place and a heading within 45 deg; facing the other way is another start.
            near = [t['id'] for t in trained if math.dist(e['start_xy'], t['start_xy']) <= 3.
                    and abs(P.wrap(e['yaw_deg']-t['yaw_deg'])) <= 45.]
            self.assertEqual(near, [], e['id'])

    def test_a_novel_pair_is_only_in_the_test_split(self):
        found = P.assign(self.pool(), novel_pairs=['b+a'], test=14, one_leg=4, validation=2)
        self.assertTrue(all(e['split'] == 'test' and e['groups']['novel'] == 'yes' for e in found if e['legs'] == ['b', 'a']))
        self.assertTrue([e for e in found if e['legs'] == ['b', 'a']])
        self.assertTrue(all(e['groups']['novel'] == 'no' for e in found if e['legs'] != ['b', 'a']))

    def test_the_training_split_is_capped_evenly_across_leg_sequences(self):
        found = P.assign(self.pool(), novel_pairs=[], test=6, one_leg=3, validation=2, train=6)
        trained = [tuple(e['legs']) for e in found if e['split'] != 'test']
        self.assertEqual(len(trained), 8)
        self.assertEqual(sorted(trained.count(seq) for seq in set(trained)), [2, 2, 2, 2])

    def test_a_test_leg_no_training_episode_flies_is_refused(self):
        pool = [c for c in self.pool() if len(c['legs']) == 2 or c['grid'] == 'train']
        pool.append(candidate('c-035', ['c'], 35, (0, 50)))
        with self.assertRaisesRegex(ValueError, 'legs no training episode flies: c$'):
            P.assign(pool, novel_pairs=['b+a'], test=11, one_leg=1, validation=2)


class TaskTests(unittest.TestCase):
    def test_an_episode_task_loads_as_a_scenario(self):
        legs = P.load_legs(LEGS)
        episode = next(c for c in P.candidates(legs, RoofGrid.load(ROOFS)) if c['id'] == 'e1e2-050')
        task = P.task(episode, origin_carla_m=legs['origin_carla_m'], ground_z_m=.2)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/task['scenario_id']).mkdir()
            (Path(folder)/task['scenario_id']/'task.json').write_text(json.dumps(task))
            with patch.object(F, 'SCENARIOS', Path(folder)):
                loaded = F.load_task(task['scenario_id'])
        self.assertEqual(loaded['evaluation_protocol'], 'official_episode_v1')
        self.assertEqual(loaded['budget']['max_actions'], 100)
        self.assertAlmostEqual(loaded['start_carla_m'][2], .8)
        teacher = WaypointTeacher(P.TEACHER, loaded, RoofGrid.load(ROOFS))
        start = (*loaded['start_carla_m'][:2], loaded['setup_height_m'], loaded['initial_yaw_deg'])
        self.assertNotEqual(teacher.label(start), STOP)
        corner, goal = loaded['route']['waypoints_carla_xy_m']
        heading = P.bearing(corner, goal)
        near = (goal[0]-11*math.cos(math.radians(heading)), goal[1]-11*math.sin(math.radians(heading)), 45., heading)
        self.assertEqual(teacher.label(near), STOP)

    def test_every_episode_folder_carries_the_teacher_this_module_writes(self):
        folders = sorted((ROOT/'configs/scenarios').glob('town10hd-ep-*'))
        self.assertEqual(len(folders), 200)
        for folder in folders:
            self.assertEqual(json.loads((folder/'teacher.json').read_text()), P.TEACHER, folder.name)


class RowsTests(unittest.TestCase):
    def test_rows_never_come_from_a_test_episode(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('scenario_rows', ROOT/'scripts/scenario_rows.py')
        rows = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rows)
        pool = {'episodes': [{'id': 'a-030', 'split': 'train'}, {'id': 'a-040', 'split': 'validation'},
                             {'id': 'a-035', 'split': 'test'}]}
        names = P.split_scenarios(pool)
        self.assertEqual(names, {'train': ['town10hd-ep-a-030'], 'validation': ['town10hd-ep-a-040'],
                                 'test': ['town10hd-ep-a-035']})
        loaded = []
        def load_task(name):
            loaded.append(name)
            return {'scenario_id': name}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'episodes.json'
            path.write_text(json.dumps(pool))
            with patch.object(rows, 'load_task', side_effect=load_task), \
                    patch.object(rows, 'load_teacher', side_effect=SystemExit('stop')), self.assertRaises(SystemExit):
                rows.main(['--episodes', str(path), '--output', folder])
        self.assertEqual(loaded, ['town10hd-ep-a-030', 'town10hd-ep-a-040'])


EXP04 = ROOT/'experiments/exp04-official-episodes'


class FrozenSetTests(unittest.TestCase):
    def setUp(self):
        self.pool = json.loads((EXP04/'episodes-v1.json').read_text())
        self.test_set = json.loads((EXP04/'eval-test-v1.json').read_text())

    def test_the_scenario_folders_are_what_the_episode_file_gives(self):
        origin = P.load_legs(LEGS)['origin_carla_m']
        folders = {p.name for p in (ROOT/'configs/scenarios').glob('town10hd-ep-*')}
        self.assertEqual(folders, {e['scenario'] for e in self.pool['episodes']})
        for e in self.pool['episodes']:
            for name, text in P.scenario_files(e, origin).items():
                self.assertEqual((ROOT/'configs/scenarios'/e['scenario']/name).read_text(), text, e['id'])

    def test_the_test_set_is_one_hundred_episodes_none_trained(self):
        episodes = {e['id']: e for e in self.pool['episodes']}
        ids = [e['id'] for e in self.test_set['episodes']]
        self.assertEqual((len(ids), len(set(ids)), self.test_set['flights_per_model']), (100, 100, 100))
        self.assertTrue(all(episodes[i]['split'] == 'test' for i in ids))
        self.assertEqual(sum(episodes[i]['groups']['legs'] == '1' for i in ids), 44)   # 56 two-leg test starts
        self.assertEqual(self.pool['counts']['test_one_leg'], 44)
        self.assertEqual(sum(e['split'] == 'test' for e in episodes.values()), 100)
        names = P.split_scenarios(self.pool)
        self.assertFalse(set(names['test']) & (set(names['train']) | set(names['validation'])))
        self.assertGreaterEqual(len(names['train']), 80)
        self.assertEqual(self.test_set['episodes_file']['sha256'],
                         hashlib.sha256((EXP04/'episodes-v1.json').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()

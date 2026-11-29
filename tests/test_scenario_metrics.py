"""Scoring an official episode: the flight ends within 20 m of the goal; the turn points in order. No simulator."""
import json
import math
from pathlib import Path
import tempfile
import unittest


from uav_nav import scenario_metrics as M

START, POINTS = [0., 0.], [[100., 0.], [100., -60.], [160., -60.]]


def route_task():
    corners = [START, *POINTS]
    reference = [[x, y, 45.] for x, y in corners]
    return {'scenario_id': 'test-episode', 'evaluation_protocol': M.OFFICIAL_PROTOCOL, 'origin_carla_m': [0., 0., 0.],
            'route': {'waypoints_carla_xy_m': POINTS, 'goal_radius_m': 20., 'waypoint_radius_m': 25.},
            'reference_path': {'carla_m': reference, 'length_m': M.path_length(reference)}, 'finish': 'hover',
            'budget': {'max_actions': 100}}


def track(*corners, step=2.):
    """Samples every step metres along straight lines through the corners, at 45 m."""
    points = []
    for a, b in zip(corners, corners[1:]):
        n = max(1, int(math.dist(a, b)/step))
        points += [[a[0]+(b[0]-a[0])*k/n, a[1]+(b[1]-a[1])*k/n, 45.] for k in range(n)]
    points.append([*corners[-1], 45.])
    return [{'monotonic_s': float(i), 'carla_xyz_m': p} for i, p in enumerate(points)]


class RouteScoreTests(unittest.TestCase):
    def test_following_the_route_and_ending_near_the_goal_succeeds(self):
        flown = track(START, *POINTS[:2], [155., -60.])
        score = M.route_score(route_task(), flown)
        self.assertTrue(score['passed'])
        self.assertTrue(score['checks']['ended_within_goal_radius'])
        self.assertEqual(score['route']['waypoints_reached'], [True, True])
        self.assertTrue(score['route']['route_followed'])
        self.assertAlmostEqual(M.goal_error_m(route_task(), flown[-1]['carla_xyz_m']), 5.)

    def test_a_shortcut_to_the_goal_succeeds_but_does_not_follow_the_route(self):
        flown = track(START, [150., -55.])
        score = M.route_score(route_task(), flown)
        self.assertTrue(score['checks']['ended_within_goal_radius'])
        self.assertFalse(score['route']['route_followed'])

    def test_turn_points_count_only_in_order(self):
        flown = track(START, [100., -60.], [100., 0.], [160., -40.])
        self.assertEqual(M.route_score(route_task(), flown)['route']['waypoints_reached'],
                         [True, False])

    def test_passing_the_goal_and_ending_far_away_fails_but_counts_as_oracle_success(self):
        flown = track(START, *POINTS, [200., -60.])
        score = M.route_score(route_task(), flown)
        self.assertFalse(score['passed'])
        self.assertTrue(score['route']['oracle_success'])
        self.assertAlmostEqual(score['route']['min_goal_distance_m'], 0., places=6)

    def test_an_official_episode_reports_the_route_only_where_it_can_be_missed(self):
        official = route_task()
        one_leg = {**official, 'route': {**official['route'], 'waypoints_carla_xy_m': [POINTS[-1]]}}
        flown = track(START, *POINTS)
        self.assertIsNone(M.route_score(one_leg, flown)['route']['route_followed'])
        near_turn = track([110., 0.], *POINTS[1:])   # Starts 10 m from its turn point, inside its 25 m radius.
        self.assertIsNone(M.route_score(official, near_turn)['route']['route_followed'])
        self.assertTrue(M.route_score(official, flown)['route']['route_followed'])
        self.assertFalse(M.route_score(official, track(START, [150., -55.]))['route']['route_followed'])


class RouteFlightMetricsTests(unittest.TestCase):
    def flight(self, folder, *, stop='model_explicit_stop', end=(155., -60.), collision=None):
        corners = [START, *POINTS[:2], list(end)]
        rows = [{'monotonic_s': 10.+r['monotonic_s'], 'phase': M.NAVIGATION_PHASE,
                 'vehicle_pose': {'position': dict(zip(('x_val', 'y_val', 'z_val'),
                                                       [r['carla_xyz_m'][0], r['carla_xyz_m'][1], -45.]))}}
                for r in track(*corners, step=10.)]
        (Path(folder)/'telemetry.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        decisions = [{'index': 0, 'action_id': 9, 'executed': True, 'capture_ended_monotonic_s': 10.,
                      'capture_body_pose': {'position': {'x_val': 0., 'y_val': 0., 'z_val': -45.}},
                      'inference_s': 1., 'request_began_monotonic_s': 9., 'result_ready_monotonic_s': 10.}]
        last = rows[-1]['vehicle_pose']['position']
        navigation = {'stop_reason': stop, 'decisions': decisions, 'actions': [], 'initial_hover': {'ended_monotonic_s': 9.5},
                      'terminal_state': None if stop != 'model_explicit_stop' else
                      {'monotonic_s': rows[-1]['monotonic_s'], 'actual_ned_m': [last['x_val'], last['y_val'], -45.]}}
        summary = {'global_minus_local_ned_m': [0., 0., 0.], 'navigation': navigation, 'collision': collision,
                   'start_check': {'actual_drone_carla_m': [0., 0., .6]}, 'errors': [],
                   'landing': {'landing_performed': False, 'passed': False, 'reason': 'Task finishes in hover'}}
        (Path(folder)/'summary.json').write_text(json.dumps(summary))

    def test_an_episode_is_scored_by_distance_to_the_goal_in_hover(self):
        with tempfile.TemporaryDirectory() as folder:
            self.flight(folder)
            metrics = M.flight_metrics(folder, route_task())
        self.assertTrue(metrics['success'])
        self.assertAlmostEqual(metrics['navigation_error_m'], 5.)
        self.assertTrue(metrics['route']['route_followed'])
        self.assertAlmostEqual(metrics['spl'], 1.)

    def test_an_episode_cut_short_is_scored_from_its_last_position(self):
        with tempfile.TemporaryDirectory() as folder:
            self.flight(folder, stop='error', end=(150., -30.))
            metrics = M.flight_metrics(folder, route_task())
        self.assertFalse(metrics['success'])
        self.assertAlmostEqual(metrics['navigation_error_m'], math.hypot(10., 30.))

    def official(self, max_actions=100, **flight):
        with tempfile.TemporaryDirectory() as folder:
            self.flight(folder, **flight)
            return M.flight_metrics(folder, {**route_task(), 'budget': {'max_actions': max_actions}})

    def test_an_official_episode_out_of_actions_within_twenty_metres_succeeds(self):
        official = self.official(stop='error', end=(145., -60.), max_actions=1)   # Its one action was the last.
        self.assertTrue(official['success'])
        self.assertAlmostEqual(official['navigation_error_m'], 15.)
        self.assertFalse(official['model_explicit_stop'])

    def test_an_official_episode_cut_short_by_a_program_error_fails_inside_the_radius(self):
        official = self.official(stop='error', end=(145., -60.))
        self.assertFalse(official['success'])
        self.assertTrue(official['failure_reason'].startswith('program error before the episode ended'))

    def test_an_official_episode_ended_by_an_output_matching_no_action_is_scored_by_distance(self):
        official = self.official(stop='decoder_fallback_stop', end=(145., -60.))
        self.assertTrue(official['success'])

    def test_an_official_episode_that_collided_fails_inside_the_radius(self):
        official = self.official(end=(150., -60.), collision={'object_name': 'tree'})
        self.assertFalse(official['success'])
        self.assertTrue(official['collision'])

    def test_an_official_episode_stopping_beyond_twenty_metres_fails(self):
        official = self.official(end=(181., -60.))
        self.assertFalse(official['success'])
        self.assertAlmostEqual(official['navigation_error_m'], 21.)
        self.assertTrue(official['route']['oracle_success'])

    def test_the_batch_counts_followed_routes_and_oracle_successes(self):
        flights = [{'success': True, 'route': {'route_followed': True, 'oracle_success': True}},
                   {'success': False, 'route': {'route_followed': False, 'oracle_success': True}}]
        report = M.batch_summary(flights)
        self.assertEqual((report['route_followed'], report['oracle_success']), (1, 2))
        self.assertNotIn('route_followed', M.batch_summary([{'success': True}]))


if __name__ == '__main__':
    unittest.main()

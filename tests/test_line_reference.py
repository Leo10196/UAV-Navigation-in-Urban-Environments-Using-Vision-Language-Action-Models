"""Straight-line forward references: profile, tracker lead and the direct bridge's goals.

Synthetic states only; no model or simulator is started.
"""
import json
import math
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from uav_nav.bridge import Bridge
from uav_nav.geometry import BoundedProfile, LineReference
from uav_nav.velocity_control import VelocityTracker


class BoundedProfileTests(unittest.TestCase):
    def test_from_rest_it_accelerates_cruises_and_rests_exactly_on_the_target(self):
        profile = BoundedProfile(10., 0., 0., 3., 1., .8)
        self.assertAlmostEqual(profile.duration_s, 3./1.+1./.8)   # distance/cruise + cruise/acceleration
        times = np.arange(10., 10.+profile.duration_s+.5, .01)
        values, rates, accelerations = np.array([profile.sample(t) for t in times]).T
        self.assertLessEqual(rates.max(), 1.+1e-9)
        self.assertLessEqual(np.abs(accelerations).max(), .8+1e-9)
        self.assertTrue((np.diff(values) >= -1e-12).all())
        self.assertLessEqual(np.abs(np.diff(rates)).max(), .8*.01+1e-9)   # no jump in speed
        self.assertEqual(profile.sample(10.+profile.duration_s+1.), (3., 0., 0.))
        self.assertEqual(profile.sample(9.), (0., 0., 0.))

    def test_a_short_move_peaks_below_cruise(self):
        profile = BoundedProfile(0., 0., 0., .5, 1., .8)
        peak = max(profile.sample(t)[1] for t in np.arange(0., profile.duration_s, .005))
        self.assertAlmostEqual(peak, math.sqrt(.8*.5), places=2)
        self.assertEqual(profile.sample(profile.duration_s)[:2], (.5, 0.))

    def test_a_moving_start_keeps_its_speed_and_an_overshoot_returns(self):
        cruising = BoundedProfile(0., 0., 1., 3., 1., .8)
        self.assertEqual(cruising.sample(0.)[:2], (0., 1.))
        self.assertAlmostEqual(cruising.sample(1.)[1], 1.)
        # 1 m/s cannot stop within 0.2 m at 0.8 m/s2: brake past the target, then come back.
        late = BoundedProfile(0., 0., 1., .2, 1., .8)
        furthest = max(late.sample(t)[0] for t in np.arange(0., late.duration_s, .005))
        self.assertAlmostEqual(furthest, 1./(2*.8), places=3)
        self.assertEqual(late.sample(late.duration_s)[:2], (.2, 0.))

    def test_invalid_inputs_are_rejected(self):
        for arguments in ((0., 0., 0., 1., 0., 1.), (0., 0., 0., 1., 1., 0.), (0., float('nan'), 0., 1., 1., 1.),
                          (0., 0., 0., 1., 1., None)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                BoundedProfile(*arguments)
        with self.assertRaises(ValueError):
            BoundedProfile(0., 0., 0., 1., 1., 1.).sample(float('nan'))


class LineReferenceTests(unittest.TestCase):
    def test_it_stays_on_the_segment_at_constant_height_and_ends_at_rest(self):
        line = LineReference(5., [1., 2., 6.], 0., [1.+3*math.cos(.3), 2.+3*math.sin(.3), 6.], 1., .8, goal_token=7)
        direction = np.array([math.cos(.3), math.sin(.3), 0.])
        for t in np.arange(5., 5.+line.duration_s+.3, .05):
            position, velocity, acceleration, jerk = line.sample(t)
            offset = position-[1., 2., 6.]
            self.assertAlmostEqual(float(np.linalg.norm(offset-(offset@direction)*direction)), 0.)
            self.assertTrue(-1e-9 <= offset@direction <= 3.+1e-9)
            self.assertAlmostEqual(float(np.linalg.norm(np.cross(velocity, direction))), 0.)
            self.assertEqual(jerk.tolist(), [0., 0., 0.])
        np.testing.assert_allclose(line.sample(100.)[0], line.target_m)
        self.assertEqual(line.sample(100.)[1].tolist(), [0., 0., 0.])
        self.assertEqual((line.goal_token, line.trajectory_id), (7, None))

    def test_retargeting_from_the_reference_state_holds_cruise_across_the_old_endpoint(self):
        first = LineReference(0., [0., 0., 6.], 0., [3., 0., 6.], 1., .8)
        handover = 2.2   # Cruising, before braking for the first endpoint begins.
        position, velocity, _, _ = first.sample(handover)
        second = LineReference(handover, position, float(np.linalg.norm(velocity)), [6., 0., 6.], 1., .8)
        np.testing.assert_allclose(second.sample(handover)[0], position)
        np.testing.assert_allclose(second.sample(handover)[1], velocity)
        crossing = next(t for t in np.arange(handover, 20., .01) if second.sample(t)[0][0] >= 3.)
        self.assertAlmostEqual(second.sample(crossing)[1][0], 1.)
        np.testing.assert_allclose(second.sample(50.)[0], [6., 0., 6.])

    def test_a_vertical_line_climbs_or_descends_in_place_and_ends_at_rest(self):
        for target in ([1., 2., 9.], [1., 2., 3.]):
            with self.subTest(target=target):
                line = LineReference(0., [1., 2., 6.], 0., target, 1., .8)
                self.assertAlmostEqual(line.duration_s, 3./1.+1./.8)
                for t in np.arange(0., line.duration_s+.3, .05):
                    position, velocity, _, _ = line.sample(t)
                    self.assertEqual(position[:2].tolist(), [1., 2.])
                    self.assertEqual(velocity[:2].tolist(), [0., 0.])
                    self.assertTrue(min(6., target[2])-1e-9 <= position[2] <= max(6., target[2])+1e-9)
                np.testing.assert_allclose(line.sample(100.)[0], target)

    def test_a_line_starts_towards_its_target(self):
        with self.assertRaises(ValueError):
            LineReference(0., [0., 0., 6.], -.1, [3., 0., 6.], 1., .8)
        with self.assertRaises(ValueError):
            LineReference(0., [0., 0., 6.], .5, [0., 0., 6.], 1., .8)
        resting = LineReference(0., [0., 0., 6.], 0., [0., 0., 6.], 1., .8)
        self.assertEqual(resting.duration_s, 0.)


class TrackerLeadTests(unittest.TestCase):
    ARGUMENTS = ([0., 0., 6.], 0., [.2, 0., 6.], [.5, 0., 0.], .1, .02, .1)

    def test_zero_lead_ignores_reference_acceleration(self):
        plain = VelocityTracker(max_speed_m_s=1.3, max_acceleration_m_s2=3.)
        given = VelocityTracker(max_speed_m_s=1.3, max_acceleration_m_s2=3.)
        for tracker in (plain, given):
            tracker.reset([0., 0., 0.], 0., 0.)
        expected = plain.compute(*self.ARGUMENTS)
        actual = given.compute(*self.ARGUMENTS, acceleration_ref=[.8, 0., 0.], yaw_acceleration_ref=.2)
        self.assertEqual(actual['velocity_enu_m_s'], expected['velocity_enu_m_s'])
        self.assertEqual(actual['yaw_rate_enu_rad_s'], expected['yaw_rate_enu_rad_s'])

    def test_lead_adds_reference_acceleration_before_the_cap_and_slew(self):
        tracker = VelocityTracker(max_speed_m_s=1.3, max_acceleration_m_s2=30., max_yaw_rate_rad_s=1.,
                                  max_yaw_acceleration_rad_s2=30., acceleration_lead_s=.9,
                                  yaw_acceleration_lead_s=.3)
        tracker.reset([0., 0., 0.], 0., 0.)
        command = tracker.compute(*self.ARGUMENTS, acceleration_ref=[.8, 0., 0.], yaw_acceleration_ref=.2)
        self.assertAlmostEqual(command['evidence']['unconstrained_velocity_enu_m_s'][0], .5+.5*.2+.9*.8)
        self.assertAlmostEqual(command['evidence']['unconstrained_yaw_rate_enu_rad_s'], .02+.8*.1+.3*.2)
        self.assertEqual(command['evidence']['velocity_lead_enu_m_s'], [.9*.8, 0., 0.])
        self.assertAlmostEqual(command['velocity_enu_m_s'][0], 1.3)   # Capped like any other command.
        braking = tracker.compute([0., 0., 6.], 0., [0., 0., 6.], [.1, 0., 0.], 0., 0., .2,
                                  acceleration_ref=[-.8, 0., 0.])
        self.assertLess(braking['velocity_enu_m_s'][0], 0.)   # Leads the brake with reverse command.

    def test_lead_times_are_bounded(self):
        for options in ({'acceleration_lead_s': -.1}, {'yaw_acceleration_lead_s': 2.1},
                        {'acceleration_lead_s': float('nan')}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                VelocityTracker(**options)


def tracking_bridge(position=(0., 0., 6.), yaw=0., now=11.):
    from uav_nav.geometry import BoundedYawReference
    bridge = Bridge(); bridge.config = {}
    bridge._log = lambda *args: None
    bridge.mode = 'tracking'; bridge.control_active = True
    bridge.tracker = VelocityTracker(max_speed_m_s=1.3, max_acceleration_m_s2=3.)
    bridge.goal = {'goal_id': 'initial_hold', 'kind': 'hold', 'position_m': list(position), 'yaw_rad': yaw,
                   'accepted_monotonic_s': 0., 'token': 0}
    bridge.yaw_reference = BoundedYawReference(now, yaw, 0., yaw)
    measure(bridge, position, now=now, yaw=yaw)
    return bridge


def measure(bridge, position, *, now, velocity=(0., 0., 0.), yaw=0., yaw_rate=0.):
    bridge.state = {'timestamp_ns': round(now*1e9), 'observed_monotonic_s': time.monotonic(), 'landed_state': 1,
                    'position_m': list(position), 'position_ned_m': [position[1], position[0], -position[2]],
                    'yaw_rad': yaw, 'velocity_m_s': list(velocity), 'body_rates_flu_rad_s': [0., 0., yaw_rate]}
    return bridge.state


def line_request(origin, target, speed=1.):
    return {'kind': 'line', 'origin_m': list(origin), 'position_m': list(target), 'yaw_rad': 0.,
            'speed_m_s': speed, 'yaw_rate_deg_s': 4.5}


def commit(bridge, request, **fields):
    return bridge.commit_goal({'goal_token': bridge.set_goal(request)['goal_token'], **fields})


class DirectBridgeTests(unittest.TestCase):

    def test_it_needs_only_the_vehicle_state_and_starts_three_workers(self):
        bridge = Bridge()
        self.assertEqual([name for name, _ in bridge._workers()], ['state_control', 'control_publisher', 'watchdog'])
        self.assertFalse(bridge._sources_fresh())
        bridge.state = {'observed_monotonic_s': time.monotonic()}
        self.assertTrue(bridge._sources_fresh())

    def test_configure_starts_three_workers_and_is_ready_on_the_first_state(self):
        class FirstStateBridge(Bridge):
            def _state_control_loop(self):
                with self.condition:
                    self.state = {'observed_monotonic_s': time.monotonic(), 'timestamp_ns': 1,
                                  'position_m': [0., 0., 6.], 'yaw_rad': 0.}
                    self.condition.notify_all()
            def _control_publisher_loop(self): pass
            def _watchdog_loop(self): pass
        with tempfile.TemporaryDirectory() as folder:
            bridge = FirstStateBridge()
            status = bridge.configure({'run_dir': str(Path(folder)/'run'), 'ground_origin_ned_m': [0, 0, 0],
                                       'cruise_speed_m_s': 1., 'max_speed_m_s': 1.3, 'acceleration_lead_s': .9,
                                       'line_acceleration_m_s2': .6, 'max_capture_displacement_m': 3.2})
            for thread in bridge.threads:
                thread.join(1.)
            self.assertEqual(len(bridge.threads), 3)
            self.assertEqual(status['mode'], 'read_only')
            self.assertEqual((bridge.tracker.max_speed_m_s, bridge.tracker.acceleration_lead_s), (1.3, .9))
            self.assertEqual(bridge.settings['line_acceleration_m_s2'], .6)
            self.assertEqual(bridge.settings['max_capture_displacement_m'], 3.2)
            self.assertEqual(bridge.settings['max_image_age_s'], 8.)
            with self.assertRaisesRegex(RuntimeError, 'already configured'):
                bridge.configure({'line_acceleration_m_s2': 5.})
            self.assertEqual(bridge.settings['line_acceleration_m_s2'], .6)   # A refused request changes nothing.
            logged = json.loads((Path(folder)/'run/configuration.jsonl').read_text())
            self.assertEqual(logged['config']['line_acceleration_m_s2'], .6)

    def test_settings_are_validated_before_any_worker_starts(self):
        with tempfile.TemporaryDirectory() as folder:
            # Speeds above the 1.5 m/s ceiling are refused.
            for extra in ({'line_acceleration_m_s2': 0.}, {'yaw_reference_acceleration_rad_s2': float('nan')},
                          {'max_image_age_s': '12'}, {'max_speed_m_s': 1.6}, {'cruise_speed_m_s': 1.6}):
                with self.subTest(extra=extra):
                    bridge = Bridge()
                    with self.assertRaises(ValueError):
                        bridge.configure({'run_dir': str(Path(folder)/'unused'), 'ground_origin_ned_m': [0, 0, 0],
                                          'cruise_speed_m_s': 1., **extra})
                    self.assertFalse((Path(folder)/'unused').exists())
                    self.assertEqual(bridge.threads, [])

    def test_only_line_and_yaw_goals_are_flown_and_a_refused_request_leaves_nothing_pending(self):
        bridge = tracking_bridge()
        for kind in ('translation', 'hold', None):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                bridge.set_goal({**line_request([0., 0., 6.], [3., 0., 6.]), 'kind': kind})
        for origin in ([0., 0.], [0., 0., float('nan')], 'x'):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                bridge.set_goal({**line_request([0., 0., 6.], [3., 0., 6.]), 'origin_m': origin})
        request = line_request([0., 0., 6.], [3., 0., 6.]); del request['origin_m']
        with self.assertRaises(KeyError):
            bridge.set_goal(request)
        self.assertIsNone(bridge.pending_goal)
        bridge.set_goal(line_request([0., 0., 6.], [3., 0., 6.]))
        with self.assertRaisesRegex(RuntimeError, 'pending'):
            bridge.set_goal(line_request([0., 0., 6.], [3., 0., 6.]))


    def test_a_line_is_ready_at_once_and_committed_without_any_acknowledgement(self):
        bridge = tracking_bridge()
        proposal = bridge.set_goal({**line_request([0., 0., 6.], [3., 0., 6.]), 'goal_id': 'action_0'})
        self.assertEqual(bridge.pending_goal['phase'], 'ready')
        result = bridge.commit_goal({'goal_token': proposal['goal_token']})
        self.assertEqual((result['committed'], result['native_activation_pending']), (True, False))
        self.assertIsNone(bridge.pending_goal)
        receipt = result['receipt']
        self.assertEqual((receipt['goal_id'], receipt['goal_token'], receipt['control_epoch'], receipt['authorization']),
                         ('action_0', proposal['goal_token'], 0, None))
        self.assertEqual(receipt['state_at_commit'], bridge.state)
        again = bridge.commit_goal({'goal_token': proposal['goal_token']})
        self.assertEqual((again['idempotent'], again['receipt']), (True, receipt))
        self.assertIsInstance(bridge.trajectory, LineReference)
        self.assertEqual((bridge.trajectory.start_s, bridge.goal['line_reference']['extends_reference']), (11., False))
        json.dumps(bridge.goal, allow_nan=False); json.dumps(bridge.status(), allow_nan=False)
        reference, identity = bridge._reference(measure(bridge, [1., 0., 6.], now=13.))
        self.assertEqual(identity['reference_kind'], 'line')
        self.assertAlmostEqual(reference['velocity_m_s'][0], 1.)
        self.assertNotIn('acceleration_m_s2', reference)   # Only a tracker with a lead time uses it.
        self.assertAlmostEqual(bridge.status()['progress']['trajectory_remaining_sim_s'],
                               bridge.trajectory.duration_s-2.)
        reference, _ = bridge._reference(measure(bridge, [3., 0., 6.], now=40.))
        self.assertEqual((reference['position_m'], reference['velocity_m_s']), ([3., 0., 6.], [0., 0., 0.]))

    def test_the_accelerations_reach_a_tracker_that_has_lead_times(self):
        bridge = tracking_bridge()
        bridge.tracker = VelocityTracker(max_speed_m_s=1.3, acceleration_lead_s=.9, yaw_acceleration_lead_s=.3)
        commit(bridge, line_request([0., 0., 6.], [3., 0., 6.]))
        reference, _ = bridge._reference(measure(bridge, [0., 0., 6.], now=11.5))
        self.assertAlmostEqual(reference['acceleration_m_s2'][0], .8)
        self.assertEqual(reference['yaw_acceleration_rad_s2'], 0.)
        bridge.settings['yaw_reference_acceleration_rad_s2'] = math.radians(10.)
        commit(bridge, {'kind': 'yaw', 'position_m': [3., 0., 6.], 'yaw_rad': math.radians(10.), 'yaw_rate_deg_s': 4.5})
        reference, _ = bridge._reference(measure(bridge, [3., 0., 6.], now=11.6))
        self.assertAlmostEqual(reference['yaw_acceleration_rad_s2'], math.radians(10.))
        self.assertEqual(reference['position_m'], [3., 0., 6.])   # A turn holds its position.

    def test_a_following_line_extends_the_reference_in_force_and_keeps_cruise(self):
        bridge = tracking_bridge()
        commit(bridge, line_request([0., 0., 6.], [3., 0., 6.]))
        measure(bridge, [1.4, 0., 6.], now=13., velocity=(1., 0., 0.))
        before = bridge.trajectory.sample(13.)
        self.assertTrue(commit(bridge, line_request([3., 0., 6.], [6., 0., 6.]))['committed'])
        self.assertTrue(bridge.goal['line_reference']['extends_reference'])
        np.testing.assert_allclose(bridge.trajectory.sample(13.)[0], before[0])
        np.testing.assert_allclose(bridge.trajectory.sample(13.)[1], before[1])
        crossing = next(t for t in np.arange(13., 30., .01) if bridge.trajectory.sample(t)[0][0] >= 3.)
        self.assertAlmostEqual(bridge.trajectory.sample(crossing)[1][0], 1.)
        np.testing.assert_allclose(bridge.trajectory.sample(60.)[0], [6., 0., 6.])

    def test_a_following_turn_continues_the_heading_reference_not_the_lagging_measurement(self):
        bridge = tracking_bridge()
        bridge.settings['yaw_reference_acceleration_rad_s2'] = math.radians(10.)
        turn = {'kind': 'yaw', 'position_m': [0., 0., 6.], 'yaw_rad': math.radians(10.), 'yaw_rate_deg_s': 4.5}
        commit(bridge, turn)
        self.assertIsNone(bridge.trajectory)
        self.assertAlmostEqual(bridge.yaw_reference.duration_s, 10./4.5+4.5/10.)
        # At cruise rate, with the vehicle 1.5 deg behind its reference.
        yaw, rate = bridge.yaw_reference.sample(12.5)
        measure(bridge, [0., 0., 6.], now=12.5, yaw=yaw-math.radians(1.5), yaw_rate=math.radians(4.))
        commit(bridge, {**turn, 'yaw_rad': math.radians(20.)})
        self.assertEqual(bridge.yaw_reference.sample(12.5), (yaw, rate))
        self.assertAlmostEqual(rate, math.radians(4.5))
        crossing = next(t for t in np.arange(12.5, 30., .01) if bridge.yaw_reference.sample(t)[0] >= math.radians(10.))
        self.assertAlmostEqual(bridge.yaw_reference.sample(crossing)[1], math.radians(4.5))
        self.assertAlmostEqual(bridge.yaw_reference.sample(60.)[0], math.radians(20.))
        self.assertEqual(bridge.goal['yaw_reference']['initial_yaw_rad'], yaw)

    def test_a_line_that_does_not_continue_the_reference_needs_rest_on_its_origin(self):
        for position, velocity in (([.5, 0., 6.], (0., 0., 0.)), ([0., 0., 6.], (.3, 0., 0.))):
            with self.subTest(position=position, velocity=velocity):
                bridge = tracking_bridge()
                measure(bridge, position, now=11., velocity=velocity)
                bridge.set_goal(line_request([0., 0., 6.], [3., 0., 6.]))
                self.assertEqual((bridge.pending_goal['phase'], bridge.pending_goal['reason']),
                                 ('rejected', 'line_start_requires_rest_on_its_origin'))
        bridge = tracking_bridge()
        commit(bridge, line_request([0., 0., 6.], [3., 0., 6.]))
        measure(bridge, [1.4, 0., 6.], now=13., velocity=(1., 0., 0.))
        proposal = bridge.set_goal(line_request([3., 0., 6.], [3., 3., 6.]))   # Another direction while moving.
        self.assertEqual(bridge.pending_goal['reason'], 'line_start_requires_rest_on_its_origin')
        result = bridge.commit_goal({'goal_token': proposal['goal_token']})
        self.assertEqual((result['committed'], result['reason']), (False, 'line_start_requires_rest_on_its_origin'))
        self.assertEqual(bridge.cancel_goal({'goal_token': proposal['goal_token']})['cancelled'], True)
        # A line proposed at rest is refused at commit when the vehicle has been pushed off since.
        bridge = tracking_bridge()
        proposal = bridge.set_goal(line_request([0., 0., 6.], [3., 0., 6.]))
        measure(bridge, [.6, 0., 6.], now=11.5)
        result = bridge.commit_goal({'goal_token': proposal['goal_token']})
        self.assertEqual((result['committed'], result['reason']), (False, 'line_start_requires_rest_on_its_origin'))
        self.assertIsNone(bridge.pending_goal)
        self.assertIsNone(bridge.trajectory)

    def test_a_line_must_be_level_or_vertical_and_have_length(self):
        for target in ([3., 0., 7.], [0., 0., 6.]):
            with self.subTest(target=target):
                bridge = tracking_bridge()
                bridge.set_goal(line_request([0., 0., 6.], target))
                self.assertEqual(bridge.pending_goal['reason'], 'line_must_be_horizontal_or_vertical_and_nonzero')

    def test_a_vertical_line_is_not_led_by_its_acceleration(self):
        bridge = tracking_bridge()
        bridge.tracker = VelocityTracker(max_speed_m_s=1.3, acceleration_lead_s=.9)
        commit(bridge, line_request([0., 0., 6.], [0., 0., 9.]))
        reference, _ = bridge._reference(measure(bridge, [0., 0., 6.], now=11.5))
        self.assertAlmostEqual(reference['velocity_m_s'][2], .4)
        self.assertEqual(reference['acceleration_m_s2'], [0., 0., 0.])

    def test_a_vertical_line_is_flown_from_rest_and_holds_heading_and_position(self):
        bridge = tracking_bridge()
        self.assertTrue(commit(bridge, line_request([0., 0., 6.], [0., 0., 3.]))['committed'])
        self.assertFalse(bridge.goal['line_reference']['extends_reference'])
        reference, identity = bridge._reference(measure(bridge, [0., 0., 5.], now=13.))
        self.assertEqual(identity['reference_kind'], 'line')
        self.assertEqual(reference['velocity_m_s'][:2], [0., 0.])
        self.assertAlmostEqual(reference['velocity_m_s'][2], -1.)
        self.assertEqual(reference['yaw_rad'], 0.)
        reference, _ = bridge._reference(measure(bridge, [0., 0., 3.], now=40.))
        self.assertEqual((reference['position_m'], reference['velocity_m_s']), ([0., 0., 3.], [0., 0., 0.]))
        # A climb after a forward line does not continue it: it waits for rest on its origin.
        bridge = tracking_bridge()
        commit(bridge, line_request([0., 0., 6.], [3., 0., 6.]))
        measure(bridge, [2.5, 0., 6.], now=13., velocity=(.5, 0., 0.))
        bridge.set_goal(line_request([3., 0., 6.], [3., 0., 9.]))
        self.assertEqual(bridge.pending_goal['reason'], 'line_start_requires_rest_on_its_origin')

    def test_capture_limits_follow_the_run_settings(self):
        authorization = {'capture_ended_monotonic_s': time.monotonic()-.5, 'capture_position_ned_m': [0., 0., -6.],
                         'capture_yaw_ned_deg': 90.}
        request = line_request([3., 0., 6.], [6., 0., 6.])
        bridge = tracking_bridge(position=(3., 0., 6.))
        result = commit(bridge, request, authorization=authorization)
        self.assertEqual((result['committed'], result['reason']), (False, 'stale_at_commit'))
        self.assertAlmostEqual(result['capture_displacement_m'], 3.)
        self.assertIsNone(bridge.pending_goal)
        bridge = tracking_bridge(position=(3., 0., 6.))
        bridge.settings['max_capture_displacement_m'] = 3.2
        result = commit(bridge, request, authorization=authorization)
        self.assertTrue(result['committed'])
        self.assertEqual(result['receipt']['authorization'], authorization)
        self.assertAlmostEqual(result['receipt']['capture_displacement_m'], 3.)
        for field, value in (('capture_ended_monotonic_s', time.monotonic()-13.), ('capture_yaw_ned_deg', 77.)):
            bridge = tracking_bridge(position=(3., 0., 6.))
            bridge.settings.update(max_capture_displacement_m=3.2, max_image_age_s=12.,
                                   max_capture_yaw_displacement_deg=12.)
            with self.subTest(field=field):
                self.assertEqual(commit(bridge, request, authorization={**authorization, field: value})['reason'],
                                 'stale_at_commit')

    def test_stop_and_revocation_refuse_a_commit_and_brake_at_the_measured_pose(self):
        bridge = tracking_bridge()
        commit(bridge, line_request([0., 0., 6.], [9., 0., 6.]))
        proposal = bridge.set_goal(line_request([9., 0., 6.], [12., 0., 6.]))
        bridge.stop_requested = True
        self.assertEqual(bridge.commit_goal({'goal_token': proposal['goal_token']}),
                         {'committed': False, 'reason': 'proposal_revoked_or_different_token'})
        reference, identity = bridge._reference(measure(bridge, [2., 0., 6.], now=14., velocity=(1., 0., 0.)))
        self.assertEqual((reference['position_m'], reference['velocity_m_s']), ([2., 0., 6.], [0., 0., 0.]))
        self.assertEqual(identity['braking_reference'], 'zero_velocity_at_measured_pose')
        self.assertNotIn('acceleration_m_s2', reference)


if __name__ == '__main__':
    unittest.main()

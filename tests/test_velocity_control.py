import json
import math
import unittest

import numpy as np

from uav_nav.velocity_control import VelocityTracker, sdk_velocity_arguments


class VelocityTrackerTests(unittest.TestCase):
    def setUp(self):
        self.tracker = VelocityTracker()
        self.tracker.reset([0., 0., 0.], 0., 10.)

    def compute(self, *, position=(0., 0., 0.), yaw=0., p_ref=(0., 0., 0.),
                v_ref=(0., 0., 0.), yaw_ref=0., yaw_rate_ref=0., time=11.):
        return self.tracker.compute(position, yaw, p_ref, v_ref,
                                    yaw_ref, yaw_rate_ref, time)

    def test_feedback_adds_to_reference_velocity_for_all_three_axes(self):
        result = self.compute(position=[1., 2., 3.], p_ref=[1.2, 1.8, 3.2],
                              v_ref=[.1, .2, -.1])
        np.testing.assert_allclose(result["velocity_enu_m_s"], [.2, .1, 0.], atol=1e-12)
        self.assertFalse(result["evidence"]["acceleration_limited"])

    def test_real_overspeed_reference_and_position_feedback_share_cruise_cap(self):
        # A reference of about .539 m/s plus .095 m/s of position feedback.
        tracker=VelocityTracker(max_speed_m_s=.3)
        tracker.reset([0.,.3,0.],0.,10.)
        result=tracker.compute([0.,0.,0.],0.,[-.02,.18909081091724644,.01],
            [-.05,.5391836347815275,.005],0.,0.,11.)
        self.assertAlmostEqual(result['evidence']['unconstrained_velocity_enu_m_s'][1],.6337290402401508)
        self.assertAlmostEqual(np.linalg.norm(result['velocity_enu_m_s']),.3)
        self.assertTrue(result['evidence']['speed_saturated'])
        # The original reference and real simulation clock are unchanged.
        self.assertEqual(result['evidence']['reference_velocity_enu_m_s'],[-.05,.5391836347815275,.005])
        self.assertEqual(result['evidence']['simulation_time_s'],11.)

    def test_cruise_cap_is_shared_by_vertical_hold_and_yaw_without_phase_branches(self):
        for direction in (-1.,1.):
            tracker=VelocityTracker(max_speed_m_s=.3);tracker.reset([0.,0.,0.],0.,10.)
            result=tracker.compute([0.,0.,0.],0.,[0.,0.,3.*direction],
                [0.,0.,.5*direction],0.,0.,11.)
            np.testing.assert_allclose(result['velocity_enu_m_s'],[0.,0.,.3*direction])
        tracker=VelocityTracker(max_speed_m_s=.3);tracker.reset([0.,0.,0.],0.,10.)
        hold=tracker.compute([0.,0.,0.],0.,[0.,0.,0.],[0.,0.,0.],0.,0.,11.)
        np.testing.assert_allclose(hold['velocity_enu_m_s'],[0.,0.,0.])
        turn=tracker.compute([0.,0.,0.],0.,[0.,0.,0.],[0.,0.,0.],math.pi/6,0.,12.)
        np.testing.assert_allclose(turn['velocity_enu_m_s'],[0.,0.,0.])
        self.assertAlmostEqual(turn['yaw_rate_enu_rad_s'],math.radians(2.))

    def test_hold_corrects_position_with_the_same_feedback_law(self):
        result = self.compute(position=[.2, -.4, .1])
        np.testing.assert_allclose(result["velocity_enu_m_s"], [-.1, .2, -.05])
        self.assertEqual(result["evidence"]["reference_velocity_enu_m_s"], [0., 0., 0.])

    def test_zero_velocity_gain_preserves_commands_with_or_without_measurements(self):
        original_call = VelocityTracker()
        explicit_zero = VelocityTracker(velocity_gain=0.)
        for tracker in (original_call, explicit_zero):
            tracker.reset([.2, -.1, .05], .01, 10.)
        for index, (position, target, velocity) in enumerate((
                ([.1, .2, -.1], [.2, .3, 0.], [.25, -.1, .02]),
                ([.2, .3, 0.], [4., -3., 1.], [.6, .2, -.1]),
                ([.3, .2, .1], [.3, .2, .1], [0., 0., 0.]))):
            args = (position, .02, target, velocity, -.02, .005, 10. + .1 * index)
            legacy = original_call.compute(*args)
            observed = explicit_zero.compute(*args, measured_velocity=[-.4, .3, -.2])
            np.testing.assert_array_equal(observed['velocity_enu_m_s'], legacy['velocity_enu_m_s'])
            self.assertEqual(observed['yaw_rate_enu_rad_s'], legacy['yaw_rate_enu_rad_s'])
            for key in legacy['evidence']:
                if key not in ('measured_velocity_enu_m_s', 'velocity_error_enu_m_s'):
                    self.assertEqual(observed['evidence'][key], legacy['evidence'][key])
        self.assertIsNone(legacy['evidence']['measured_velocity_enu_m_s'])

    def test_velocity_feedback_reduces_command_when_measured_motion_exceeds_reference(self):
        # First faster-control boundary: position error still pushes laterally
        # while actual lateral velocity has already exceeded the reference.
        args = ([1.996740222, -.2475762367, 3.3564653993], 0.,
                [1.9345681596, -.0542777988, 3.3538764111],
                [.1418818812, .1096971667, -.0096613102], 0., 0., 11.)
        outputs = []
        for gain in (0., .5):
            tracker = VelocityTracker(velocity_gain=gain, max_speed_m_s=.5)
            tracker.reset([0., 0., 0.], 0., 10.)
            outputs.append(tracker.compute(*args,
                measured_velocity=[.3161551654, .2179229110, -.0119746011]))
        self.assertAlmostEqual(outputs[0]['velocity_enu_m_s'][1], .20634638565)
        self.assertAlmostEqual(outputs[1]['velocity_enu_m_s'][1], .1522335135)
        self.assertLess(outputs[1]['velocity_enu_m_s'][1], outputs[0]['velocity_enu_m_s'][1])
        self.assertFalse(outputs[1]['evidence']['speed_saturated'])
        self.assertFalse(outputs[1]['evidence']['acceleration_limited'])
        self.assertEqual(outputs[1]['evidence']['velocity_gain'], .5)
        json.dumps(outputs[1], allow_nan=False)

    def test_velocity_feedback_damps_measured_motion_for_a_stationary_reference(self):
        tracker = VelocityTracker(velocity_gain=.5)
        tracker.reset([.2, -.1, .04], 0., 10.)
        result = tracker.compute([0., 0., 0.], 0., [0., 0., 0.], [0., 0., 0.],
                                 0., 0., 11., measured_velocity=[.2, -.1, .04])
        np.testing.assert_allclose(result['velocity_enu_m_s'], [-.1, .05, -.02])
        np.testing.assert_allclose(result['evidence']['velocity_error_enu_m_s'], [-.2, .1, -.04])
        np.testing.assert_allclose(result['evidence']['velocity_feedback_enu_m_s'], [-.1, .05, -.02])
        still = tracker.compute([0., 0., 0.], 0., [0., 0., 0.], [0., 0., 0.],
                                0., 0., 12., measured_velocity=[0., 0., 0.])
        np.testing.assert_array_equal(still['velocity_enu_m_s'], [0., 0., 0.])

    def test_invalid_velocity_feedback_rejects_without_committing_state(self):
        tracker = VelocityTracker(velocity_gain=.5)
        tracker.reset([.1, 0., 0.], .01, 10.)
        for measurement in (None, [0., 0.], [float('nan'), 0., 0.], [0., float('inf'), 0.]):
            with self.subTest(measurement=measurement), self.assertRaises(ValueError):
                tracker.compute([0., 0., 0.], 0., [0., 0., 0.], [.3, 0., 0.],
                                0., 0., 11., measured_velocity=measurement)
            self.assertEqual(tracker._timestamp, 10.)
            np.testing.assert_array_equal(tracker._velocity, [.1, 0., 0.])
            self.assertEqual(tracker._yaw_rate, .01)
        with self.assertRaisesRegex(ValueError, 'overflowed'):
            tracker.compute([0., 0., 0.], 0., [0., 0., 0.], [1e308, 0., 0.],
                            0., 0., 11., measured_velocity=[-1e308, 0., 0.])
        self.assertEqual(tracker._timestamp, 10.)
        result = tracker.compute([0., 0., 0.], 0., [0., 0., 0.], [.3, 0., 0.],
                                 0., 0., 10.1, measured_velocity=[.1, 0., 0.])
        self.assertAlmostEqual(result['velocity_enu_m_s'][0], .15)

    def test_velocity_gain_accepts_only_the_supported_finite_range(self):
        for gain in (0., .5, 1.):
            self.assertEqual(VelocityTracker(velocity_gain=gain).velocity_gain, gain)
        for gain in (-.01, 1.01, float('inf'), float('nan'), True):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                VelocityTracker(velocity_gain=gain)

    def test_yaw_feedback_uses_shortest_angle_and_correct_enu_sign(self):
        result = self.compute(yaw=math.radians(179.), yaw_ref=math.radians(-179.))
        self.assertAlmostEqual(result["evidence"]["yaw_error_rad"], math.radians(2.))
        self.assertAlmostEqual(result["yaw_rate_enu_rad_s"], math.radians(1.6))

    def test_yaw_feedforward_and_feedback_share_one_equation(self):
        result = self.compute(yaw=.01, yaw_ref=.02, yaw_rate_ref=.01)
        self.assertAlmostEqual(result["yaw_rate_enu_rad_s"], .018)

    def test_speed_saturation_bounds_norm_rather_than_individual_axes(self):
        result = self.compute(v_ref=[4., 4., 4.], time=12.)
        command = np.asarray(result["velocity_enu_m_s"])
        self.assertAlmostEqual(np.linalg.norm(command), .6)
        np.testing.assert_allclose(command, np.ones(3) * .6 / math.sqrt(3.))
        self.assertTrue(result["evidence"]["speed_saturated"])

    def test_acceleration_limit_is_vector_norm_with_actual_simulation_dt(self):
        result = self.compute(v_ref=[.6, .6, .6], time=10.1)
        command = np.asarray(result["velocity_enu_m_s"])
        self.assertAlmostEqual(np.linalg.norm(command), .05)
        self.assertTrue(result["evidence"]["acceleration_limited"])
        result2 = self.compute(v_ref=[-.6, 0., 0.], time=10.4)
        self.assertLessEqual(np.linalg.norm(np.asarray(result2["velocity_enu_m_s"]) - command), .15 + 1e-12)

    def test_yaw_slew_and_rate_cap_are_both_applied(self):
        result = self.compute(yaw_ref=math.pi, time=10.1)
        self.assertAlmostEqual(abs(result["yaw_rate_enu_rad_s"]), math.radians(.2))
        self.assertTrue(result["evidence"]["yaw_acceleration_limited"])
        result = self.compute(yaw_ref=math.pi, time=12.)
        self.assertAlmostEqual(abs(result["yaw_rate_enu_rad_s"]), math.radians(2.))
        self.assertTrue(result["evidence"]["yaw_rate_saturated"])

    def test_repeated_simulation_tick_cannot_accelerate_or_stop_motion(self):
        self.tracker.reset([.3, .1, 0.], math.radians(.5), 10.)
        for _ in range(20):
            result = self.compute(v_ref=[-.6, 0., 0.], yaw_ref=-1., time=10.)
            np.testing.assert_allclose(result["velocity_enu_m_s"], [.3, .1, 0.])
            self.assertAlmostEqual(result["yaw_rate_enu_rad_s"], math.radians(.5))
            self.assertEqual(result["evidence"]["dt_s"], 0.)

    def test_same_reference_across_action_boundary_does_not_restart_slew(self):
        self.tracker.reset([.3, 0., 0.], 0., 10.)
        for i in range(1, 101):
            result = self.compute(position=[.03 * i, 0., 0.], p_ref=[.03 * i, 0., 0.],
                                  v_ref=[.3, 0., 0.], time=10. + .1 * i)
            np.testing.assert_allclose(result["velocity_enu_m_s"], [.3, 0., 0.])

    def test_deceleration_into_stopped_reference_uses_same_slew_limiter(self):
        self.tracker.reset([.3, 0., 0.], 0., 10.)
        first = self.compute(time=10.1)
        np.testing.assert_allclose(first["velocity_enu_m_s"], [.25, 0., 0.])
        last = self.compute(time=11.)
        np.testing.assert_allclose(last["velocity_enu_m_s"], [0., 0., 0.])

    def test_reset_uses_measured_motion_and_reports_projection_of_over_limit_seed(self):
        self.tracker.reset([0., .4, 0.], -.01, 0.)
        result = self.compute(time=0.)
        self.assertEqual(result["velocity_enu_m_s"], [0., .4, 0.])
        self.assertEqual(result["yaw_rate_enu_rad_s"], -.01)
        self.assertFalse(any(result["evidence"]["reset_seed_clipped"].values()))
        self.tracker.reset([0., 2., 0.], -.1, 3.)
        result = self.compute(time=3.)
        self.assertEqual(result["velocity_enu_m_s"], [0., .6, 0.])
        self.assertEqual(result["yaw_rate_enu_rad_s"], -math.radians(2.))
        self.assertTrue(all(result["evidence"]["reset_seed_clipped"].values()))

    def test_nonmonotonic_time_rejects_without_mutating_last_command(self):
        self.compute(v_ref=[.3, 0., 0.], time=10.1)
        with self.assertRaisesRegex(ValueError, "backwards"):
            self.compute(time=10.)
        result = self.compute(v_ref=[.3, 0., 0.], time=10.2)
        self.assertAlmostEqual(result["velocity_enu_m_s"][0], .1)

    def test_invalid_input_does_not_mutate_tracker_state(self):
        fields = {"position": [0., float("nan"), 0.], "p_ref": [0., 0.],
                  "v_ref": [float("inf"), 0., 0.], "yaw": float("nan"),
                  "yaw_ref": float("inf"), "yaw_rate_ref": float("nan"),
                  "time": float("inf")}
        for name, value in fields.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.compute(**{name: value})
        result = self.compute(v_ref=[.3, 0., 0.], time=10.1)
        self.assertAlmostEqual(result["velocity_enu_m_s"][0], .05)

    def test_reset_required_and_invalid_configuration_rejected(self):
        with self.assertRaises(RuntimeError):
            VelocityTracker().compute([0., 0., 0.], 0., [0., 0., 0.], [0., 0., 0.], 0., 0., 1.)
        for name in ("position_gain_s", "yaw_gain_s", "max_speed_m_s", "max_yaw_rate_rad_s",
                     "max_acceleration_m_s2", "max_yaw_acceleration_rad_s2"):
            for value in (0., -1., float("inf"), float("nan"), True):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    VelocityTracker(**{name: value})

    def test_sdk_arguments_convert_world_velocity_and_yaw_rate_once(self):
        args = sdk_velocity_arguments([.1, .2, .3], math.radians(1.5))
        np.testing.assert_allclose(args, [.2, .1, -.3, -1.5])
        self.assertTrue(all(type(value) is float for value in args))
        json.dumps(args)
        for velocity, rate in (([0., 0.], 0.), ([0., float("inf"), 0.], 0.), ([0., 0., 0.], float("nan"))):
            with self.subTest(velocity=velocity, rate=rate), self.assertRaises(ValueError):
                sdk_velocity_arguments(velocity, rate)

    def test_outputs_and_evidence_are_json_serializable(self):
        json.dumps(self.compute(v_ref=[.3, 0., 0.]), allow_nan=False)


if __name__ == "__main__":
    unittest.main()

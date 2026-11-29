import math
import unittest

import numpy as np

from uav_nav.geometry import BoundedYawReference, enu_to_ned_vector, ned_to_enu_vector


class SuperGeometryTests(unittest.TestCase):


    def test_six_rectangular_faces_need_vertical_overlap(self):
        def rz(a):
            c,s=math.cos(a),math.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
        def ry(a):
            c,s=math.cos(a),math.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
        rotations=[rz(0),rz(math.pi/2),rz(math.pi),rz(-math.pi/2),ry(math.pi/2),ry(-math.pi/2)]
        def covered(direction,hfov):
            tan=math.tan(math.radians(hfov)/2)
            for r in rotations:
                x,y,z=r.T@direction
                if x>0 and abs(y)<=x*tan+1e-10 and abs(z)<=x*tan*120/160+1e-10:return True
            return False
        self.assertFalse(covered(np.array([1.,0.,-1.]),90.))
        for x in (-1.,0.,1.):
            for y in (-1.,0.,1.):
                for z in (-1.,0.,1.):
                    if x or y or z:self.assertTrue(covered(np.array([x,y,z]),110.))

    def test_ned_enu_basis_and_roundtrip(self):
        np.testing.assert_allclose(ned_to_enu_vector([2,3,-4]),[3,2,4])
        np.testing.assert_allclose(enu_to_ned_vector(ned_to_enu_vector([2,3,-4])),[2,3,-4])


    def test_yaw_reference_preserves_measured_boundary_rate(self):
        trajectory=BoundedYawReference(100,0,.02,math.pi/6,.04)
        yaw,rate=trajectory.sample(100)
        self.assertAlmostEqual(yaw,0.);self.assertAlmostEqual(rate,.02)
        yaw,rate=trajectory.sample(100+trajectory.duration_s+1)
        self.assertAlmostEqual(yaw,math.pi/6);self.assertEqual(rate,0.)

    def assert_bounded_profile(self, curve):
        """Check measured-state continuity and finite physical limits."""
        self.assertGreaterEqual(curve.duration_s,0.)
        self.assertTrue(math.isfinite(curve.duration_s))
        self.assertEqual(curve.sample(curve.start_s),
                         (curve.initial,curve.initial_rate_rad_s))
        times=np.linspace(0.,curve.duration_s,1001)
        samples=np.asarray([curve.sample(curve.start_s+t) for t in times])
        self.assertTrue(np.isfinite(samples).all())
        self.assertLessEqual(np.max(np.abs(samples[:,1])),
            max(abs(curve.initial_rate_rad_s),curve.max_yaw_rate_rad_s)+1e-10)
        if curve.duration_s:
            self.assertLessEqual(np.max(np.abs(np.diff(samples[:,1])/np.diff(times))),
                                 curve.max_yaw_acceleration_rad_s2+1e-9)
        endpoint=curve.initial+curve.delta
        self.assertEqual(curve.sample(curve.start_s+curve.duration_s+1.),(endpoint,0.))
        if curve.duration_s:
            before=curve.sample(curve.start_s+curve.duration_s-1e-7)
            self.assertAlmostEqual(before[0],endpoint,places=9)
            self.assertLess(abs(before[1]),curve.max_yaw_acceleration_rad_s2*1.01e-7+1e-12)
        # No position/rate jump at any actual acceleration/cruise boundary.
        for start,duration,*_ in curve._segments:
            boundary=start+duration
            left=curve.sample(curve.start_s+boundary-1e-7)
            right=curve.sample(curve.start_s+boundary+1e-7)
            self.assertLessEqual(abs(right[0]-left[0]),
                                 2e-7*curve.maximum_reference_rate_rad_s+1e-10)
            self.assertLessEqual(abs(right[1]-left[1]),
                                 2e-7*curve.max_yaw_acceleration_rad_s2+1e-10)

    def test_thirty_degree_turn_has_finite_cruise_and_a_short_three_degree_tail(self):
        curve=BoundedYawReference(100.,0.,0.,math.radians(30.),math.radians(.6))
        self.assertAlmostEqual(curve.duration_s,50.3,places=9)
        near_end=curve.sample(100.+45.15)
        self.assertAlmostEqual(math.degrees(near_end[0]),27.,places=9)
        self.assertAlmostEqual(math.degrees(near_end[1]),.6,places=9)
        self.assertAlmostEqual(curve.duration_s-45.15,5.15,places=9)
        self.assertFalse(curve.initial_rate_exceeded)
        self.assert_bounded_profile(curve)

    def test_short_turns_are_triangular_in_both_directions(self):
        for direction in (-1.,1.):
            with self.subTest(direction=direction):
                curve=BoundedYawReference(0.,0.,0.,direction*math.radians(.01),math.radians(.6))
                peak=math.sqrt(math.radians(2.)*math.radians(.01))
                self.assertAlmostEqual(curve.duration_s,2.*peak/math.radians(2.))
                middle=curve.sample(curve.duration_s/2.)
                self.assertAlmostEqual(middle[0],direction*math.radians(.005))
                self.assertAlmostEqual(middle[1],direction*peak)
                self.assertLess(curve.maximum_reference_rate_rad_s,math.radians(.6))
                self.assert_bounded_profile(curve)

    def test_initial_reverse_rate_is_retained_then_braked_before_turning(self):
        for direction in (-1.,1.):
            with self.subTest(direction=direction):
                curve=BoundedYawReference(0.,0.,-direction*math.radians(.4),
                                         direction*math.radians(30.),math.radians(.6))
                yaw,rate=curve.sample(.2)
                self.assertAlmostEqual(math.degrees(yaw),-direction*.04)
                self.assertAlmostEqual(rate,0.)
                self.assert_bounded_profile(curve)

    def test_zero_displacement_with_nonzero_rate_brakes_and_returns_in_one_profile(self):
        for direction in (-1.,1.):
            with self.subTest(direction=direction):
                curve=BoundedYawReference(0.,.5,direction*math.radians(.4),.5,math.radians(.6))
                self.assertGreater(curve.duration_s,.2)
                yaw,rate=curve.sample(.2)
                self.assertAlmostEqual(yaw,.5+direction*math.radians(.04))
                self.assertAlmostEqual(rate,0.)
                self.assertEqual(curve.sample(curve.duration_s+1.),(.5,0.))
                self.assert_bounded_profile(curve)

    def test_unavoidable_braking_overshoot_is_not_hidden_by_clipping_the_endpoint(self):
        curve=BoundedYawReference(0.,0.,math.radians(.6),math.radians(.03),math.radians(.6))
        yaw,rate=curve.sample(.3)
        self.assertAlmostEqual(math.degrees(yaw),.09)
        self.assertAlmostEqual(rate,0.)
        self.assertGreater(yaw,curve.initial+curve.delta)
        self.assertLess(curve.sample(.35)[1],0.)
        self.assert_bounded_profile(curve)

    def test_initial_overspeed_has_finite_recovery_and_explicit_evidence(self):
        for direction in (-1.,1.):
            with self.subTest(direction=direction):
                curve=BoundedYawReference(10.,0.,direction*math.radians(1.2),
                                         direction*math.radians(.05),math.radians(.6))
                self.assertTrue(curve.initial_rate_exceeded)
                self.assertAlmostEqual(curve.maximum_reference_rate_rad_s,math.radians(1.2))
                self.assertAlmostEqual(math.degrees(curve.sample(10.)[1]),direction*1.2)
                self.assertAlmostEqual(math.degrees(curve.sample(10.15)[1]),direction*.9)
                self.assertAlmostEqual(math.degrees(curve.sample(10.3)[1]),direction*.6)
                for t in np.linspace(.3,curve.duration_s,101):
                    self.assertLessEqual(abs(curve.sample(10.+t)[1]),math.radians(.6)+1e-12)
                self.assert_bounded_profile(curve)

    def test_same_direction_extension_retains_cruise_and_the_full_cumulative_goal(self):
        first=BoundedYawReference(0.,0.,0.,math.radians(30.),math.radians(.6))
        yaw,rate=first.sample(45.15)
        extended=BoundedYawReference(45.15,yaw,rate,math.radians(60.),math.radians(.6))
        self.assertEqual(extended.sample(45.15),(yaw,rate))
        self.assertAlmostEqual(math.degrees(extended.sample(46.15)[0]),27.6)
        self.assertAlmostEqual(math.degrees(extended.sample(46.15)[1]),.6)
        self.assertAlmostEqual(math.degrees(extended.initial+extended.delta),60.)
        self.assert_bounded_profile(extended)

    def test_late_valid_turn_extension_accelerates_from_the_actual_small_rate(self):
        curve=BoundedYawReference(10.,math.radians(29.7),math.radians(.1),
                                 math.radians(60.),math.radians(.6))
        self.assertAlmostEqual(math.degrees(curve.sample(10.)[1]),.1)
        self.assertAlmostEqual(math.degrees(curve.sample(10.1)[1]),.3)
        self.assertAlmostEqual(math.degrees(curve.sample(10.25)[1]),.6)
        self.assert_bounded_profile(curve)

    def test_shortest_wrapped_heading_uses_an_unwrapped_continuous_reference(self):
        curve=BoundedYawReference(0.,math.radians(179.),0.,math.radians(-151.),math.radians(.6))
        self.assertAlmostEqual(math.degrees(curve.delta),30.)
        self.assertAlmostEqual(math.degrees(curve.sample(curve.duration_s+1.)[0]),209.)
        self.assert_bounded_profile(curve)

    def test_measured_rate_and_custom_acceleration_are_independent_of_query_order(self):
        curve=BoundedYawReference(100.,0.,math.radians(.1),math.radians(30.),
                                 math.radians(.6),math.radians(.5))
        first=curve.sample(100.4)
        self.assertAlmostEqual(math.degrees(first[1]),.3)
        curve.sample(100.+curve.duration_s+10.)
        self.assertEqual(curve.sample(100.4),first)
        self.assertEqual(curve.sample(90.),(0.,math.radians(.1)))
        self.assert_bounded_profile(curve)

    def test_zero_motion_reference_finishes_without_invented_waiting_time(self):
        curve=BoundedYawReference(100.,.2,0.,.2,math.radians(.6))
        self.assertEqual(curve.duration_s,0.)
        self.assertEqual(curve.sample(100.),(.2,0.))
        self.assertEqual(curve.sample(200.),(.2,0.))

    def test_reference_rejects_nonfinite_inputs_limits_and_queries(self):
        base=[0.,0.,0.,math.radians(30.),math.radians(.6),math.radians(2.)]
        for index in range(len(base)):
            for bad in (float('nan'),float('inf'),None):
                with self.subTest(index=index,bad=bad):
                    values=base.copy();values[index]=bad
                    with self.assertRaises(ValueError):BoundedYawReference(*values)
        for index in (4,5):
            for bad in (0.,-1.):
                values=base.copy();values[index]=bad
                with self.assertRaises(ValueError):BoundedYawReference(*values)
        curve=BoundedYawReference(*base)
        for bad in (float('nan'),float('inf'),None):
            with self.assertRaises(ValueError):curve.sample(bad)

    def test_varied_targets_and_initial_rates_preserve_physical_bounds(self):
        # Independent target/initial-rate coverage includes both sides of the
        # stopping curve and both over-limit recovery directions.
        for degrees in (-90.,-.1,0.,.1,90.):
            for rate in (-1.2,-.6,-.1,0.,.1,.6,1.2):
                with self.subTest(degrees=degrees,rate=rate):
                    curve=BoundedYawReference(100.,.2,math.radians(rate),
                                             .2+math.radians(degrees),math.radians(.6))
                    self.assertEqual(curve.initial_rate_exceeded,abs(rate)>.6)
                    self.assert_bounded_profile(curve)


if __name__=="__main__":unittest.main()

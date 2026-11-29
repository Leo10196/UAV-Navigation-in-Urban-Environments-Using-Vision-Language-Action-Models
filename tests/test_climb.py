"""Synthetic climb control checks; not simulator flight evidence."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from uav_nav.takeoff import climb_to_height
from uav_nav.takeoff import check_envelope

class InitialClimbTests(unittest.TestCase):
    def test_micro_height_reached_from_inexact_takeoff_endpoint(self):
        origin=np.array([0.,0.,.25]);position=np.array([0.,0.,-1.187])
        velocity=np.zeros(3);clock=[0.];command=[0.];calls=[];stamp=[0]
        def observe():
            stamp[0]+=1
            return NS(timestamp=stamp[0]),position.copy(),velocity.copy()
        def call(method,**kw):
            calls.append((method,kw))
            if method=='moveByVelocityAsync':
                command[0]=kw['vz'];return NS(get=lambda:False)
        def step(seconds):
            clock[0]+=seconds
            velocity[2]+=(command[0]-velocity[2])*.5
            position[2]+=velocity[2]*seconds
        with tempfile.TemporaryDirectory() as d,patch('uav_nav.takeoff.time.monotonic',side_effect=lambda:clock[0]),patch('uav_nav.takeoff.time.sleep',side_effect=step):
            result=climb_to_height(call,observe,NS(YawMode=lambda *a:a),Path(d),origin,1.55,tolerance_m=.01)
        self.assertAlmostEqual(result['actual_height_m'],1.55,delta=.01)
        self.assertLess(clock[0],45.)
        self.assertEqual(calls[-1][0],'cancelLastTask')
        self.assertEqual(set(method for method,_ in calls),{'moveByVelocityAsync','cancelLastTask'})
        self.assertTrue(all(kw['vx']==kw['vy']==0. and abs(kw['vz'])<=.3
            for method,kw in calls if method=='moveByVelocityAsync'))

    def test_stale_micro_climb_cancels_owned_lease(self):
        clock=[0.];calls=[]
        observe=lambda:(NS(timestamp=1),np.array([0.,0.,-1.4]),np.zeros(3))
        def call(method,**kw):
            calls.append(method)
            return NS(get=lambda:False) if method=='moveByVelocityAsync' else None
        with tempfile.TemporaryDirectory() as d,patch('uav_nav.takeoff.time.monotonic',side_effect=lambda:clock[0]),patch('uav_nav.takeoff.time.sleep',side_effect=lambda s:clock.__setitem__(0,clock[0]+s)),self.assertRaisesRegex(RuntimeError,'Stale'):
            climb_to_height(call,observe,NS(YawMode=lambda *a:a),Path(d),np.zeros(3),1.55,tolerance_m=.01)
        self.assertEqual(calls,['moveByVelocityAsync','cancelLastTask'])


    def test_ten_metres_requires_explicit_limit_and_preserves_bounded_velocity(self):
        self.assert_bounded_height(10.,10.,60.)

    def test_high_setup_reaches_exact_relative_target_with_original_velocity_limits(self):
        self.assert_bounded_height(39.8,42.,180.)

    def assert_bounded_height(self, height_m, maximum_m, timeout_s):
        position=np.array([0.,0.,-1.5]);velocity=np.zeros(3);clock=[0.];command=[0.];calls=[];stamp=[0]
        def observe():
            stamp[0]+=1
            return NS(timestamp=stamp[0]),position.copy(),velocity.copy()
        def call(method,**kwargs):
            calls.append((method,kwargs))
            if method=='moveByVelocityAsync':command[0]=kwargs['vz'];return NS(get=lambda:False)
        def step(seconds):
            clock[0]+=seconds
            velocity[2]+=(command[0]-velocity[2])*.5
            position[2]+=velocity[2]*seconds
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                climb_to_height(call,observe,NS(),Path(d),np.zeros(3),height_m)
            self.assertEqual(calls,[])
            with patch('uav_nav.takeoff.time.monotonic',side_effect=lambda:clock[0]),patch('uav_nav.takeoff.time.sleep',side_effect=step):
                result=climb_to_height(call,observe,NS(YawMode=lambda *args:args),Path(d),np.zeros(3),height_m,max_height_m=maximum_m)
        self.assertAlmostEqual(result['actual_height_m'],height_m,delta=.05)
        self.assertLess(clock[0],timeout_s)
        self.assertEqual(result['reference'],'measured landed body origin; positive upward')
        leases=[kw for method,kw in calls if method=='moveByVelocityAsync']
        self.assertTrue(all(kw['vx']==kw['vy']==0 and abs(kw['vz'])<=.3 and kw['duration']==1 for kw in leases))
        self.assertTrue(all(abs(a['vz']-b['vz'])<=.0400001 for a,b in zip(leases,leases[1:])))
        self.assertEqual(set(method for method,_ in calls),{'moveByVelocityAsync','cancelLastTask'})

    def test_a_route_task_climbs_to_45_m_at_up_to_1_m_s_with_the_same_ramp(self):
        position=np.array([0.,0.,-1.5]);velocity=np.zeros(3);clock=[0.];command=[0.];calls=[];stamp=[0]
        def observe():
            stamp[0]+=1
            return NS(timestamp=stamp[0]),position.copy(),velocity.copy()
        def call(method,**kwargs):
            calls.append((method,kwargs))
            if method=='moveByVelocityAsync':command[0]=kwargs['vz'];return NS(get=lambda:False)
        def step(seconds):
            clock[0]+=seconds
            velocity[2]+=(command[0]-velocity[2])*.5
            position[2]+=velocity[2]*seconds
        with tempfile.TemporaryDirectory() as d,patch('uav_nav.takeoff.time.monotonic',side_effect=lambda:clock[0]),patch('uav_nav.takeoff.time.sleep',side_effect=step):
            result=climb_to_height(call,observe,NS(YawMode=lambda *args:args),Path(d),np.zeros(3),45.,max_height_m=62.,speed_m_s=1.)
        self.assertAlmostEqual(result['actual_height_m'],45.,delta=.05)
        leases=[kw for method,kw in calls if method=='moveByVelocityAsync']
        self.assertAlmostEqual(max(abs(kw['vz']) for kw in leases),1.,delta=1e-9)
        self.assertTrue(all(abs(a['vz']-b['vz'])<=.0400001 for a,b in zip(leases,leases[1:])))
        self.assertLess(clock[0],45.+1.5*45.)
        self.assertLess(clock[0],100.)   # Three times faster than the 0.3 m/s climb would allow.

    def test_a_climb_limit_or_speed_outside_the_allowed_values_is_refused(self):
        for kwargs in ({'max_height_m':50.},{'max_height_m':62.,'speed_m_s':1.5},{'max_height_m':62.,'speed_m_s':.05}):
            with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as d,self.assertRaises(ValueError):
                climb_to_height(lambda *a,**k:None,None,NS(),Path(d),np.zeros(3),45.,**kwargs)


    def test_default_envelope_remains_four_and_high_profile_still_rejects_jump(self):
        collision=NS(has_collided=False,time_stamp=0)
        with self.assertRaises(RuntimeError):check_envelope(np.array([0,0,-6.]),np.zeros(3),np.zeros(3),collision,0,'initial_climb')
        check_envelope(np.array([0,0,-6.]),np.zeros(3),np.zeros(3),collision,0,'initial_climb',upward_limit=8.)
        with self.assertRaises(RuntimeError):check_envelope(np.array([0,0,-15.]),np.zeros(3),np.zeros(3),collision,0,'initial_climb',upward_limit=8.)

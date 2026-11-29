"""Synthetic flight guards and cleanup only; no simulator connection."""
import json
import signal
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import numpy as np
from uav_nav.takeoff import check_envelope, check_position_agreement, nearby_surface_contact_result, LongActionClient, capture_handoff_frame


class RecoveryClient:
    """Synthetic airborne failure followed by bounded landing with repeat signals."""
    def __init__(self, failure, landing_timeout=False):
        self.failure=failure; self.landing_timeout=landing_timeout
        self.airborne=False; self.landing=False; self.api=False; self.stamp=0; self.calls=[]
        self.disarmed=False

    def vec(self, z=0.):return NS(x_val=0.,y_val=0.,z_val=z)
    def getMultirotorState(self, **kw):
        self.stamp+=1
        return NS(landed_state=int(self.airborne),timestamp=self.stamp,
                  kinematics_estimated=NS(position=self.vec(-1. if self.airborne else 0.),
                    linear_velocity=self.vec(),angular_velocity=self.vec()))
    def simGetVehiclePose(self, **kw):return NS(position=self.vec(-1. if self.airborne else 0.))
    def simGetCollisionInfo(self, **kw):
        return NS(time_stamp=2 if self.landing else 0,has_collided=self.landing,
                  object_name='ground',position=self.vec())
    def enableApiControl(self, is_enabled, **kw):self.api=is_enabled;self.calls.append(('control',is_enabled))
    def isApiControlEnabled(self, **kw):return self.api
    def armDisarm(self, arm, **kw):self.disarmed=not arm;self.calls.append(('arm',arm));return True
    def getRotorStates(self, **kw):return NS(rotors=[{'speed':0.,'thrust':0.}]*4)
    def cancelLastTask(self, **kw):self.calls.append(('cancel',None))
    def takeoffAsync(self, **kw):
        self.airborne=True
        raise self.failure
    def landAsync(self, timeout_sec, **kw):
        self.calls.append(('land_timeout',timeout_sec));self.landing=True;self.airborne=False
        def complete():
            # Actual process signals, but only within this synthetic test's handlers.
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGINT)
            if self.landing_timeout:raise TimeoutError('synthetic RPC deadline')
            return True
        return NS(get=complete)


class NativeFlightTests(unittest.TestCase):
    def test_moving_capture_requires_static_binding_before_constructing_rpc_client(self):
        airsim=NS(MultirotorClient=Mock())
        with self.assertRaisesRegex(ValueError,'verified fixed camera extrinsics'):
            capture_handoff_frame(airsim,Path('unused'),{},
                {'host':'127.0.0.1','port':41451,'timeout_s':2.})
        airsim.MultirotorClient.assert_not_called()

    def test_moving_capture_forwards_static_extrinsics_and_closes_only_owned_client(self):
        extrinsics={'protocol':'verified_static_camera_extrinsics_v1',
            'vehicle_name':'SimpleFlight','camera_name':'0','offset_body_m':[.5,0.,.1],
            'rotation_pitch_roll_yaw_deg':[0.,0.,0.],'source_image_timestamp_ns':1,
            'static_camera_binding':{'passed':True,'status':'verified_static_consistency'}}
        transport=NS(close=Mock(),_loop=None)
        client=NS(client=transport)
        airsim=NS(MultirotorClient=Mock(return_value=client))
        for failed in (False,True):
            with self.subTest(failed=failed),patch('uav_nav.takeoff.capture_moving_frame',
                    return_value={'passed':True},side_effect=RuntimeError('capture failed') if failed else None) as capture:
                if failed:
                    with self.assertRaisesRegex(RuntimeError,'capture failed'):
                        capture_handoff_frame(airsim,Path('unused'),{},
                            {'host':'127.0.0.1','port':41451,'timeout_s':2.},camera_extrinsics=extrinsics)
                else:
                    self.assertEqual(capture_handoff_frame(airsim,Path('unused'),{},
                        {'host':'127.0.0.1','port':41451,'timeout_s':2.},camera_extrinsics=extrinsics),{'passed':True})
                self.assertEqual(capture.call_args.kwargs['camera_extrinsics'],extrinsics)
        self.assertEqual(transport.close.call_count,2)


    def test_envelope_and_speed_limits(self):
        origin=np.zeros(3); collision=NS(has_collided=False,time_stamp=0)
        for position,velocity in [([2,0,0],[0,0,0]),([0,0,-5],[0,0,0]),([0,0,0],[4,0,0])]:
            with self.assertRaises(RuntimeError):
                check_envelope(np.array(position),np.array(velocity),origin,collision,0,'takeoff')


    def test_new_airborne_collision_rejected_but_landing_contact_permitted(self):
        collision=NS(has_collided=True,time_stamp=2)
        with self.assertRaises(RuntimeError):
            check_envelope(np.array([0,0,-1]),np.zeros(3),np.zeros(3),collision,1,'forward')
        check_envelope(np.array([0,0,-1]),np.zeros(3),np.zeros(3),collision,1,'landing')

    def test_nonfinite_state_rejected(self):
        with self.assertRaises(ValueError):
            check_envelope(np.array([0,0,float('nan')]),np.zeros(3),np.zeros(3),None,0,'takeoff')


    def test_yaw_rpc_arguments_are_json_serializable(self):
        import airsim
        from uav_nav.camera import _json_value
        value=json.loads(json.dumps(_json_value({'yaw_mode':airsim.YawMode(True,0)})))
        self.assertEqual(value['yaw_mode'],{'is_rate':True,'yaw_or_rate':0})


    def test_actual_pose_agreement_rejects_last_failed_run_even_with_zero_estimated_speed(self):
        with self.assertRaisesRegex(RuntimeError,'actual pose disagree'):
            check_position_agreement([4.56343269,52.70835495,.09045967],
                                     [4.56343269,52.70835495,-8.63694286])
        with self.assertRaises(ValueError):
            check_position_agreement([0.,0.,0.],[0.,0.,float('nan')])
        check_position_agreement([0.,0.,.2499],[.001,0.,.2498])

    def test_long_actions_pump_and_close_their_own_rpc_client_with_larger_timeout(self):
        main_thread=threading.get_ident(); events=[]
        telemetry=NS(client=NS(address=NS(host='127.0.0.1',port=41451),_timeout=30))
        def factory(**kwargs):
            events.append(('create',kwargs,threading.get_ident()))
            def land(**kwargs):
                events.append(('land',kwargs,threading.get_ident()))
                def complete():
                    events.append(('get',None,threading.get_ident()))
                    return True
                return NS(get=complete)
            def close():events.append(('close',None,threading.get_ident()))
            return NS(client=NS(close=close),landAsync=land)
        owned=LongActionClient(telemetry,NS(MultirotorClient=factory))
        try:
            result=owned.landAsync(timeout_sec=55,vehicle_name='SimpleFlight').get()
        finally:owned.close()
        self.assertIs(result,True)
        self.assertEqual(telemetry.client._timeout,30)
        self.assertEqual(events[0][1],{'ip':'127.0.0.1','port':41451,'timeout_value':65.})
        self.assertEqual(events[1][1],{'timeout_sec':55,'vehicle_name':'SimpleFlight'})
        self.assertEqual([e[0] for e in events],['create','land','get','close'])
        self.assertEqual(len({e[2] for e in events}),1)
        self.assertNotEqual(events[0][2],main_thread)

    def test_failed_long_action_closes_transport_and_propagates_error(self):
        transport=NS(close=Mock())
        command=NS(client=transport,landAsync=lambda **kwargs:NS(get=Mock(side_effect=TimeoutError('server unavailable'))))
        telemetry=NS(client=NS(address=NS(host='127.0.0.1',port=41451)))
        owned=LongActionClient(telemetry,NS(MultirotorClient=lambda **kwargs:command))
        try:
            with self.assertRaisesRegex(TimeoutError,'server unavailable'):
                owned.landAsync(timeout_sec=215,vehicle_name='SimpleFlight').get()
        finally:owned.close()
        transport.close.assert_called_once_with()


    def test_contact_details_fail_closed_on_missing_and_nonfinite_geometry(self):
        zero=np.zeros(3)
        result=nearby_surface_contact_result(zero,zero,zero,zero,NS(),0,horizontal_limit=10.)
        self.assertFalse(result['passed']);self.assertEqual(result['failed_checks'],['valid_contact_data'])
        def vec(z):return NS(x_val=0.,y_val=0.,z_val=z)
        collision=NS(time_stamp=20,object_name='floor',position=vec(0.),impact_point=vec(.2),normal=vec(-1.))
        result=nearby_surface_contact_result(zero,np.array([float('nan'),0.,0.]),zero,zero,
            collision,10,horizontal_limit=10.)
        self.assertFalse(result['passed']);self.assertEqual(result['failed_checks'],['finite_geometry'])


if __name__=='__main__':unittest.main()

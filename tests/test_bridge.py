import ast
import io
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from uav_nav.bridge import ControlOwnership, PhysicsTickCache, SDK_TRANSPORT_TIMEOUT_S, CONTROL_DT_S, STATE_FRESH_S, simulation_time_s, HostObservationClock, install_fast_rpc_codec, next_periodic_deadline, serve, state_record
from uav_nav.bridge import Bridge as BaseBridge


def vec(x=0.,y=0.,z=0.):return NS(x_val=x,y_val=y,z_val=z)


def isolated_publisher_fixture(ack_delay_s=.05, *, completion_delay_s=None,ping_gate=None):
    """Serialized native-task transport; no model or simulator is started."""
    completion_delay_s=ack_delay_s if completion_delay_s is None else completion_delay_s
    records=[];calls=[];closed=[];futures=[];cancels=[]
    class Future:
        def __init__(self, delay=1., result=True):
            self.result=self.error=None;self.callback=None
            self.due=time.monotonic()+delay;self.planned_result=result
        def attach_callback(self,callback):
            self.callback=callback
            if self.result is not None or self.error is not None:callback(self)
        def complete(self,value=None,error=None):
            if self.result is not None or self.error is not None:return
            self.result=self.planned_result if value is None else value;self.error=error
            if self.callback:self.callback(self)
    class Client:
        def __init__(self):
            self.client=NS(call_async=self.call_async);self.cancel_futures=[]
        def ping(self):
            if ping_gate is not None:
                ping_gate[0].set()
                if not ping_gate[1].wait(1.):raise TimeoutError('Synthetic ping stalled')
            return True
        def moveByVelocityAsync(self,*args,**kwargs):
            now=time.monotonic()
            if any(row['future'].result is None and row['future'].error is None for row in calls):
                raise AssertionError('Two native SingleTaskCall handlers would overlap')
            future=Future();futures.append(future)
            calls.append({'future':future,'thread_id':threading.get_ident(),
                'issued':now,'args':args,'kwargs':kwargs})
            return future
        def call_async(self,name,vehicle):
            if (name,vehicle)!=('cancelLastTask','SimpleFlight'):raise AssertionError((name,vehicle))
            cancels.append(threading.get_ident());now=time.monotonic()
            for row in calls:
                prior=row['future']
                if prior.result is None and prior.error is None:
                    prior.due=min(prior.due,now+completion_delay_s);prior.planned_result=False
            future=Future(ack_delay_s,True);futures.append(future);self.cancel_futures.append(future);return future
        def cancelLastTask(self,**kwargs):
            self.call_async('cancelLastTask',kwargs['vehicle_name'])
    client=Client()
    class Bridge(BaseBridge):
        def _client(self):return client
        @staticmethod
        def _close_client(client):closed.append(threading.get_ident())
        @staticmethod
        def _pump_rpc_loop(client,timeout_s=.005):
            time.sleep(timeout_s)
            for future in list(futures):
                if future.result is None and future.error is None and time.monotonic()>=future.due:
                    future.complete()
    bridge=Bridge();bridge.config={}
    class Ownership:
        def __init__(self):self.stream=object()
        def acquire(self):self.stream=object()
        def release(self):self.stream=None
    bridge.ownership=Ownership()
    bridge._log=lambda name,row:records.append((name,{'monotonic_s':time.monotonic(),**row}))
    bridge.mode='tracking';bridge.control_active=True;bridge.control_pending=True
    bridge.control_pending_since=time.monotonic()
    bridge.state={'observed_monotonic_s':time.monotonic(),'landed_state':1}
    thread=threading.Thread(target=bridge._control_publisher_loop,name='velocity-fixture-publisher')
    bridge.threads.append(thread)
    return bridge,thread,records,calls,closed,cancels


def queue_velocity(bridge, velocity=(.1,0.,0.), rate=0.):
    bridge.state={'observed_monotonic_s':time.monotonic(),'landed_state':1}
    bridge._queue_control({'velocity_enu_m_s':velocity,'yaw_rate_enu_rad_s':rate},
        {'mode':'tracking'},bridge.state)


def revoke_fixture(bridge):
    with bridge.condition:
        bridge.control_active=False;bridge.control_pending=False;bridge.stop_requested=True
        bridge.latest_control_candidate=None;bridge.control_epoch+=1
        bridge.condition.notify_all()


def wait_for_fixture(predicate,timeout=1.):
    deadline=time.monotonic()+timeout
    while not predicate() and time.monotonic()<deadline:time.sleep(.002)
    if not predicate():raise AssertionError('Synthetic publisher condition did not complete')


class BridgeTests(unittest.TestCase):


    def test_unconfigured_default_tracker_cannot_start_control_or_issue_a_goal(self):
        bridge=BaseBridge()
        with patch.object(bridge,'_client') as client:
            with self.assertRaisesRegex(RuntimeError,'healthy/configured'):bridge.start_tracking()
            with self.assertRaisesRegex(RuntimeError,'healthy/configured'):
                bridge.set_goal({'kind':'yaw','position_m':[0.,0.,6.],'yaw_rad':0.})
            client.assert_not_called()
        self.assertEqual(bridge.threads,[]);self.assertEqual(bridge.sequence,0)
        self.assertFalse(bridge.control_active);self.assertFalse(bridge.control_pending)
        self.assertIsNone(bridge.latest_control_candidate)

    def test_stop_brakes_without_returning_to_trigger_pose_or_heading(self):
        bridge=BaseBridge();bridge.stop_requested=True
        bridge.goal={'goal_id':'controlled_stop','token':0,'kind':'hold',
            'position_m':[0.,0.,6.],'yaw_rad':0.,'accepted_monotonic_s':time.monotonic()}
        state={'timestamp_ns':11_000_000_000,'position_m':[.22,-.06,6.],'yaw_rad':.02,
            'observed_monotonic_s':time.monotonic()}
        bridge.state=state
        reference,identity=bridge._reference(state)
        bridge.tracker.reset([0.,0.,0.],0.,10.9)
        command=bridge.tracker.compute(state['position_m'],state['yaw_rad'],
            reference['position_m'],reference['velocity_m_s'],reference['yaw_rad'],
            reference['yaw_rate_rad_s'],11.)
        np.testing.assert_array_equal(command['velocity_enu_m_s'],[0.,0.,0.])
        self.assertEqual(command['yaw_rate_enu_rad_s'],0.)
        self.assertEqual(identity['braking_reference'],'zero_velocity_at_measured_pose')
        # Braking drift remains relative to the original trigger pose in status.
        self.assertAlmostEqual(bridge.status()['error']['position_m'],math.hypot(.22,.06))
        self.assertAlmostEqual(bridge.status()['error']['yaw_rad'],.02)

    def test_braking_does_not_confirm_stop_at_speed_zero_while_body_is_rotating(self):
        bridge=BaseBridge();bridge.config={};bridge._log=lambda *args:None
        bridge.control_active=True;bridge.stop_requested=True;bridge.mode='tracking'
        bridge.goal={'goal_id':'controlled_stop','token':0,'kind':'hold',
            'position_m':[0.,0.,6.],'yaw_rad':0.}
        bridge.tracker.reset([0.,0.,0.],0.,10.)
        for index in range(6):
            bridge.state={'timestamp_ns':10_100_000_000+index*100_000_000,
                'observed_monotonic_s':time.monotonic(),'landed_state':1,
                'position_m':[.22,0.,6.],'yaw_rad':0.,'velocity_m_s':[0.,0.,0.],
                'body_rates_flu_rad_s':[0.,math.radians(1.05),0.]}
            bridge._execute_tracking(None,bridge.state)
        self.assertEqual(bridge.stop_stable_ticks,0)
        self.assertTrue(bridge.control_active)

    def test_stop_braking_retains_simulation_timed_acceleration_limits(self):
        bridge=BaseBridge();bridge.stop_requested=True
        bridge.goal={'goal_id':'controlled_stop','token':0,'kind':'hold',
            'position_m':[0.,0.,6.],'yaw_rad':0.}
        state={'timestamp_ns':10_100_000_000,'position_m':[.02,0.,6.],'yaw_rad':.001}
        reference,_=bridge._reference(state)
        bridge.tracker.reset([.3,0.,0.],math.radians(.6),10.)
        def compute():
            return bridge.tracker.compute(state['position_m'],state['yaw_rad'],
                reference['position_m'],reference['velocity_m_s'],reference['yaw_rad'],
                reference['yaw_rate_rad_s'],simulation_time_s(state))
        command=compute()
        np.testing.assert_allclose(command['velocity_enu_m_s'],[.25,0.,0.])
        self.assertAlmostEqual(math.degrees(command['yaw_rate_enu_rad_s']),.4)
        repeated=compute()
        np.testing.assert_array_equal(repeated['velocity_enu_m_s'],command['velocity_enu_m_s'])
        self.assertEqual(repeated['yaw_rate_enu_rad_s'],command['yaw_rate_enu_rad_s'])

    def test_normal_hold_still_tracks_its_fixed_position_and_heading(self):
        from uav_nav.geometry import BoundedYawReference
        bridge=BaseBridge()
        bridge.goal={'goal_id':'hold','token':0,'kind':'hold',
            'position_m':[0.,0.,6.],'yaw_rad':0.}
        bridge.yaw_reference=BoundedYawReference(10.,0.,0.,0.)
        state={'timestamp_ns':11_000_000_000,'position_m':[.22,0.,6.],'yaw_rad':.02}
        reference,identity=bridge._reference(state)
        bridge.tracker.reset([0.,0.,0.],0.,10.9)
        command=bridge.tracker.compute(state['position_m'],state['yaw_rad'],
            reference['position_m'],reference['velocity_m_s'],reference['yaw_rad'],
            reference['yaw_rate_rad_s'],11.)
        self.assertLess(command['velocity_enu_m_s'][0],0.)
        self.assertLess(command['yaw_rate_enu_rad_s'],0.)
        self.assertNotIn('braking_reference',identity)

    def test_configure_fault_never_cancels_parent_hold_before_start_tracking(self):
        bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture()
        bridge.ownership.release();bridge.control_active=False;bridge.control_pending=False
        bridge.mode='read_only';thread.start()
        try:
            deadline=time.monotonic()+.5
            while not bridge.publisher_ready and time.monotonic()<deadline:time.sleep(.002)
            self.assertTrue(bridge.publisher_ready)
            bridge._set_fault('Synthetic configure/map readiness failure')
            result=bridge.stop();time.sleep(.03)
            self.assertTrue(result['control_publisher_quiesced'])
            self.assertFalse(result['physical_stop_confirmed'])
            self.assertEqual(calls,[]);self.assertEqual(cancels,[])
        finally:bridge.shutdown()
        self.assertEqual(cancels,[])

    def test_repeated_stop_does_not_cancel_parent_hold_after_control_handoff(self):
        bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture()
        bridge.control_active=False;bridge.control_pending=False;bridge.mode='stopped'
        bridge.stop_stable_ticks=5;thread.start()
        try:
            first=bridge.stop()
            self.assertTrue(first['control_publisher_quiesced'])
            self.assertFalse(first['ownership_held']);self.assertTrue(first['physical_stop_confirmed'])
            before=len(cancels);self.assertEqual(before,1)
            # The parent now owns its native hold; repeated bridge cleanup must
            # not emit a fresh cancelLastTask on that shared vehicle.
            second=bridge.stop();time.sleep(.04)
            self.assertTrue(second['control_publisher_quiesced'])
            self.assertEqual(len(cancels),before);self.assertEqual(calls,[])
        finally:bridge.shutdown()
        self.assertEqual(len(cancels),before)

    def test_velocity_publisher_serializes_delayed_cancellation_and_keeps_only_latest(self):
        for delay in (.05,.1,.3):
            with self.subTest(delay=delay):
                bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture(delay)
                thread.start();deadline=time.monotonic()+1.05;maximum_pending=0
                try:
                    while time.monotonic()<deadline:
                        queue_velocity(bridge)
                        maximum_pending=max(maximum_pending,bridge.status()['control_publisher']['pending_task_count'])
                        time.sleep(.005)
                    revoke_fixture(bridge)
                    bridge._wait_publisher_quiescence(2.)
                    before=len(calls);time.sleep(.03);self.assertEqual(len(calls),before)
                finally:result=bridge.shutdown()
                self.assertTrue(result['passed'],result);self.assertIsNone(bridge.fault)
                self.assertGreaterEqual(len(calls),3);self.assertLessEqual(maximum_pending,1)
                self.assertEqual({row['thread_id'] for row in calls},{thread.ident})
                self.assertTrue(all(row['args'][3]==1. for row in calls))
                self.assertEqual(closed,[thread.ident]);self.assertTrue(cancels)
                self.assertTrue(all(identity==thread.ident for identity in cancels))
                issued=[row for name,row in records if name=='controls.jsonl']
                completed=[row for name,row in records if name=='control_rpcs.jsonl' and row.get('event')=='completion']
                self.assertEqual(len(issued),len(completed))
                self.assertTrue(any(row['disposition']=='cancelled_for_update' and row['return_value'] is False for row in completed))
                self.assertTrue(all(row['disposition'] in ('completed','cancelled_for_update','cancelled_for_stop') for row in completed))
                sent={row['cancel_id']:row for name,row in records
                      if name=='control_rpcs.jsonl' and row.get('event')=='update_cancel_sent'}
                acknowledged={row['cancel_id']:row for name,row in records
                      if name=='control_rpcs.jsonl' and row.get('event')=='update_cancel_ack'}
                ended={row['sequence']:row for row in completed}
                for update in issued[1:]:
                    identity=update['previous_update_cancel_id']
                    self.assertEqual(update['native_control_protocol'],'serialized_velocity_updates_v1')
                    self.assertIsNone(acknowledged[identity]['error'])
                    self.assertGreaterEqual(update['issued_monotonic_s'],acknowledged[identity]['completed_monotonic_s'])
                    self.assertGreaterEqual(update['issued_monotonic_s'],
                                            ended[sent[identity]['sequence']]['completed_monotonic_s'])
                self.assertTrue(any(row.get('event')=='candidate_overwritten' for _,row in records))
                self.assertGreater(bridge.compute_sequence,len(calls)*2)
                self.assertEqual(len({row['source_compute_sequence'] for row in issued}),len(issued))
                # Absolute slots tolerate receive-loop quantization instead of
                # accumulating a fresh100ms wait after each delayed send.
                self.assertTrue(all(b['issued_monotonic_s']-a['issued_monotonic_s']>=CONTROL_DT_S-.02
                    for a,b in zip(issued,issued[1:])))

    def test_state_worker_compute_deadline_does_not_accumulate_execution_cost(self):
        clock=[0.];computes=[];bridge=BaseBridge();bridge.config={}
        bridge.origin=np.zeros(3);bridge.mode='tracking';bridge.control_active=True
        class Quit:
            def is_set(self):return clock[0]>=1.2
            def wait(self,timeout):clock[0]+=max(0.,timeout)
        bridge.quit=Quit()
        class Client:
            def getMultirotorState(self,**_):
                clock[0]+=.001
                return NS(timestamp=max(1,round(clock[0]*1e9)),landed_state=1,
                    kinematics_estimated=NS(position=vec(0,0,-6),linear_velocity=vec(),
                    orientation=NS(w_val=1.,x_val=0.,y_val=0.,z_val=0.),
                    angular_velocity=vec(),linear_acceleration=vec()))
            def simGetVehiclePose(self,**_):clock[0]+=.001;return NS(position=vec(0,0,-6))
            def isApiControlEnabled(self,**_):return True
            def simGetCollisionInfo(self,**_):return NS(time_stamp=1)
        def compute(*_):computes.append(clock[0]);clock[0]+=.002
        bridge._client=lambda:Client();bridge._close_client=lambda _:None
        bridge._publish_odom=lambda _:None;bridge._log=lambda *_:None
        bridge._execute_tracking=compute
        with patch('uav_nav.bridge.time.monotonic',side_effect=lambda:clock[0]), \
             patch('uav_nav.bridge.time.time_ns',side_effect=lambda:1_000_000_000+round(clock[0]*1e9)):
            bridge._state_control_loop()
        self.assertIsNone(bridge.fault)
        self.assertGreaterEqual(len(computes),12)
        self.assertLessEqual(max(np.diff(computes)),.121)
        self.assertAlmostEqual(float(np.mean(np.diff(computes))),.1,delta=.002)

    def test_update_waits_for_both_cancel_ack_and_task_completion_in_either_order(self):
        for first in ('ack','task'):
            with self.subTest(first=first):
                bridge,thread,records,calls,*_=isolated_publisher_fixture(20.)
                client=bridge._client();queue_velocity(bridge);thread.start()
                try:
                    wait_for_fixture(lambda:len(calls)==1)
                    queue_velocity(bridge,(.2,0.,0.))
                    wait_for_fixture(lambda:len(client.cancel_futures)==1)
                    cancellation=client.cancel_futures[0];old=calls[0]['future']
                    if first=='ack':cancellation.complete(True)
                    else:old.complete(False)
                    queue_velocity(bridge,(.25,0.,0.));time.sleep(.03)
                    self.assertEqual(len(calls),1)
                    self.assertTrue(bridge.publisher_inflight)
                    self.assertIsNone(bridge.fault)
                    # More compute results replace one pending candidate while
                    # the missing receipt holds the native-task boundary.
                    queue_velocity(bridge,(.3,0.,0.))
                    if first=='ack':old.complete(False)
                    else:cancellation.complete(True)
                    wait_for_fixture(lambda:len(calls)==2)
                    self.assertEqual(calls[1]['args'][:3],(0.,.3,0.))
                    control=[row for name,row in records if name=='controls.jsonl'][-1]
                    ack=[row for name,row in records if name=='control_rpcs.jsonl'
                         and row.get('event')=='update_cancel_ack'][0]
                    ended=[row for name,row in records if name=='control_rpcs.jsonl'
                           and row.get('event')=='completion'][0]
                    self.assertEqual(control['previous_update_cancel_id'],ended['update_cancel_id'])
                    self.assertGreaterEqual(control['issued_monotonic_s'],ack['completed_monotonic_s'])
                    self.assertGreaterEqual(control['issued_monotonic_s'],ended['completed_monotonic_s'])
                    self.assertEqual(ended['disposition'],'cancelled_for_update')
                    calls[1]['future'].complete(True)
                finally:
                    for future in client.cancel_futures:future.complete(True)
                    for row in calls:row['future'].complete(True)
                    revoke_fixture(bridge)
                    # Future terminal cancellations must also complete promptly.
                    deadline=time.monotonic()+.2
                    while time.monotonic()<deadline and not bridge._publisher_quiescent_locked():
                        for future in client.cancel_futures:future.complete(True)
                        time.sleep(.002)
                    bridge.shutdown()

    def test_serialized_updates_tolerate_ordinary_ack_and_completion_delays(self):
        for ack_delay,completion_delay in ((.05,.1),(.1,.05),(.1,.3),(.3,.1)):
            with self.subTest(ack_delay=ack_delay,completion_delay=completion_delay):
                bridge,thread,records,calls,*_=isolated_publisher_fixture(ack_delay,
                    completion_delay_s=completion_delay)
                thread.start();deadline=time.monotonic()+.8
                try:
                    while time.monotonic()<deadline:
                        queue_velocity(bridge,(.2,0.,0.));time.sleep(.005)
                        self.assertLessEqual(sum(not row['completed'] for row in bridge.control_tasks.values()),1)
                    self.assertGreaterEqual(len(calls),2)
                    self.assertIsNone(bridge.fault)
                    issued=[row for name,row in records if name=='controls.jsonl']
                    completions={row['sequence']:row for name,row in records
                                 if name=='control_rpcs.jsonl' and row.get('event')=='completion'}
                    acknowledgments={row['cancel_id']:row for name,row in records
                                     if name=='control_rpcs.jsonl' and row.get('event')=='update_cancel_ack'}
                    for current,prior in zip(issued[1:],issued):
                        previous=completions[prior['sequence']]
                        ack=acknowledgments[current['previous_update_cancel_id']]
                        self.assertLessEqual(previous['completed_monotonic_s'],current['issued_monotonic_s'])
                        self.assertLessEqual(ack['completed_monotonic_s'],current['issued_monotonic_s'])
                finally:
                    revoke_fixture(bridge);bridge._wait_publisher_quiescence(2.);bridge.shutdown()

    def test_stop_drains_update_ack_without_reusing_it_as_new_epoch_stop_ack(self):
        for first in ('update','stop'):
            with self.subTest(first=first):
                bridge,thread,records,calls,*_=isolated_publisher_fixture(20.)
                client=bridge._client();queue_velocity(bridge);thread.start()
                try:
                    wait_for_fixture(lambda:len(calls)==1)
                    queue_velocity(bridge)
                    wait_for_fixture(lambda:len(client.cancel_futures)==1)
                    update=client.cancel_futures[0]
                    old_epoch=bridge.control_epoch
                    calls[0]['future'].complete(False)
                    revoke_fixture(bridge)
                    wait_for_fixture(lambda:len(client.cancel_futures)==2)
                    stop=client.cancel_futures[1]
                    if first=='update':update.complete(True)
                    else:stop.complete(True)
                    with self.assertRaises(TimeoutError):bridge._wait_publisher_quiescence(.02)
                    self.assertEqual(len(calls),1)
                    if first=='update':
                        self.assertNotEqual(bridge.cancel_ack_epoch,bridge.control_epoch)
                        stop.complete(True)
                    else:update.complete(True)
                    bridge._wait_publisher_quiescence(.5)
                    self.assertEqual(bridge.cancel_ack_epoch,old_epoch+1)
                    self.assertEqual(len(calls),1)
                    self.assertIsNone(bridge.fault)
                finally:
                    for future in client.cancel_futures:future.complete(True)
                    for row in calls:row['future'].complete(True)
                    revoke_fixture(bridge)
                    deadline=time.monotonic()+.2
                    while time.monotonic()<deadline and not bridge._publisher_quiescent_locked():
                        for future in client.cancel_futures:future.complete(True)
                        time.sleep(.002)
                    bridge.shutdown()

    def test_native_submission_rejects_an_active_task_or_unfinished_update_ack(self):
        bridge=BaseBridge();bridge.control_active=True
        bridge.control_tasks[0]={'completed':False}
        with self.assertRaisesRegex(RuntimeError,'has not fully completed'):
            bridge._send_control(NS(),{})
        bridge.control_tasks[0]['completed']=True
        bridge.update_cancellations['pending']={'completed':False}
        with self.assertRaisesRegex(RuntimeError,'has not fully completed'):
            bridge._send_control(NS(),{})

    def test_update_cancellation_transport_failure_is_not_accepted_as_a_replacement(self):
        bridge,thread,records,calls,*_=isolated_publisher_fixture(20.)
        client=bridge._client();queue_velocity(bridge);thread.start()
        try:
            wait_for_fixture(lambda:len(calls)==1);queue_velocity(bridge)
            wait_for_fixture(lambda:len(client.cancel_futures)==1)
            client.cancel_futures[0].complete(True,error='synthetic cancellation transport error')
            self.assertIn('update cancellation',bridge.fault['reason'])
            calls[0]['future'].complete(False)
            self.assertEqual(len(calls),1)
        finally:
            deadline=time.monotonic()+.2
            while time.monotonic()<deadline and not bridge._publisher_quiescent_locked():
                for future in client.cancel_futures:future.complete(True)
                time.sleep(.002)
            bridge.shutdown()

    def test_update_cancellation_uses_three_second_transport_timeout(self):
        bridge=BaseBridge();bridge._log=lambda *args:None;began=time.monotonic()
        bridge.update_cancellations['pending']={'completed':False,'issued_monotonic_s':began}
        with patch('uav_nav.bridge.time.monotonic',return_value=began+.3):
            bridge._poll_control_tasks()
        self.assertIsNone(bridge.fault)
        with patch('uav_nav.bridge.time.monotonic',return_value=began+3.01):
            bridge._poll_control_tasks()
        self.assertIn('update cancellation exceeded bounded transport timeout',bridge.fault['reason'])

    def test_publisher_deadline_preserves_mean_rate_despite_loop_and_send_cost(self):
        bridge,_,records,_,_,_=isolated_publisher_fixture();clock=[0.];sent=[]
        class Future:
            result=True;error=None
            def attach_callback(self,callback):callback(self)
        class Client:
            def ping(self):return True
            def moveByVelocityAsync(self,*args,**kwargs):
                sent.append(clock[0]);clock[0]+=.004;return Future()
        def pump(*_,**__):
            clock[0]+=.03
            queue_velocity(bridge)
            if clock[0]>=2.05:bridge.quit.set()
        bridge._client=lambda:Client();bridge._close_client=lambda _:None;bridge._pump_rpc_loop=pump
        with patch('uav_nav.bridge.time.monotonic',side_effect=lambda:clock[0]):
            bridge._control_publisher_loop()
        self.assertIsNone(bridge.fault)
        self.assertGreaterEqual(len(sent),20)
        self.assertLess(max(np.diff(sent)),.13)
        self.assertGreater(min(np.diff(sent)),.07)
        self.assertAlmostEqual(float(np.mean(np.diff(sent))),.1,delta=.003)

    def test_unexpected_false_completion_is_an_execution_fault(self):
        bridge,thread,records,calls,*_=isolated_publisher_fixture()
        queue_velocity(bridge);thread.start()
        try:
            deadline=time.monotonic()+.5
            while not calls and time.monotonic()<deadline:time.sleep(.002)
            self.assertEqual(len(calls),1)
            calls[0]['future'].complete(False)
            self.assertIn('Velocity task failed',bridge.fault['reason'])
            self.assertFalse(bridge.control_active);self.assertIsNone(bridge.latest_control_candidate)
            bridge._wait_publisher_quiescence(1.)
            self.assertEqual(len(calls),1)
            completed=[row for name,row in records if name=='control_rpcs.jsonl' and row.get('event')=='completion']
            self.assertEqual(completed[0]['disposition'],'error')
        finally:bridge.shutdown()

    def test_stopping_while_connection_ping_waits_never_publishes_cached_motion(self):
        entered=threading.Event();release=threading.Event()
        bridge,thread,records,calls,*_=isolated_publisher_fixture(ping_gate=(entered,release))
        queue_velocity(bridge);thread.start()
        try:
            self.assertTrue(entered.wait(.5))
            revoke_fixture(bridge);release.set()
            bridge._wait_publisher_quiescence(1.)
            self.assertEqual(calls,[]);self.assertIsNone(bridge.fault)
            self.assertTrue(bridge.status()['control_publisher_quiesced'])
        finally:release.set();bridge.shutdown()

    def test_publisher_discards_stale_candidate_without_using_newer_state_to_refresh_it(self):
        bridge,thread,records,calls,*_=isolated_publisher_fixture()
        queue_velocity(bridge)
        bridge.latest_control_candidate['evidence']['source_state_observed_monotonic_s']-=STATE_FRESH_S+.01
        # The body's latest telemetry is fresh; only the queued computation is old.
        bridge.state['observed_monotonic_s']=time.monotonic();thread.start()
        try:
            deadline=time.monotonic()+.5
            while bridge.latest_control_candidate is not None and time.monotonic()<deadline:time.sleep(.002)
            self.assertEqual(calls,[]);self.assertIsNone(bridge.fault)
            self.assertTrue(any(row.get('event')=='stale_compute_discarded' for _,row in records))
        finally:revoke_fixture(bridge);bridge.shutdown()

    def test_control_completion_deadline_is_transport_plus_task_duration(self):
        bridge=BaseBridge();bridge._log=lambda *args:None
        began=time.monotonic()
        bridge.control_tasks[1]={'completed':False,'issued_monotonic_s':began}
        with patch('uav_nav.bridge.time.monotonic',return_value=began+.3):
            bridge._poll_control_tasks()
        self.assertIsNone(bridge.fault)
        with patch('uav_nav.bridge.time.monotonic',return_value=began+SDK_TRANSPORT_TIMEOUT_S+1.01):
            bridge._poll_control_tasks()
        self.assertIn('transport timeout',bridge.fault['reason'])

    def test_velocity_sdk_arguments_preserve_world_frame_and_native_control_mode(self):
        bridge,thread,records,calls,*_=isolated_publisher_fixture()
        queue_velocity(bridge,(.1,.2,.3),math.radians(1.));thread.start()
        try:
            deadline=time.monotonic()+.5
            while not calls and time.monotonic()<deadline:time.sleep(.002)
            self.assertEqual(calls[0]['args'],(.2,.1,-.3,1.))
            kwargs=calls[0]['kwargs']
            self.assertEqual(kwargs['vehicle_name'],'SimpleFlight')
            self.assertTrue(kwargs['yaw_mode'].is_rate)
            self.assertAlmostEqual(kwargs['yaw_mode'].yaw_or_rate,-1.)
            issued=next(row for name,row in records if name=='controls.jsonl')
            self.assertEqual(issued['sdk_velocity_ned_m_s'],[.2,.1,-.3])
        finally:revoke_fixture(bridge);bridge.shutdown()

    def test_stop_invalidates_queued_motion_before_unified_hold_and_rpc_drain(self):
        entered=threading.Event();release=threading.Event();hold_requested=threading.Event();answer={}
        bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture(ping_gate=(entered,release))
        bridge.state.update(position_m=[0.,0.,6.],yaw_rad=0.,velocity_m_s=[0.,0.,0.],
            body_rates_flu_rad_s=[0.,0.,0.],timestamp_ns=10_000_000_000)
        bridge.tracker.reset([0.,0.,0.],0.,10.)
        logged=bridge._log
        def log(name,row):   # Braking starts where the stop call takes over the control epoch.
            if row.get('event')=='stop_braking_started':hold_requested.set()
            return logged(name,row)
        bridge._log=log
        bridge._queue_control({'velocity_enu_m_s':[.3,0.,0.],'yaw_rate_enu_rad_s':0.},
            {'mode':'tracking'},bridge.state)
        epoch=bridge.control_epoch;thread.start()
        def stop():
            try:answer['result']=bridge.stop()
            except BaseException as exc:answer['error']=exc
        stopping=threading.Thread(target=stop)
        try:
            self.assertTrue(entered.wait(.5));stopping.start();self.assertTrue(hold_requested.wait(.5))
            self.assertGreater(bridge.control_epoch,epoch);self.assertIsNone(bridge.latest_control_candidate)
            release.set()
            for index in range(6):
                if not bridge.control_active:break
                bridge.state.update(observed_monotonic_s=time.monotonic(),timestamp_ns=10_000_000_000+(index+1)*100_000_000)
                bridge._execute_tracking(None,bridge.state);time.sleep(.11)
            stopping.join(timeout=2.)
            self.assertFalse(stopping.is_alive());self.assertNotIn('error',answer)
            self.assertTrue(answer['result']['physical_stop_confirmed'])
            self.assertTrue(answer['result']['control_publisher_quiesced'])
            self.assertFalse(answer['result']['ownership_held'])
            self.assertEqual(bridge.control_epoch,epoch+1)
            self.assertEqual(bridge.cancel_ack_epoch,bridge.control_epoch)
            terminal=[row for name,row in records if name=='control_rpcs.jsonl' and row.get('event')=='cancel_ack']
            self.assertEqual(len(terminal),1)
            self.assertTrue(all(np.linalg.norm(row['args'][:3])==0. for row in calls))
            before=len(calls);time.sleep(.05);self.assertEqual(len(calls),before)
        finally:
            release.set();stopping.join(timeout=1.);revoke_fixture(bridge);bridge.shutdown()

    def test_cancel_ack_is_bound_to_issued_epoch_and_all_cancels_must_drain(self):
        for order in ('old_first','new_first'):
            with self.subTest(order=order):
                bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture(20.)
                revoke_fixture(bridge);thread.start()
                def wait_for(predicate):
                    deadline=time.monotonic()+1.
                    while not predicate() and time.monotonic()<deadline:time.sleep(.002)
                    self.assertTrue(predicate())
                try:
                    wait_for(lambda:bridge.cancel_future is not None)
                    old_epoch=bridge.cancel_epoch;old=bridge.cancel_future
                    bridge._set_fault('Synthetic fault during pending cancellation')
                    wait_for(lambda:bridge.cancel_epoch!=old_epoch)
                    current_epoch=bridge.control_epoch;current=bridge.cancel_future
                    self.assertIsNot(current,old)
                    first,second=(old,current) if order=='old_first' else (current,old)
                    first.complete(True)
                    self.assertFalse(bridge.status()['control_publisher_quiesced'])
                    with self.assertRaises(TimeoutError):bridge._wait_publisher_quiescence(.02)
                    second.complete(True);bridge._wait_publisher_quiescence(.5)
                    self.assertEqual(bridge.cancel_ack_epoch,current_epoch)
                    self.assertTrue(bridge.status()['control_publisher_quiesced'])
                    acknowledgments=[row['control_epoch'] for name,row in records
                        if name=='control_rpcs.jsonl' and row.get('event')=='cancel_ack']
                    self.assertEqual(acknowledgments,[old_epoch,current_epoch]
                        if order=='old_first' else [current_epoch,old_epoch])
                    self.assertEqual(calls,[]);self.assertEqual(len(cancels),2)
                finally:
                    for future in (bridge.cancel_future,locals().get('old')):
                        if future is not None:future.complete(True)
                    bridge.shutdown()

    def test_concurrent_stop_calls_share_generation_anchor_and_confirmation(self):
        bridge,thread,records,calls,closed,cancels=isolated_publisher_fixture()
        bridge.state.update(position_m=[0.,0.,6.],yaw_rad=0.,velocity_m_s=[0.,0.,0.],
            body_rates_flu_rad_s=[0.,0.,0.],timestamp_ns=10_000_000_000)
        bridge.tracker.reset([0.,0.,0.],0.,10.)
        hold_requested=threading.Event();hold_calls=[];results=[];errors=[]
        logged=bridge._log
        def log(name,row):   # Braking starts where the stop call takes over the control epoch.
            if row.get('event')=='stop_braking_started':hold_calls.append(row);hold_requested.set()
            return logged(name,row)
        bridge._log=log
        def stop():
            try:results.append(bridge.stop())
            except BaseException as exc:errors.append(exc)
        workers=[threading.Thread(target=stop) for _ in range(2)]
        epoch=bridge.control_epoch;thread.start()
        try:
            workers[0].start();self.assertTrue(hold_requested.wait(.5))
            deadline=bridge.stop_deadline_monotonic_s;workers[1].start()
            for index in range(6):
                if not bridge.control_active:break
                bridge.state.update(observed_monotonic_s=time.monotonic(),timestamp_ns=10_000_000_000+(index+1)*100_000_000)
                bridge._execute_tracking(None,bridge.state);time.sleep(.05)
            for worker in workers:worker.join(timeout=2.)
            self.assertFalse(errors,errors);self.assertEqual(len(results),2)
            self.assertTrue(all(row['control_publisher_quiesced'] and row['physical_stop_confirmed']
                and not row['ownership_held'] for row in results))
            self.assertEqual(bridge.control_epoch,epoch+1)
            self.assertEqual(bridge.stop_deadline_monotonic_s,deadline)
            self.assertEqual(len(hold_calls),1)
            terminal=[row for name,row in records if name=='control_rpcs.jsonl' and row.get('event')=='cancel_ack']
            self.assertEqual(len(terminal),1)
        finally:
            for worker in workers:
                if worker.ident is not None:worker.join(timeout=1.)
            bridge.shutdown()

    def test_completed_task_memory_is_bounded_while_every_callback_is_recorded(self):
        bridge,_,records,calls,*_=isolated_publisher_fixture()
        client=bridge._client()
        for _ in range(30):
            queue_velocity(bridge)
            candidate=bridge.latest_control_candidate;bridge.latest_control_candidate=None
            future=bridge._send_control(client,candidate);future.complete(True)
        completed=[row for name,row in records if name=='control_rpcs.jsonl' and row.get('event')=='completion']
        self.assertEqual(len(completed),30)
        self.assertEqual({row['sequence'] for row in completed},set(range(30)))
        self.assertLessEqual(len(bridge.control_tasks),8)

    def test_yaw_completion_waits_for_physics_reference_end_even_when_measured_error_is_small(self):
        from uav_nav.geometry import BoundedYawReference
        bridge=BaseBridge();bridge.goal={"goal_id":"turn","kind":"yaw","token":17,
            "position_m":[0,0,6],"yaw_rad":math.pi/6,"accepted_monotonic_s":0.}
        bridge.yaw_reference=BoundedYawReference(10.,0.,0.,math.pi/6,math.radians(.6))
        bridge.yaw_reference.goal_token=17
        end=bridge.yaw_reference.start_s+bridge.yaw_reference.duration_s
        # A finite reference can be within2degrees before its time has ended.
        measured_yaw=bridge.yaw_reference.sample(end-1.)[0]
        bridge.state={"position_m":[0,0,6],"yaw_rad":measured_yaw,"velocity_m_s":[0,0,0],
            "observed_monotonic_s":0.,"timestamp_ns":round((end-1.)*1e9)}
        with patch("uav_nav.bridge.time.monotonic",return_value=10**9),\
                patch("uav_nav.bridge.time.time",side_effect=AssertionError("Wall clock used")):
            early=bridge.status()
            self.assertLess(early["error"]["yaw_rad"],math.radians(2.))
            self.assertFalse(early["progress"]["yaw_reference_complete"])
            self.assertEqual(early["progress"]["yaw_reference_goal_token"],17)
            self.assertEqual(early["progress"]["yaw_reference_end_s"],end)
            self.assertEqual(early["goal"]["goal_id"],"turn")
            self.assertEqual(early["goal"]["token"],17)
            bridge.state["timestamp_ns"]=math.ceil(end*1e9)
            self.assertTrue(bridge.status()["progress"]["yaw_reference_complete"])

    def test_yaw_completion_cannot_reuse_an_old_or_unbound_reference(self):
        from uav_nav.geometry import BoundedYawReference
        bridge=BaseBridge();bridge.goal={"goal_id":"new-turn","kind":"yaw","token":18,
            "position_m":[0,0,6],"yaw_rad":.5,"accepted_monotonic_s":0.}
        bridge.state={"position_m":[0,0,6],"yaw_rad":.5,"observed_monotonic_s":0.,"timestamp_ns":10**12}
        self.assertFalse(bridge.status()["progress"]["yaw_reference_complete"])
        self.assertIsNone(bridge.status()["progress"]["yaw_reference_end_s"])
        bridge.yaw_reference=BoundedYawReference(10.,0.,0.,.5)
        self.assertFalse(bridge.status()["progress"]["yaw_reference_complete"])
        bridge.yaw_reference.goal_token=17
        stale=bridge.status()["progress"]
        self.assertFalse(stale["yaw_reference_complete"])
        self.assertEqual(stale["yaw_reference_goal_token"],17)
        bridge.yaw_reference.goal_token=18
        self.assertTrue(bridge.status()["progress"]["yaw_reference_complete"])
        bridge.goal["kind"]="translation"
        self.assertFalse(bridge.status()["progress"]["yaw_reference_complete"])


    def test_host_clock_and_server_clock_rollback_are_still_errors(self):
        guard=HostObservationClock();guard.observe(10.,1000000000);guard.observe(10.01,1010000000)
        with self.assertRaises(RuntimeError):guard.observe(10.02,1009999999)
        guard=HostObservationClock();guard.observe(10.,1000000000)
        with self.assertRaises(RuntimeError):guard.observe(9.99,1010000000)


    def test_concurrent_connections_never_see_partial_codec_initialization(self):
        from uav_nav import bridge as bridge
        if not (bridge.FAST_MSGPACK_TARGET/'__init__.py').exists():
            self.skipTest('Requires isolated C codec')
        alias='_uav_execution_msgpack';previous=sys.modules.pop(alias,None)
        original=bridge.importlib.util.spec_from_file_location
        def slow_spec(*args,**kwargs):
            spec=original(*args,**kwargs);execute=spec.loader.exec_module
            def delayed(module):
                time.sleep(.02);execute(module)
            spec.loader.exec_module=delayed
            return spec
        try:
            with patch.object(bridge.importlib.util,'spec_from_file_location',side_effect=slow_spec):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    modules=list(pool.map(lambda _:install_fast_rpc_codec(),range(16)))
            self.assertTrue(all(m is modules[0] and m.__version__=='1.0.8' for m in modules))
        finally:
            if previous is not None:sys.modules[alias]=previous


    def test_fast_socket_codec_preserves_legacy_wire_and_incremental_types(self):
        try:
            import msgpack
            import msgpackrpc.transport.tcp as transport
            install_fast_rpc_codec()
        except (ImportError,RuntimeError):self.skipTest("Requires execution C vendor target")
        client=transport.BaseSocket(None,("utf-8","utf-8"))
        value=[0,31,"moveByVelocity",[.1,.2,-.3,1.,0,{"is_rate":True,"yaw_or_rate":-.6},"SimpleFlight"]]
        expected=msgpack.Packer(encoding="utf-8").pack(value)
        self.assertEqual(client._packer.pack(value),expected)
        reply=[1,31,None,{"landmark":"桥梁",7:"integer map key","bytes":b"\x00\xff","float":[1.,-2.,3.5]}]
        packed=msgpack.Packer(encoding="utf-8",use_bin_type=True).pack(reply)
        for i in range(0,len(packed),7):client._unpacker.feed(packed[i:i+7])
        self.assertEqual(list(client._unpacker),[reply])
        self.assertEqual(msgpack.version,(0,5,6))

    def test_real_sdk_fast_codec_roundtrips_legacy_loopback_server(self):
        try:
            import airsim,msgpack
            install_fast_rpc_codec()
        except (ImportError,RuntimeError):self.skipTest("Requires isolated SDK/C codec")
        server=socket.socket();server.bind(("127.0.0.1",0));server.listen(1);server.settimeout(2.)
        port=server.getsockname()[1];received=[];errors=[]
        def echo():
            try:
                connection,_=server.accept();connection.settimeout(2.)
                unpacker=msgpack.Unpacker(encoding="utf-8")
                with connection:
                    while not received:
                        chunk=connection.recv(65536)
                        if not chunk:raise EOFError("Missing RPC request")
                        unpacker.feed(chunk)
                        for request in unpacker:
                            received.append(request)
                            connection.sendall(msgpack.Packer(encoding="utf-8",use_bin_type=True).pack(
                                [1,request[1],None,request[3][0]]))
                            break
            except BaseException as exc:errors.append(exc)
        thread=threading.Thread(target=echo);thread.start()
        client=airsim.MultirotorClient(ip="127.0.0.1",port=port,timeout_value=1)
        value={"camera_name":"front","timestamp":1793455169377747968,
               "depths":[float(i)/100 for i in range(115200)],"unicode":"桥梁"}
        try:
            result=client.client.call("depth_batch_echo",value)
            self.assertEqual(result,value)
            self.assertEqual(received[0][2],"depth_batch_echo")
        finally:BaseBridge._close_client(client);server.close();thread.join(timeout=3.)
        self.assertEqual(errors,[])

    def test_control_pending_clears_only_after_first_actual_publication(self):
        bridge=BaseBridge();bridge.config={}
        bridge.output=Path("/unused");bridge._log=lambda *args:None
        bridge.control_pending=True;bridge.control_active=True;bridge.mode="tracking"
        state={"observed_monotonic_s":time.monotonic(),"landed_state":1,"position_m":[0,0,6],
            "quaternion_wxyz":[1,0,0,0],"yaw_rad":0.,"velocity_m_s":[0,0,0],"body_rates_flu_rad_s":[0,0,0],"timestamp_ns":1}
        bridge.state=state;bridge.goal={"goal_id":"fixture","token":1}
        bridge._reference=lambda *args:({'position_m':[0,0,6],'velocity_m_s':[0,0,0],
            'yaw_rad':0.,'yaw_rate_rad_s':0.},{})
        bridge.tracker.reset([0,0,0],0.,0.)
        bridge._execute_tracking(None,state)
        self.assertIsNotNone(bridge.latest_control_candidate)
        self.assertTrue(bridge.control_pending)
        self.assertIsNone(bridge.last_control)  # computing/queuing is not publication


    def test_duplicate_physics_tick_does_not_refresh_sample_age(self):
        cache=PhysicsTickCache()
        original={"timestamp_ns":100,"observed_monotonic_s":10.,"position_m":[1,2,3]}
        row,fresh=cache.accept(original,10.)
        self.assertTrue(fresh)
        for now in (10.02,10.04,10.08):
            duplicate={"timestamp_ns":100,"observed_monotonic_s":now,"position_m":[99,99,99]}
            row,fresh=cache.accept(duplicate,now)
            self.assertFalse(fresh);self.assertIs(row,original)
            self.assertEqual(row["observed_monotonic_s"],10.)
            self.assertEqual(row["position_m"],[1,2,3])
        with self.assertRaises(TimeoutError):
            cache.accept({"timestamp_ns":100,"observed_monotonic_s":11.001},11.001)

    def test_new_tick_refreshes_once_and_rollback_fails(self):
        cache=PhysicsTickCache();cache.accept({"timestamp_ns":100,"observed_monotonic_s":10.},10.)
        latest={"timestamp_ns":101,"observed_monotonic_s":10.08}
        row,fresh=cache.accept(latest,10.08)
        self.assertTrue(fresh);self.assertIs(row,latest)
        with self.assertRaises(RuntimeError):
            cache.accept({"timestamp_ns":100,"observed_monotonic_s":10.09},10.09)

    def test_startup_overrun_never_creates_immediate_second_poll(self):
        self.assertAlmostEqual(next_periodic_deadline(10.,10.15,.02),10.17)
        self.assertAlmostEqual(next_periodic_deadline(10.,10.005,.02),10.02)
        for delay in (.05,.1,.3):
            now=10.+delay
            following=next_periodic_deadline(10.,now,.1)
            self.assertGreater(following,now)
            if delay>=.1:self.assertGreaterEqual(following-now,.1-1e-9)
        # Normal computation/send overhead retains the original phase.
        self.assertAlmostEqual(next_periodic_deadline(10.,10.004,.1),10.1)


    def test_per_vehicle_control_lock(self):
        a=ControlOwnership("unit-test",os_pid_port(),"SimpleFlight")
        b=ControlOwnership("unit-test",os_pid_port(),"SimpleFlight")
        try:
            a.acquire()
            with self.assertRaises(RuntimeError):b.acquire()
            a.release();b.acquire();b.release()
        finally:a.release();b.release();a.path.unlink(missing_ok=True)

    def test_state_axes_and_angular_body_frame_are_distinct(self):
        k=NS(position=vec(10,20,-3),linear_velocity=vec(1,2,-3),orientation=NS(w_val=1.,x_val=0.,y_val=0.,z_val=0.),
             angular_velocity=vec(.1,.2,.3),linear_acceleration=vec(4,5,6))
        state=NS(kinematics_estimated=k,timestamp=123,landed_state=1)
        row=state_record(state,NS(position=k.position),np.array([10,20,0]),1.,1.01,50)
        np.testing.assert_allclose(row["position_enu_m"],[0,0,3])
        np.testing.assert_allclose(row["velocity_enu_m_s"],[2,1,3])
        np.testing.assert_allclose(row["angular_velocity_flu_rad_s"],[.1,-.2,-.3])
        np.testing.assert_allclose(row["linear_acceleration_enu_m_s2"],[5,4,-6])

    def test_actual_pose_disagreement_rejected(self):
        k=NS(position=vec(),linear_velocity=vec(),orientation=NS(w_val=1.,x_val=0.,y_val=0.,z_val=0.),
             angular_velocity=vec(),linear_acceleration=vec())
        with self.assertRaises(RuntimeError):state_record(NS(kinematics_estimated=k,timestamp=1,landed_state=1),
            NS(position=vec(1,0,0)),np.zeros(3),0.,.01,1)


    def test_no_lifecycle_or_pose_mutation_rpc_calls_in_bridge(self):
        import uav_nav.bridge as module
        calls={n.func.attr for n in ast.walk(ast.parse(Path(module.__file__).read_text()))
               if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
               and not (n.func.attr=='reset' and isinstance(n.func.value,ast.Attribute)
                        and n.func.value.attr=='tracker')}
        self.assertFalse(calls & {"enableApiControl","armDisarm","takeoffAsync","landAsync","simSetVehiclePose","simPause","reset"})

    def test_jsonl_responses_match_request_and_no_unsolicited_events(self):
        class FakeBridge:
            def status(self):return {"mode":"read_only"}
            def shutdown(self):return {"passed":True}
        source=io.StringIO('{"op":"status","id":"one"}\n{"op":"bogus","id":"two"}\n{"op":"shutdown","id":3}\n')
        target=io.StringIO();serve(source,target,FakeBridge())
        messages=[json.loads(x) for x in target.getvalue().splitlines()]
        self.assertEqual([m["id"] for m in messages],["one","two",3])
        self.assertTrue(messages[0]["ok"]);self.assertFalse(messages[1]["ok"])

    def test_empty_unconfigured_shutdown_is_safe(self):
        bridge=BaseBridge();result=bridge.shutdown()
        self.assertTrue(result["passed"]);self.assertEqual(result["control_messages"],0)

    def test_fault_stop_quiesces_and_releases_without_claiming_physical_hover(self):
        bridge,thread,*_=isolated_publisher_fixture();thread.start()
        bridge._set_fault('synthetic state timeout')
        bridge.ownership=ControlOwnership("fault-unit",os_pid_port(),"SimpleFlight")
        try:
            bridge.ownership.acquire()
            bridge.last_control={"issued_monotonic_s":time.monotonic()-.02,"duration_s":.03}
            result=bridge.stop()
            self.assertTrue(result["control_publisher_quiesced"])
            self.assertTrue(result["control_lease_expired"])
            self.assertFalse(result["ownership_held"])
            self.assertFalse(result["physical_stop_confirmed"])
            self.assertEqual(result["fault"]["reason"],"synthetic state timeout")
        finally:
            bridge.shutdown();bridge.ownership.release();bridge.ownership.path.unlink(missing_ok=True)

    def test_stale_state_blocks_tracking(self):
        bridge=BaseBridge();bridge.config={};
        bridge.state={"observed_monotonic_s":time.monotonic()-1.,"landed_state":1}
        with self.assertRaises(RuntimeError):bridge.start_tracking()

    def test_revoked_control_cannot_queue_a_late_result(self):
        bridge=BaseBridge();bridge.mode="fault";bridge.fault={"reason":"state stale"}
        queue_velocity(bridge)
        self.assertIsNone(bridge.latest_control_candidate)
        self.assertEqual(bridge.compute_sequence,0)

    def test_watchdog_revokes_publication_on_stale_state(self):
        bridge=BaseBridge();bridge.config={};bridge.control_active=True
        bridge.mode="tracking";bridge.state={"observed_monotonic_s":time.monotonic()-1}
        bridge._log=lambda *args:None
        thread=threading.Thread(target=bridge._watchdog_loop);thread.start()
        try:
            deadline=time.monotonic()+.3
            while bridge.fault is None and time.monotonic()<deadline:time.sleep(.005)
            self.assertIn("physics state",bridge.fault["reason"])
            self.assertFalse(bridge.control_active)
        finally:bridge.quit.set();thread.join(timeout=1)


    def test_legacy_rpc_transport_timeout_uses_whole_tick_not_fraction(self):
        try:from msgpackrpc.future import Future
        except ImportError:self.skipTest("Legacy AirSim RPC lives in execution environment")
        fractional=Future(None,.25)
        self.assertTrue(fractional.step_timeout())  # first timer tick can be microseconds after creation
        integer=Future(None,SDK_TRANSPORT_TIMEOUT_S)
        for _ in range(SDK_TRANSPORT_TIMEOUT_S):self.assertFalse(integer.step_timeout())
        self.assertTrue(integer.step_timeout())
        self.assertEqual(SDK_TRANSPORT_TIMEOUT_S,3)


def os_pid_port():
    import os
    return os.getpid()+10000


if __name__=="__main__":unittest.main()

"""Navigation coordinator contract tests; these are not simulator evidence."""
import copy
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from uav_nav import navigation as nav
from uav_nav.geometry import BoundedYawReference
from uav_nav.model_ipc import ModelClient
from uav_nav.openfly_actions import VECTORS, decode_details
from test_camera import verified_extrinsics


def config():
    return {'protocol':'model_physical_navigation_v4','instruction':'Fly forward along the road.',
            'image_channel_order':'bgr_as_rgb','inference_timeout_s':60.,'navigation_timeout_s':600.,
            'execution_protocol':'official_step_v1','controller_backend':nav.PROTOCOL,
            'supported_action_ids':[0,1,2,3,4,5,8,9],'decoding_protocol':'official_eval_v1','prompt_protocol':'eval_raw',
            'moving_capture_endpoint':{'host':'127.0.0.1','port':41451,'timeout_s':2.}}


# The least a scenario flight hands the loop: line references and the bridge to start.
EXECUTION={'forward_reference':'line','bridge_command':['bridge']}


def state(position=(0.,0.,6.),yaw=0.,velocity=(0.,0.,0.),rate=(0.,0.,0.)):
    return {'position_m':list(position),'position_ned_m':[position[1],position[0],-position[2]],
        'yaw_rad':yaw,'velocity_m_s':list(velocity),'body_rates_flu_rad_s':list(rate),
        'quaternion_wxyz':[math.cos(yaw/2),0,0,math.sin(yaw/2)],'timestamp_ns':1,
        'observed_monotonic_s':time.monotonic()}


def observation(value):
    yaw=math.pi/2-value['yaw_rad']
    raw=NS(timestamp=value['timestamp_ns'],kinematics_estimated=NS(
        orientation=NS(w_val=math.cos(yaw/2),x_val=0.,y_val=0.,z_val=math.sin(yaw/2)),
        angular_velocity=NS(z_val=-value['body_rates_flu_rad_s'][2])))
    return raw,np.array(value['position_ned_m']),nav.enu_to_ned_vector(value['velocity_m_s'])


def ready_request(owner, action=9, *, captured_state=None, age=0., identity='fixture_0'):
    """Completed synthetic ObservationRequest; exercises its real commit path."""
    measured=state() if captured_state is None else captured_state
    yaw=math.pi/2-measured['yaw_rad']
    raw=VECTORS[action].tolist()
    details=decode_details(raw,protocol='official_eval_v1')
    request=object.__new__(nav.ObservationRequest)
    request.owner=owner;request.out=owner.out;request.index=len(owner.result['decisions'])
    request.event=owner._event;request.request_id=identity;request.prefetched=True
    request.capture_ended=time.monotonic()-age
    request.began=request.capture_ended-.2;request.ready_at=min(time.monotonic(),request.capture_ended+.1)
    request.sample={'pose_after':{'position':dict(zip(('x_val','y_val','z_val'),measured['position_ned_m'])),
        'orientation':{'w_val':math.cos(yaw/2),'x_val':0.,'y_val':0.,'z_val':math.sin(yaw/2)}},
        'checks':{'image_timestamp_increasing':{'timestamp':request.index+1}}}
    request.sample['camera_extrinsics']=verified_extrinsics()
    request.sample['image_response']={
        'camera_position':dict(zip(('x_val','y_val','z_val'),np.asarray(measured['position_ned_m'])+
            [.5*math.cos(yaw),.5*math.sin(yaw),.1])),
        'camera_orientation':request.sample['pose_after']['orientation'].copy(),
        'time_stamp':request.index+1}
    request.images=[str(owner.out/(identity+'.png'))]*3
    request.timestamps=[request.index+1]*3
    request.value={'passed':True,'action_id':action,'raw_action':raw,'action_tokens':[31999]*8,
        'decoding':details,'rounded_action':details['rounded_action'],'inference_s':.2,
        'image_channel_order':owner.config['image_channel_order'],'prompt_protocol':'eval_raw'}
    request.thread=NS(is_alive=lambda:False)
    return request


def mock_commit_receipt(token,goal_id,measured,authorization=None):
    """A synthetic physical switch, never simulator or model evidence."""
    now=time.monotonic()
    return {'committed':True,'receipt':{'goal_token':token,'goal_id':goal_id,'control_epoch':1,
        'committed_monotonic_s':now,'state_at_commit':copy.deepcopy(measured),
        'authorization':authorization,'capture_age_s':0. if authorization is None else now-authorization['capture_ended_monotonic_s'],
        'capture_displacement_m':0.,'capture_yaw_displacement_deg':0.}}


def prepare_goal_fixture(owner,status,on_goal):
    """Expose proposal/commit in scheduling plants without any real RPC."""
    pending=[None];latest=[None];counter=[0]
    def snapshot():
        result=status();latest[0]=result['state'];result['pending_goal']=copy.deepcopy(pending[0]);return result
    def goal(target,index):
        on_goal(target,index);counter[0]+=1
        pending[0]={'phase':'ready','goal':{**copy.deepcopy(target),'token':counter[0],'goal_id':'action_'+str(index)}}
        return counter[0],1
    def request(op,**kwargs):
        if op=='commit_goal':
            value=pending[0];pending[0]=None
            return mock_commit_receipt(value['goal']['token'],value['goal']['goal_id'],latest[0],kwargs.get('authorization'))
        if op=='cancel_goal':pending[0]=None;return {'cancelled':True}
        raise AssertionError(op)
    owner.bridge=NS(request=request)
    return snapshot,goal


class NavigationTests(unittest.TestCase):
    def owner(self, folder, stage='control', execution_config=None):
        owner=nav.Navigation(NS(broken=False),config(),{**EXECUTION,**(execution_config or {})},folder)
        owner.model_used=stage=='navigation'
        owner.out=Path(folder);owner.ground=np.zeros(3)
        owner.bridge=NS(request=lambda *args,**kwargs:{"submitted":True,"goal_token":1,"control_epoch":1})
        owner.observe=lambda:observation(state())
        return owner


    def test_delay_schedule_is_measured_and_bounded(self):
        self.assertEqual(nav.inference_lead_seconds([]),3.0)
        self.assertEqual(nav.inference_lead_seconds([0]),1.5)
        self.assertAlmostEqual(nav.inference_lead_seconds([2.]),2.5)
        self.assertEqual(nav.inference_lead_seconds([100.]),4.)
        with self.assertRaises(ValueError):nav.inference_lead_seconds([float('nan')])


    def test_turn_tail_is_not_complete_merely_because_it_is_slow_and_close(self):
        target=math.radians(30.)
        reference=BoundedYawReference(100.,0.,0.,target,math.radians(.6))
        yaw,rate=reference.sample(reference.start_s+reference.duration_s-.05)
        physical=state(yaw=yaw,rate=(0.,0.,rate))
        current={'decision':{'action_id':2,'index':8},
                 'target':{'position_m':[0.,0.,6.],'yaw_rad':target}}
        snapshot={'goal':{'goal_id':'action_8','kind':'yaw','token':71},
                  'progress':{'yaw_reference_goal_token':71,'yaw_reference_complete':False}}
        # Even a short bounded deceleration tail can satisfy the physical
        # tolerances before the approved reference reaches its endpoint.
        self.assertLess(abs(target-yaw),math.radians(2.))
        self.assertLess(abs(rate),math.radians(.2))
        self.assertFalse(nav.Navigation._settled(current,physical,snapshot))
        self.assertFalse(nav.Navigation._settled(current,physical))
        yaw,rate=reference.sample(reference.start_s+reference.duration_s)
        physical=state(yaw=yaw,rate=(0.,0.,rate))
        snapshot['progress']['yaw_reference_complete']=True
        self.assertTrue(nav.Navigation._settled(current,physical,snapshot))
        for field,value in (('goal_id','action_7'),('token',72)):
            stale=copy.deepcopy(snapshot);stale['goal'][field]=value
            self.assertFalse(nav.Navigation._settled(current,physical,stale))

    def test_initial_map_hold_monitors_motion_for_the_full_ten_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);clock=[0.];reads=[]
            def status():
                reads.append(clock[0]);return {'state':state()}
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status):
                owner._initial_hold()
            self.assertTrue(owner.result['hover_10s_passed'])
            self.assertGreaterEqual(clock[0],10.)
            self.assertGreater(len(reads),190)
            self.assertTrue(owner.result['initial_hover']['passed'])
            self.assertEqual(owner.result['initial_hover']['anchor_enu_m'],[0.,0.,6.])
            with patch.object(owner,'_status',side_effect=[{'state':state()},
                    {'state':state((.21,0.,6.))}]):
                with self.assertRaisesRegex(RuntimeError,'hover drift'):
                    owner._initial_hold()

    def test_initial_handover_transient_restarts_complete_stable_hover_window(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);clock=[0.]
            def status():
                transient=4.<=clock[0]<4.4
                return {'state':state((min(.04,clock[0]*.01),0.,6.),
                    velocity=(0.,0.,.058 if transient else .006))}
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status):
                owner._initial_hold()
            evidence=owner.result['initial_hover']
            self.assertTrue(evidence['passed']);self.assertTrue(owner.result['hover_10s_passed'])
            self.assertEqual(evidence['stable_window_resets'],1)
            self.assertGreaterEqual(evidence['initial_settling_s'],4.4)
            self.assertGreaterEqual(evidence['stable_elapsed_s'],10.)
            self.assertGreaterEqual(clock[0],14.4);self.assertLess(clock[0],14.6)
            self.assertEqual(evidence['maximum_speed_m_s'],.058)
            self.assertAlmostEqual(evidence['maximum_drift_m'],.04)
            self.assertEqual(evidence['speed_limit_m_s'],.05)

    def test_persistent_handover_motion_fails_bounded_twenty_five_seconds(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);clock=[0.]
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=lambda:{'state':state(velocity=(0.,0.,.051))}):
                with self.assertRaisesRegex(TimeoutError,'ten contiguous stable hover seconds within25s'):
                    owner._initial_hold()
            self.assertEqual(clock[0],25.)
            self.assertFalse(owner.result['hover_10s_passed'])
            evidence=owner.result['initial_hover']
            self.assertFalse(evidence['passed']);self.assertEqual(evidence['stable_elapsed_s'],0.)
            self.assertEqual(evidence['maximum_speed_m_s'],.051)
            self.assertIsNone(evidence['stable_started_monotonic_s'])

    def test_a_stopped_forward_settles_through_hover_wobble_but_not_while_yawing(self):
        current={'decision':{'action_id':9,'index':3},'target':{'position_m':[0.,0.,6.],'yaw_rad':0.}}
        wobble=math.radians(.3)
        self.assertTrue(nav.Navigation._settled(current,state(rate=(0.,wobble,0.))))
        self.assertTrue(nav.Navigation._settled(current,state(rate=(wobble,0.,0.))))
        self.assertFalse(nav.Navigation._settled(current,state(rate=(0.,0.,wobble))))
        self.assertFalse(nav.Navigation._settled(current,state(rate=(0.,math.radians(1.1),0.))))
        self.assertFalse(nav.Navigation._settled(current,state(velocity=(.05,0.,0.))))
        # A turn's overshoot peak has zero rate; the heading must come back first.
        self.assertFalse(nav.Navigation._settled(current,state(yaw=math.radians(.9))))
        self.assertTrue(nav.Navigation._settled(current,state(yaw=math.radians(.3))))

    def test_initial_handover_drift_limit_applies_before_speed_has_settled(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);clock=[0.]
            def status():
                return {'state':state((0. if clock[0]==0 else .201,0.,6.),velocity=(0.,0.,.058))}
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status):
                with self.assertRaisesRegex(RuntimeError,'hover drift'):
                    owner._initial_hold()
            self.assertEqual(clock[0],.05)
            self.assertFalse(owner.result['hover_10s_passed'])
            self.assertAlmostEqual(owner.result['initial_hover']['maximum_drift_m'],.201)
            self.assertEqual(owner.result['initial_hover']['anchor_enu_m'],[0.,0.,6.])

    def test_first_model_request_recaptures_after_initial_hold(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            def request(*args,**kwargs):
                self.assertEqual(args,());self.assertEqual(kwargs,{})
                owner.pending=NS()
            with patch.object(owner,'_request',side_effect=request) as called, \
                 patch.object(owner,'_ready',return_value={'action_id':0}), \
                 patch.object(owner,'_status',return_value={'state':state()}), \
                 patch.object(owner,'_accept',return_value={'action_id':0}), \
                 patch.object(owner,'_terminal') as terminal:
                owner._sequence({'old_takeoff_image':True})
            called.assert_called_once_with();terminal.assert_called_once()


    def test_continuation_uses_official_endpoint_not_early_measured_position(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);record={'action_id':9,'index':0}
            owner.result['decisions'].append(record)
            first=owner._begin(record,state())
            next_record={'action_id':1,'index':1};owner.result['decisions'].append(next_record)
            second=owner._begin(next_record,state((7.8,0,6),velocity=(.5,0,0)),previous=first)
            self.assertEqual(first['target']['position_m'],[9,0,6])
            self.assertEqual(second['target']['position_m'],[12,0,6])
            self.assertEqual(owner.result['commanded_distance_m'],0.)  # Proposals are not executed.

    def test_turn_target_keeps_30_degree_cumulative_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);a={'action_id':2,'index':0}
            b={'action_id':2,'index':1};owner.result['decisions']=[a,b]
            first=owner._begin(a,state())
            second=owner._begin(b,state(yaw=math.radians(26)),previous=first)
            self.assertAlmostEqual(second['target']['yaw_rad'],math.radians(60))

    def test_yaw_rate_is_single_execution_setting_with_original_default(self):
        with tempfile.TemporaryDirectory() as folder:
            for execution,expected in (({},2.),({'yaw_rate_deg_s':.75},.75)):
                with self.subTest(execution=execution):
                    owner=self.owner(folder,execution_config=execution);sent=[]
                    owner.bridge=NS(request=lambda op,**kwargs:(sent.append((op,kwargs)) or {"submitted":True,"goal_token":1,"control_epoch":1}))
                    decision={'index':0,'action_id':2};owner.result['decisions']=[decision]
                    current=owner._begin(decision,state())
                    self.assertEqual(owner.yaw_rate_deg_s,expected)
                    self.assertEqual(owner.config['yaw_rate_deg_s'],expected)
                    self.assertEqual(sent[0][1]['yaw_rate_deg_s'],expected)
                    self.assertEqual(sent[0][1]['speed_m_s'],.5)
                    self.assertAlmostEqual(current['target']['yaw_rad'],math.radians(30.))
                    remaining,seconds=owner._remaining(current,
                        state(yaw=math.radians(20.),rate=(0.,0.,math.radians(.3))))
                    self.assertAlmostEqual(math.degrees(remaining),10.)
                    self.assertAlmostEqual(seconds,(10.-.3**2/(2*2.))/expected)

    def test_yaw_rate_rejects_invalid_or_increased_execution_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            for value in (False,0.,-1.,float('nan'),float('inf'),10.01,'0.75'):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError,'yaw_rate_deg_s'):
                        self.owner(folder,execution_config={'yaw_rate_deg_s':value})

    def test_boundary_records_measured_ned_and_speed(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);a={'action_id':1,'index':0};owner.result['decisions']=[a]
            current=owner._begin(a,state());owner._finish(current,state((3,0,6),velocity=(.5,0,0)),'handoff')
            row=owner.result['actions'][0]
            self.assertEqual(row['after_ned_m'],[0,3,-6])
            self.assertEqual(row['target_ned_m'],[0,3,-6])
            self.assertEqual(row['completion'],'handoff')
            self.assertEqual(row['boundary_speed_m_s'],.5)
            self.assertAlmostEqual(row['actual_yaw_deg'],90)

    def test_fallback_stop_cannot_pass_navigation(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner._terminal({'decoding':{'stop_origin':'fallback'}},state())
            self.assertFalse(owner.result['passed'])
            self.assertEqual(owner.result['stop_reason'],'decoder_fallback_stop')
            owner._terminal({'decoding':{'stop_origin':'explicit'}},state())
            self.assertTrue(owner.result['passed'])
            self.assertEqual(owner.result['stop_reason'],'model_explicit_stop')


    def test_budget_rejection_precedes_bridge_goal(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.result['decisions']=[{'executed':True}]*32
            owner.bridge=NS(request=lambda *a,**k:self.fail('must not publish another goal'))
            with self.assertRaises(RuntimeError):owner._begin({'action_id':1,'index':32},state())


    def test_bridge_configuration_has_no_solver_or_thrust_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);messages=[]
            class Bridge:
                def __init__(self,*args):pass
                def request(self,op,**kwargs):messages.append((op,kwargs));return {}
            with patch.object(nav,'BridgeClient',Bridge):
                owner._open(np.zeros(3))
            configured=messages[0][1]['config']
            self.assertEqual(configured['ground_origin_ned_m'],[0.,0.,0.])
            self.assertEqual(configured['airsim_port'],41451)
            self.assertEqual(configured['cruise_speed_m_s'],owner.cruise_speed_m_s)
            for key in ('solver_command','mpc_configure','thrust_calibration'):
                self.assertNotIn(key,configured)


    def test_cleanup_stops_bridge_then_shutdown_even_after_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);calls=[]
            class Bridge:
                def request(self,op,**kwargs):calls.append(op);return {'control_active':False}
                def close(self):calls.append('shutdown');return {'passed':True}
            def opened(_):owner.bridge=Bridge();raise RuntimeError('configure fixture failure')
            owner._open=opened
            with self.assertRaises(RuntimeError):owner.run(call=None,observe=None,wait_for=None,capture=None,
                set_phase=lambda _:None,airsim=None,out=folder,first_sample={},ground_origin_ned_m=[0,0,0])
            self.assertEqual(calls,['stop','shutdown'])
            self.assertFalse(owner.result['passed'])

    def test_line_actions_start_on_the_approved_endpoint_of_the_settled_action_before(self):
        """A synthetic bridge that settles 0.1 m off each target; tests anchoring, not flight."""
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,execution_config={'forward_reference':'line','yaw_rate_deg_s':4.5,
                'cruise_speed_m_s':1.,'bridge_config':{'max_speed_m_s':1.3}})
            self.assertEqual(owner.speed_envelope_m_s,1.6)
            goals=[]
            class Plant:
                now=0.;token=0;pending=None;target=None
                p=np.array([0.,0.,6.]);yaw=0.
                def sleep(self,dt):self.now+=dt
                def request(self,op,**kwargs):
                    if op=='goal':
                        goals.append(kwargs)
                        self.token+=1;self.pending={'goal':{**kwargs,'token':self.token},'phase':'ready'}
                        return {'submitted':True,'goal_token':self.token,'control_epoch':1}
                    if op=='commit_goal':
                        self.target=self.pending['goal'];self.pending=None
                        receipt=mock_commit_receipt(self.token,self.target['goal_id'],state(self.p,self.yaw))
                        self.p=np.asarray(self.target['position_m'])+[.06,-.08,0.]
                        self.yaw=self.target['yaw_rad']+math.radians(.3)
                        return receipt
                    if op=='status':
                        goal=None if self.target is None else {
                            'goal_id':self.target['goal_id'],'kind':self.target['kind'],'token':self.token}
                        return {'fault':None,'state_age_s':0.,'pending_goal':self.pending,'goal':goal,
                            'progress':{'yaw_reference_goal_token':self.token,'yaw_reference_complete':True},
                            'state':state(self.p,self.yaw)}
                    raise AssertionError(op)
            plant=Plant();owner.bridge=plant
            owner.observe=lambda:observation(state(plant.p,plant.yaw))
            with patch.object(nav.time,'monotonic',side_effect=lambda:plant.now), \
                 patch.object(nav.time,'sleep',side_effect=plant.sleep):
                owner._sequence({},[1,2,1,0])   # Official scale: 3 m forward, 30 deg turn.
            self.assertTrue(owner.result['passed'])
            self.assertEqual([goal['kind'] for goal in goals],['line','yaw','line'])
            self.assertEqual(goals[0]['origin_m'],[0.,0.,6.])   # Nothing completed yet: the measured start.
            self.assertNotIn('origin_m',goals[1])
            np.testing.assert_allclose(goals[1]['position_m'],[3.,0.,6.])
            self.assertAlmostEqual(goals[1]['yaw_rad'],math.radians(30.))
            np.testing.assert_allclose(goals[2]['origin_m'],[3.,0.,6.])
            np.testing.assert_allclose(goals[2]['position_m'],
                [3.+3*math.cos(math.radians(30.)),3*math.sin(math.radians(30.)),6.])


    def test_a_line_refused_for_not_being_at_rest_is_proposed_again(self):
        """A synthetic bridge whose first proposal is refused; tests the retry, not flight."""
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,execution_config={'forward_reference':'line','cruise_speed_m_s':1.,
                'bridge_config':{'max_speed_m_s':1.3}})
            goals=[];cancelled=[]
            class Plant:
                now=0.;token=0;pending=None;target=None
                p=np.array([0.,0.,6.]);yaw=0.
                def sleep(self,dt):self.now+=dt
                def request(self,op,**kwargs):
                    if op=='goal':
                        goals.append(kwargs);self.token+=1
                        refused=len(goals)==1
                        self.pending={'goal':{**kwargs,'token':self.token},'phase':'rejected' if refused else 'ready',
                            **({'reason':'line_start_requires_rest_on_its_origin'} if refused else {})}
                        return {'submitted':True,'goal_token':self.token,'control_epoch':1}
                    if op=='cancel_goal':cancelled.append(kwargs);self.pending=None;return {'cancelled':True}
                    if op=='commit_goal':
                        self.target=self.pending['goal'];self.pending=None
                        receipt=mock_commit_receipt(self.token,self.target['goal_id'],state(self.p,self.yaw))
                        self.p=np.asarray(self.target['position_m'],dtype=float)
                        return receipt
                    if op=='status':
                        goal=None if self.target is None else {
                            'goal_id':self.target['goal_id'],'kind':self.target['kind'],'token':self.token}
                        return {'fault':None,'state_age_s':0.,'pending_goal':self.pending,'goal':goal,
                            'progress':{},'state':state(self.p,self.yaw)}
                    raise AssertionError(op)
            plant=Plant();owner.bridge=plant
            owner.observe=lambda:observation(state(plant.p,plant.yaw))
            with patch.object(nav.time,'monotonic',side_effect=lambda:plant.now), \
                 patch.object(nav.time,'sleep',side_effect=plant.sleep):
                owner._sequence({},[1,0])
            self.assertTrue(owner.result['passed'])
            self.assertEqual(len(goals),2)
            self.assertEqual(goals[0]['position_m'],goals[1]['position_m'])
            self.assertEqual(cancelled[0]['reason'],'line_start_requires_rest_on_its_origin')
            self.assertNotIn('rejected_goals',owner.result)

    def test_stop_after_a_line_waits_for_the_vehicle_to_be_still_before_the_terminal_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,execution_config={'forward_reference':'line'})
            speeds=iter([.045,.035,.02,.02,.02,.02,.02]);clock=[0.];seen=[]
            def request(op):
                sample=state(velocity=(next(speeds),0.,0.));sample['observed_monotonic_s']=clock[0]
                seen.append(sample['velocity_m_s'][0])
                return {'state':sample,'state_age_s':0.,'fault':None}
            owner.bridge=NS(request=request);owner.observe=None
            def sleep(dt):clock[0]+=dt
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=sleep):
                rested=owner._at_rest(state(velocity=(.05,0.,0.)))
            self.assertEqual(seen,[.045,.035,.02,.02,.02])   # Three still samples in a row.
            self.assertEqual(rested['velocity_m_s'][0],.02)
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=sleep):
                owner.bridge=NS(request=lambda op:{'state':{**state(velocity=(.1,0.,0.)),'observed_monotonic_s':clock[0]},
                    'state_age_s':0.,'fault':None})
                began=clock[0];moving=owner._at_rest(state())
            self.assertEqual(moving['velocity_m_s'][0],.1)   # Bounded: the terminal check decides.
            self.assertAlmostEqual(clock[0]-began,5.,delta=.1)

    def test_scripted_sequence_continues_matching_forward_and_stops_for_turn(self):
        """A synthetic execution bridge tests scheduling, not flight quality."""
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder)
            class Plant:
                now=0.
                token=0
                p=np.array([0.,0.,6.]);yaw=0.
                velocity=np.zeros(3);rates=np.zeros(3);target=None
                def sleep(self,dt):
                    self.now+=dt;self.velocity=np.zeros(3);self.rates=np.zeros(3)
                    if self.target is None:return
                    delta=np.asarray(self.target['position_m'])-self.p
                    distance=np.linalg.norm(delta)
                    if distance>.000001:
                        speed=min(.5,distance/dt);self.velocity=delta/distance*speed
                        self.p+=self.velocity*dt
                    angle=nav.wrap_radians(self.target['yaw_rad']-self.yaw)
                    if abs(angle)>.000001:
                        rate=np.clip(angle/dt,-math.radians(2),math.radians(2))
                        self.yaw+=rate*dt;self.rates[2]=rate
                pending=None
                def request(self,op,**kwargs):
                    if op=='goal':
                        self.token+=1;self.pending={'goal':{**kwargs,'token':self.token},'phase':'ready'}
                        return {'submitted':True,'goal_token':self.token,'control_epoch':1}
                    if op=='commit_goal':
                        self.target=self.pending['goal'];self.pending=None
                        return mock_commit_receipt(self.token,self.target['goal_id'],state(self.p,self.yaw,self.velocity,self.rates))
                    if op=='status':
                        goal=None if self.target is None else {
                            'goal_id':self.target['goal_id'],'kind':self.target['kind'],'token':self.token}
                        complete=bool(goal and goal['kind']=='yaw' and
                            abs(nav.wrap_radians(self.target['yaw_rad']-self.yaw))<1e-6)
                        return {'fault':None,'state_age_s':0.,'pending_goal':self.pending,
                            'goal':goal,'progress':{'yaw_reference_goal_token':self.token,
                                                  'yaw_reference_complete':complete},
                            'state':state(self.p,self.yaw,self.velocity,self.rates)}
                    raise AssertionError(op)
            plant=Plant();owner.bridge=plant
            owner.observe=lambda:observation(state(plant.p,plant.yaw,plant.velocity,plant.rates))
            with patch.object(nav.time,'monotonic',side_effect=lambda:plant.now), \
                 patch.object(nav.time,'sleep',side_effect=plant.sleep), \
                 patch.object(owner,'_after_action_boundary',wraps=owner._after_action_boundary) as boundaries:
                owner._sequence({},[1,1,2,0])
            self.assertTrue(owner.result['passed'])
            self.assertEqual(owner.result['forward_handoffs'],1)
            self.assertEqual(owner.result['completed_actions'],3)
            self.assertEqual([a['completion'] for a in owner.result['actions']],['handoff','stopped','stopped'])
            self.assertAlmostEqual(owner.result['actions'][0]['boundary_speed_m_s'],.5)
            self.assertLess(np.linalg.norm(plant.velocity),.04)
            self.assertAlmostEqual(plant.yaw,math.radians(30))
            self.assertEqual(boundaries.call_count,3)
            self.assertEqual(boundaries.call_args_list[0].kwargs['successor']['decision']['index'],1)
            self.assertEqual([call.args[0]['decision']['index'] for call in boundaries.call_args_list],[0,1,2])


    def test_forward_handoff_uses_progress_plane_not_an_optimizer_hard_waypoint(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);a={'index':0,'action_id':1};owner.result['decisions']=[a]
            current=owner._begin(a,state())
            with self.assertRaisesRegex(RuntimeError,'plane'):owner._finish(current,state((2.8,0,6)),'handoff')
            with self.assertRaisesRegex(RuntimeError,'plane'):owner._finish(current,state((2.999999,0,6)),'handoff')
            self.assertEqual(owner.result['completed_actions'],0)
            with self.assertRaises(RuntimeError):owner._finish(current,state((3,0,6),yaw=.1),'handoff')
            owner._finish(current,state((3,.2,6),velocity=(.3,0,0)),'handoff')
            self.assertEqual(owner.result['completed_actions'],1)

    def test_turn_handoff_requires_full_signed_angle_on_both_sides_of_wrap(self):
        for action,start in ((2,170.),(3,-170.)):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as folder:
                owner=self.owner(folder);decision={'index':0,'action_id':action}
                owner.result['decisions']=[decision]
                current=owner._begin(decision,state(yaw=math.radians(start)))
                sign=1. if action==2 else -1.;target=current['target']['yaw_rad']
                for missing in (math.radians(.49),1e-6):
                    before=state(yaw=nav.wrap_radians(target-sign*missing))
                    with self.assertRaisesRegex(RuntimeError,'angle'):
                        owner._finish(current,before,'handoff')
                self.assertEqual(owner.result['completed_actions'],0)
                with self.assertRaisesRegex(RuntimeError,'completion tolerance'):
                    owner._finish(current,state((.151,0.,6.),yaw=target),'handoff')
                owner._finish(current,state(yaw=nav.wrap_radians(target)),'handoff')
                self.assertEqual(owner.result['completed_actions'],1)

    def test_handoff_allows_only_numerical_signed_crossing_epsilon(self):
        for action in (1,2,3):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as folder:
                owner=self.owner(folder);decision={'index':0,'action_id':action}
                owner.result['decisions']=[decision]
                current=owner._begin(decision,state())
                if action==1:sample=state((3.-5e-9,0.,6.))
                else:
                    sign=1. if action==2 else -1.
                    sample=state(yaw=current['target']['yaw_rad']-sign*5e-9)
                owner._finish(current,sample,'handoff')
                self.assertEqual(owner.result['completed_actions'],1)

    def test_boundary_log_distinguishes_approved_origin_from_actual_handoff_pose(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder)
            previous=owner._begin({'index':0,'action_id':9},state())
            before=state((8.96,.4,6),yaw=.01)
            current=owner._begin({'index':1,'action_id':1},before,previous=previous)
            owner._finish(current,state((12,.3,6),velocity=(.3,0,0)),'handoff')
            row=owner.result['actions'][0]
            self.assertEqual(row['origin_ned_m'],[0.,9.,-6.])
            self.assertEqual(row['before_ned_m'],[.4,8.96,-6.])
            self.assertEqual(row['target_ned_m'],[0.,12.,-6.])
            self.assertAlmostEqual(row['origin_yaw_ned_deg'],90.)
            self.assertNotEqual(row['origin_yaw_ned_deg'],row['before_yaw_deg'])
            self.assertAlmostEqual(row['target_error_m'],.3)

    def test_capture_yaw_drift_discards_without_committing_history(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner)
            self.assertIsNone(owner._accept(state(yaw=math.radians(10))))
            self.assertEqual(owner.history,[]);self.assertEqual(owner.timestamps,[])
            self.assertEqual(owner.result['decisions'],[])
            self.assertIsNone(owner.pending)
            self.assertAlmostEqual(owner.result['discarded_observations'][0]['capture_yaw_displacement_deg'],10.)

    def test_acceptance_rechecks_state_after_parent_rpc_delay(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');stale=state()
            stale['observed_monotonic_s']-=.3
            with self.assertRaisesRegex(RuntimeError,'fresh original physics'):
                owner._accept(stale)

    def test_ready_result_does_not_commit_until_actual_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner,9,age=3.,identity='ready_not_authorized')
            self.assertEqual(owner._ready()['action_id'],9)
            self.assertEqual(owner.history,[]);self.assertEqual(owner.timestamps,[])
            self.assertEqual(owner.result['decisions'],[])
            decision=owner._accept(state())
            self.assertEqual(decision['ipc_request_id'],'ready_not_authorized')
            self.assertEqual(owner.history,[str(owner.out/'ready_not_authorized.png')])
            self.assertEqual(owner.timestamps,[1]);self.assertEqual(len(owner.result['decisions']),1)
            self.assertGreaterEqual(decision['authorization_image_age_s'],3.)
            self.assertIsNone(owner.pending)

    def test_cached_result_older_than_eight_seconds_is_discarded_not_executed(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner,0,age=30.,identity='old_stop')
            self.assertEqual(owner._ready()['action_id'],0)
            self.assertIsNone(owner._accept(state()))
            self.assertEqual(owner.result['decisions'],[])
            self.assertEqual(owner.history,[]);self.assertEqual(owner.timestamps,[])
            discarded=owner.result['discarded_observations']
            self.assertEqual(len(discarded),1)
            self.assertEqual(discarded[0]['request_id'],'old_stop')
            self.assertFalse(discarded[0]['accepted']);self.assertFalse(discarded[0]['executed'])
            self.assertGreaterEqual(discarded[0]['capture_age_s'],30.)
            self.assertTrue((owner.out/'discarded_observations.jsonl').is_file())

    def test_authorization_rechecks_capture_position_and_keeps_boundary(self):
        for displacement,accepted in ((2.5,True),(2.501,False)):
            with self.subTest(displacement=displacement), tempfile.TemporaryDirectory() as folder:
                owner=self.owner(folder,'navigation')
                owner.pending=ready_request(owner)
                decision=owner._accept(state((displacement,0.,6.)))
                self.assertEqual(decision is not None,accepted)
                self.assertEqual(len(owner.history),int(accepted))

    def test_authorization_uses_image_position_not_later_pose_rpc(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner)
            # The later RPC moved 8cm toward the current position; using it
            # would incorrectly approve a 2.51m image displacement as 2.43m.
            owner.pending.sample['pose_after']['position']['x_val']=.08
            self.assertIsNone(owner._accept(state((0.,2.51,6.))))
            self.assertAlmostEqual(owner.result['discarded_observations'][0]['capture_displacement_m'],2.51)
            self.assertEqual(owner.history,[])

    def test_authorization_uses_same_image_heading_as_image_position(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner)
            delayed_yaw=math.radians(98.)
            owner.pending.sample['pose_after']['orientation']={
                'w_val':math.cos(delayed_yaw/2),'x_val':0.,'y_val':0.,'z_val':math.sin(delayed_yaw/2)}
            # Image heading was 90deg NED; the later RPC reads98deg, while
            # actual heading99deg. Only the image-time9deg fails correctly.
            self.assertIsNone(owner._accept(state(yaw=math.radians(-9.))))
            self.assertAlmostEqual(owner.result['discarded_observations'][0]['capture_yaw_displacement_deg'],9.)
            self.assertEqual(owner.history,[])

    def test_discarded_retry_uses_new_identity_and_folder_without_consuming_index(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');owner.capture_moving=lambda _:None;created=[]
            def request(*args,**kwargs):
                created.append((args,kwargs));return NS(schedule_context=None)
            with patch.object(nav,'ObservationRequest',side_effect=request):
                owner._request()
                with self.assertRaisesRegex(RuntimeError,'Only one'):
                    owner._request()
                owner.pending=None
                owner._request(context={'reason':'stale_at_authorization'})
            self.assertEqual([x[0][2] for x in created],[0,0])
            self.assertNotEqual(created[0][1]['request_id'],created[1][1]['request_id'])
            self.assertNotEqual(created[0][1]['folder'],created[1][1]['folder'])
            self.assertEqual(owner.history,[]);self.assertEqual(owner.result['decisions'],[])

    def test_offline_teacher_context_precedes_capture_and_owns_separate_snapshots(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');owner.capture_moving=lambda _:None
            source={'current_action':{'index':0,'action_id':1},
                    'current_approved_target':{'position_m':[3.,0.,6.]}}
            received=[]
            def teacher_context(value):
                received.append(copy.deepcopy(value))
                if value is not None:value['current_approved_target']['position_m'][0]=999.
            owner.worker=NS(model_used=False,set_navigation_context=teacher_context)
            def request(*args,**kwargs):
                self.assertEqual(len(received),len(created)+1)
                created.append(kwargs)
                return NS()
            created=[]
            with patch.object(nav,'ObservationRequest',side_effect=request):
                owner._request(context=source)
                self.assertEqual(source['current_approved_target']['position_m'][0],3.)
                self.assertEqual(owner.pending.schedule_context,source)
                source['current_approved_target']['position_m'][0]=123.
                self.assertEqual(owner.pending.schedule_context['current_approved_target']['position_m'][0],3.)
                owner.pending=None
                owner._request()
            self.assertEqual(received[0]['current_approved_target']['position_m'][0],3.)
            self.assertIsNone(received[1])
            self.assertIsNone(owner.pending.schedule_context)
            self.assertNotIn('context',created[0])
            self.assertNotIn('current_approved_target',created[0])

    def test_model_worker_never_receives_teacher_execution_context(self):
        for declared in (True,None,0):
            with self.subTest(model_used=declared), tempfile.TemporaryDirectory() as folder:
                owner=self.owner(folder,'navigation');owner.capture_moving=lambda _:None
                owner.worker=NS(set_navigation_context=Mock())
                if declared is not None:owner.worker.model_used=declared
                with patch.object(nav,'ObservationRequest',return_value=NS()):
                    owner._request(context={'current_approved_target':{'position_m':[1,2,3]}})
                owner.worker.set_navigation_context.assert_not_called()

    def test_preview_context_separates_approved_target_and_actual_trigger_state(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            current=owner._begin({'index':4,'action_id':9},state())
            actual=state((7.8,0.,6.),velocity=(.3,0.,0.))
            context=owner._observation_context(current,actual,1.2,4.)
            self.assertEqual(context['current_action'],{'index':4,'action_id':9})
            self.assertEqual(context['current_approved_target']['position_m'],[9.,0.,6.])
            self.assertEqual(context['state_at_trigger']['position_m'],[7.8,0.,6.])
            self.assertEqual(context['ground_origin_ned_m'],[0.,0.,0.])
            self.assertEqual(context['remaining_distance_m_or_angle_rad'],1.2)
            actual['position_m'][0]=100.
            current['target']['position_m'][0]=100.
            self.assertEqual(context['state_at_trigger']['position_m'][0],7.8)
            self.assertEqual(context['current_approved_target']['position_m'][0],9.)


    def test_waiting_validation_does_not_replace_the_actual_authorization_check(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[100.]
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                owner.pending=ready_request(owner,9,age=1.,identity='waiting_then_expired')
                self.assertIsNotNone(owner._validate_candidate(state(),
                    validation_context='waiting_for_current_primitive'))
                self.assertEqual(owner.history,[]);self.assertEqual(owner.result['decisions'],[])
                clock[0]+=7.1
                self.assertIsNone(owner._accept(state()))
            self.assertEqual(owner.history,[]);self.assertEqual(owner.result['decisions'],[])
            self.assertEqual(owner.result['discarded_observations'][0]['validation_context'],'authorization')

    def test_waiting_validation_uses_the_original_position_and_yaw_limits(self):
        for sample in (state((2.501,0.,6.)),state(yaw=math.radians(8.001))):
            with self.subTest(sample=sample), tempfile.TemporaryDirectory() as folder:
                owner=self.owner(folder,'navigation')
                owner.pending=ready_request(owner,9,captured_state=state())
                self.assertIsNone(owner._validate_candidate(sample,
                    validation_context='waiting_for_current_primitive'))
                self.assertIsNone(owner.pending)
                self.assertEqual(owner.history,[]);self.assertEqual(owner.timestamps,[])
                self.assertEqual(owner.result['decisions'],[])
                self.assertEqual(owner.result['discarded_observations'][0]['reason'],
                                 'stale_at_authorization')

    def test_status_reloads_physics_aged_during_rpc_without_retimestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.observe=None;clock=[10.];reads=[]
            old=state();old['observed_monotonic_s']=9.982
            new=state();new['timestamp_ns']=2;new['observed_monotonic_s']=10.085
            original=copy.deepcopy(old)
            def request(op):
                self.assertEqual(op,'status');reads.append(op)
                if len(reads)==1:
                    clock[0]=10.29
                    # Bridge reported18ms, but transport made this308ms old.
                    return {'state':old,'state_age_s':.018,'fault':None}
                return {'state':new,'state_age_s':.005,'fault':None}
            owner.bridge=NS(request=request)
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                actual=owner._status()
            self.assertIs(actual['state'],new)
            self.assertEqual(len(reads),2)
            self.assertEqual(old,original)
            self.assertEqual(new['observed_monotonic_s'],10.085)

    def test_status_reloads_when_native_observation_consumes_sample_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);clock=[10.];reads=[];monitors=[]
            old=state();old['observed_monotonic_s']=10.
            new=state();new['timestamp_ns']=2;new['observed_monotonic_s']=10.305
            def request(op):
                reads.append(op)
                return {'state':old if len(reads)==1 else new,'state_age_s':0.,'fault':None}
            def observe():
                monitors.append(clock[0]);clock[0]+=.31
                return observation(old)
            owner.bridge=NS(request=request);owner.observe=observe
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                actual=owner._status()
            self.assertIs(actual['state'],new)
            self.assertEqual(reads,['status','status'])
            self.assertEqual(monitors,[10.])
            self.assertEqual(old['observed_monotonic_s'],10.)

    def test_status_persistently_stale_sample_fails_after_three_real_reads(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.observe=None;reads=[]
            old=state();old['observed_monotonic_s']=9.7;original=copy.deepcopy(old)
            def request(op):
                reads.append(op)
                return {'state':old,'state_age_s':0.,'fault':None}
            owner.bridge=NS(request=request)
            with patch.object(nav.time,'monotonic',return_value=10.):
                with self.assertRaisesRegex(RuntimeError,'fresh original physics'):
                    owner._status()
            self.assertEqual(reads,['status']*3)
            self.assertEqual(old,original)

    def test_status_retries_only_age_and_rejects_fault_or_invalid_envelope_immediately(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.observe=None
            for case in ('fault','nonfinite_position','height','speed','future_stamp','invalid_age'):
                with self.subTest(case=case):
                    sample=state();sample['observed_monotonic_s']=10.
                    status={'state':sample,'state_age_s':0.,'fault':None};reads=[]
                    if case=='fault':status['fault']={'reason':'sensor_fault'}
                    elif case=='nonfinite_position':sample['position_m'][0]=float('nan')
                    elif case=='height':sample['position_m'][2]=.7
                    elif case=='speed':sample['velocity_m_s'][0]=.8
                    elif case=='future_stamp':sample['observed_monotonic_s']=10.01
                    else:status['state_age_s']=float('nan')
                    def request(op):reads.append(op);return status
                    owner.bridge=NS(request=request)
                    with patch.object(nav.time,'monotonic',return_value=10.):
                        with self.assertRaises(RuntimeError):owner._status()
                    self.assertEqual(reads,['status'])

    def test_ready_candidate_refreshes_geometry_before_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[10.]
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                owner.pending=ready_request(owner,1,captured_state=state())
                proposal=owner._begin({'index':0,'action_id':1},state())
                self.assertEqual(owner.result['decisions'],[])
                self.assertEqual(owner.history,[])
                fresh=state((.06,0.,6.));fresh['timestamp_ns']=3
                clock[0]=10.12;fresh['observed_monotonic_s']=10.12
                owner.bridge=NS(request=lambda op,**kw:mock_commit_receipt(proposal['goal_token'],'action_0',fresh,kw.get('authorization')))
                committed=owner._commit(proposal,fresh)
            self.assertEqual(committed['before']['timestamp_ns'],3)
            self.assertEqual(owner.result['decisions'][0]['execution_authorization_receipt']['state_at_commit']['timestamp_ns'],3)
            self.assertEqual(len(owner.history),1)
            self.assertEqual(owner.result['commanded_distance_m'],3.)

    def test_timely_commit_is_recorded_after_delayed_parent_ack_without_reauthorizing(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[100.]
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                owner.pending=ready_request(owner,1,captured_state=state(),age=7.9)
                proposal=owner._begin({'index':0,'action_id':1},state())
                def commit(op,**kwargs):
                    self.assertEqual(op,'commit_goal')
                    receipt=mock_commit_receipt(proposal['goal_token'],'action_0',state(),kwargs['authorization'])
                    clock[0]=100.4  # Transport ACK is late; actual authority was granted at100.
                    return receipt
                owner.bridge=NS(request=commit)
                result=owner._commit(proposal,state())
            decision=owner.result['decisions'][0]
            self.assertTrue(decision['executed'])
            self.assertEqual(decision['authorized_monotonic_s'],100.)
            self.assertAlmostEqual(decision['authorization_image_age_s'],7.9)
            self.assertEqual(decision['commit_ack_received_monotonic_s'],100.4)
            self.assertEqual(result['commit_receipt']['goal_token'],proposal['goal_token'])
            self.assertEqual(len(owner.history),1)

    def test_failure_after_actual_commit_records_execution_and_never_retries_as_unexecuted(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation')
            owner.pending=ready_request(owner,1,captured_state=state())
            proposal=owner._begin({'index':0,'action_id':1},state())
            def failed(op,**kwargs):
                self.assertEqual(op,'commit_goal')
                return {**mock_commit_receipt(proposal['goal_token'],'action_0',state(),kwargs['authorization']),
                    'fault':{'reason':'native activate publication failure'}}
            owner.bridge=NS(request=failed)
            with self.assertRaisesRegex(RuntimeError,'after actual goal authorization'):
                owner._commit(proposal,state())
            self.assertIsNone(owner.pending)
            self.assertEqual(len(owner.history),1)
            self.assertTrue(owner.result['decisions'][0]['executed'])
            self.assertEqual(owner.result['completed_actions'],0)
            self.assertEqual(owner.result['commanded_distance_m'],3.)
            self.assertEqual(owner.result['discarded_observations'],[])


    def test_parent_read_only_monitor_is_called_at_ten_hz(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);reads=[];clock=[0.]
            owner.observe=lambda:reads.append(clock[0]) or observation(state())
            owner.bridge=NS(request=lambda *a,**k:{'state':state(),'state_age_s':0.,'fault':None})
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]):
                owner._status();clock[0]=.05;owner._status();clock[0]=.11;owner._status()
            self.assertEqual(reads,[0.,.11])

    def test_quiesced_bridge_gets_native_hold_before_background_close(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.result['passed']=True;events=[]
            release=threading.Event();main_thread=threading.get_ident();reads=[]
            class Future:
                result=None;error=None
                def get(self):events.append('hold_get');return self.result
            future=Future()
            class Bridge:
                def request(self,op,**kwargs):
                    events.append(op)
                    return {'control_publisher_quiesced':True,'mode':'stopped',
                        'control_active':False,'ownership_held':False,'control_lease_expired':True}
                def close(self):
                    self_thread=threading.get_ident()
                    if self_thread==main_thread:raise AssertionError('close blocks SDK thread')
                    events.append('close_start')
                    if not release.wait(2):raise AssertionError('native monitoring stalled')
                    events.append('close_end');return {'passed':True,'returncode':0}
            def observe():
                reads.append(time.monotonic());events.append('observe')
                if len(reads)>=3:release.set()
                return observation(state())
            def call(method,**kwargs):
                self.assertEqual(threading.get_ident(),main_thread)
                if method=='moveByVelocityAsync':
                    self.assertEqual(kwargs['duration'],20.);events.append('native_zero');return future
                self.assertEqual(method,'cancelLastTask');events.append('cancel');future.result=False
            owner.observe=observe;owner.bridge=Bridge()
            owner._cleanup_bridge(call,NS(YawMode=lambda *_:None))
            self.assertTrue(owner.result['native_control_handoff']['passed'])
            self.assertEqual(owner.result['native_control_handoff']['native_hold_completion'],'deliberately_preempted')
            for a,b in [('stop','native_zero'),('native_zero','close_start'),('close_end','cancel'),('cancel','hold_get')]:
                self.assertLess(events.index(a),events.index(b))
            self.assertGreaterEqual(len(reads),3)
            self.assertLess(max(np.diff(reads)),.13)

    def test_fault_discards_healthy_pending_inference_under_native_hold_then_closes_normally(self):
        """Synthetic worker and bridge; no model weights or simulator are used."""
        worker_source='''
import json,sys,time
print(json.dumps({'event':'ready'}),flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['op']=='shutdown':
  print(json.dumps({'id':r['id'],'event':'stopped'}),flush=True);break
 time.sleep(.45)
 result={'passed':True,'action_id':9,'raw_action':[0,9,0,0,0,0,0,0],
  'action_tokens':[31999]*8,'images':r['images'],'instruction':r['instruction'],
  'image_channel_order':r['image_channel_order'],'prompt_protocol':r['prompt_protocol']}
 print(json.dumps({'id':r['id'],'event':'result','result':result}),flush=True)
'''
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');events=[];answers=[];reads=[]
            worker=ModelClient([sys.executable,'-u','-c',worker_source],os.environ.copy(),folder)
            owner.worker=worker
            self.addCleanup(lambda:worker.close() if worker.process and worker.process.poll() is None else None)
            worker.start(timeout=3)
            class Bridge:
                def request(self,*_,**__):
                    return {'control_publisher_quiesced':True,'mode':'stopped',
                        'control_active':False,'ownership_held':False,'control_lease_expired':True}
                def close(self):events.append('bridge_closed');return {'passed':True,'returncode':0}
            owner.bridge=Bridge();owner._open=lambda _:None;owner._initial_hold=lambda:None
            def infer():
                # Capture may still be running when the bridge fails. Cleanup
                # must cover this stage too, not just the model's receive lock.
                time.sleep(.05)
                answers.append(worker.infer('pending_fixture','fixture',['a.png']*3,timeout=3))
                events.append('inference_finished')
            pending=threading.Thread(target=infer,daemon=True)
            def fail_sequence(*_):
                owner.pending=NS(thread=pending,request_id='pending_fixture')
                pending.start()
                raise RuntimeError('sensor_watchdog_expired fixture')
            owner._sequence=fail_sequence
            future=NS(result=None,error=None,get=lambda:future.result)
            def call(method,**kwargs):
                if method=='moveByVelocityAsync':events.append('native_hold');return future
                self.assertEqual(method,'cancelLastTask')
                events.append('hold_cancelled');future.result=False
            def observe():reads.append(time.monotonic());return observation(state())
            with self.assertRaisesRegex(RuntimeError,'sensor_watchdog_expired'):
                owner.run(call=call,observe=observe,wait_for=None,capture=None,set_phase=lambda _:None,
                    airsim=NS(YawMode=lambda *_:None),out=folder,first_sample={},
                    capture_moving=lambda _:None,ground_origin_ned_m=[0,0,0])
            self.assertFalse(pending.is_alive())
            self.assertFalse(worker.broken)
            self.assertEqual(owner.result['decisions'],[])
            self.assertEqual(owner.result['stop_reason'],'error')
            self.assertIn('sensor_watchdog_expired',owner.result['error'])
            cleanup=owner.result['pending_observation_cleanup']
            self.assertTrue(cleanup['completed']);self.assertFalse(cleanup['action_executed'])
            self.assertEqual(answers[0]['action_id'],9)
            self.assertLess(events.index('native_hold'),events.index('inference_finished'))
            self.assertLess(events.index('inference_finished'),events.index('hold_cancelled'))
            self.assertGreaterEqual(len(reads),4)
            self.assertLess(max(np.diff(reads)),.15)
            shutdown=worker.close(pending_timeout=3)
            self.assertTrue(shutdown['passed'],shutdown)
            self.assertEqual(shutdown['signals'],[]);self.assertEqual(shutdown['returncode'],0)

    def test_pending_cleanup_deadline_blocks_late_infer_and_keeps_error(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');release=threading.Event();reads=[];holds=[]
            pending=threading.Thread(target=lambda:release.wait(2),daemon=True)
            owner.pending=NS(thread=pending,request_id='capture_fixture')
            owner.observe=lambda:reads.append(time.monotonic()) or observation(state())
            owner.result.update(passed=False,stop_reason='error',error='original bridge fault')
            pending.start()
            try:owner._drain_pending_observation(lambda:holds.append(True),timeout_s=.15)
            finally:release.set();pending.join(timeout=1)
            cleanup=owner.result['pending_observation_cleanup']
            self.assertFalse(cleanup['completed']);self.assertFalse(cleanup['action_executed'])
            self.assertLess(cleanup['elapsed_s'],.4)
            self.assertTrue(owner.worker.broken)
            self.assertEqual(owner.result['error'],'original bridge fault')
            self.assertEqual(owner.result['decisions'],[])
            self.assertGreaterEqual(len(reads),2);self.assertTrue(holds)

    def test_missing_ack_terminates_only_owned_bridge_before_native_takeover(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);owner.result['passed']=True;events=[]
            class Process:
                pid=12345;returncode=None
                def poll(self):return self.returncode
                def terminate(self):events.append('terminate_owned');self.returncode=-15
            process=Process()
            class Bridge:
                def request(self,*a,**k):events.append('stop');raise RuntimeError('quiescence ACK lost')
                def close(self):events.append('close');return {'passed':False,'returncode':-15}
            owner.bridge=Bridge();owner.bridge.process=process
            future=NS(result=False,error=None,get=lambda:False)
            def call(method,**kwargs):
                if method=='moveByVelocityAsync':
                    self.assertIsNotNone(process.poll());events.append('native_zero');return future
                events.append('cancel')
            owner._cleanup_bridge(call,NS(YawMode=lambda *_:None))
            self.assertFalse(owner.result['passed'])
            self.assertLess(events.index('terminate_owned'),events.index('native_zero'))
            self.assertTrue(owner.result['native_control_handoff']['forced_termination'])

    def test_unknown_live_writer_blocks_all_native_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder);events=[];clock=[0.]
            process=NS(pid=12345,poll=lambda:None,terminate=lambda:events.append('terminate_owned'))
            class Bridge:
                def request(self,*a,**k):raise RuntimeError('no ACK')
                def close(self):return {'passed':False,'returncode':None}
            owner.bridge=Bridge();owner.bridge.process=process
            def sleep(dt):clock[0]+=dt
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=sleep):
                owner._cleanup_bridge(lambda *a,**k:self.fail('unknown writer forbids takeover'),NS(YawMode=lambda *_:None))
            self.assertFalse(owner.result['passed'])
            self.assertFalse(owner.result['native_control_handoff']['native_hold_started'])
            self.assertEqual(events,['terminate_owned'])

    def test_scripted_controller_check_has_no_invented_model_latency(self):
        # A mechanical replay has no real inference delay. Real navigation
        # retains ObservationRequest and waits for the actual model response.
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder)
            clock=[0.];issued=[];events=[]
            def status():
                x=min(6.,clock[0]*.2)
                return {'state':state((x,0,6),velocity=(.2 if x<6. else 0.,0,0))}
            status,goal=prepare_goal_fixture(owner,status,lambda target,index:issued.append((index,clock[0])))
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status), \
                 patch.object(owner,'_goal',side_effect=goal), \
                 patch.object(owner,'_event',side_effect=lambda name,**kw:events.append((name,clock[0],kw))), \
                 patch.object(owner,'_terminal'):
                owner._sequence({},[1,1,0])
            requested=next(t for name,t,kw in events if name=='scripted_decision_ready' and kw['decision_index']==1)
            authorized=dict(issued)[1]
            self.assertEqual(authorized,requested)
            self.assertEqual(owner.result['completed_actions'],2)
            self.assertEqual(owner.result['actions'][0]['completion'],'handoff')
            self.assertGreater(owner.result['actions'][0]['boundary_speed_m_s'],.05)

    def test_fresh_same_direction_extends_slow_or_stationary_motion_before_true_crossing(self):
        """Real observation commits exercise scheduling; the plant is synthetic."""
        for action in (1,2,3):
            for speed in (0.,.01):
                with self.subTest(action=action,speed=speed), tempfile.TemporaryDirectory() as folder:
                    owner=self.owner(folder,'navigation')
                    sign=1 if action!=3 else -1
                    def sample(progress, moving=True):
                        if action==1:
                            return state((progress,0.,6.),velocity=(speed if moving else 0.,0.,0.))
                        return state(yaw=sign*math.radians(progress),
                                     rate=(0.,0.,sign*math.radians(speed) if moving else 0.))
                    endpoint=3. if action==1 else 30.
                    # The successor is approved close to the endpoint, but
                    # neither the old5cm nor0.5degree early handoff is allowed.
                    samples=iter([state(),state(),state(),sample(endpoint-.01),sample(endpoint-.01),
                                  sample(endpoint-.0001),sample(endpoint+.0001),
                                  *[sample(endpoint*2,False) for _ in range(12)]])
                    latest=[state()];goals=[];requests=iter([action,action,0])
                    def status():
                        latest[0]=next(samples)
                        latest[0]['observed_monotonic_s']=100.
                        target=goals[-1][0] if goals else None
                        return {'state':latest[0],
                            'goal':None if target is None else {
                                'goal_id':'action_'+str(goals[-1][1]),'kind':target['kind'],'token':len(goals)},
                            'progress':{'yaw_reference_goal_token':len(goals),
                                        'yaw_reference_complete':bool(target and
                                            abs(nav.wrap_radians(target['yaw_rad']-latest[0]['yaw_rad']))<1e-8)}}
                    def request(**_):
                        owner.pending=ready_request(owner,next(requests),captured_state=latest[0],
                            identity='request_'+str(len(owner.result['decisions'])))
                    def goal(target,index):
                        if index==1:
                            self.assertEqual(owner.result['completed_actions'],0)
                            self.assertEqual(len(owner.history),1)  # The proposal is not committed yet.
                            self.assertAlmostEqual(owner.result['decisions'][-1]['authorization_image_age_s'],0.)
                        goals.append((copy.deepcopy(target),index))
                    status,goal=prepare_goal_fixture(owner,status,goal)
                    with patch.object(nav.time,'monotonic',return_value=100.), \
                         patch.object(nav.time,'sleep'), \
                         patch.object(owner,'_status',side_effect=status), \
                         patch.object(owner,'_request',side_effect=request), \
                         patch.object(owner,'_goal',side_effect=goal), \
                         patch.object(owner,'_terminal') as terminal:
                        owner._sequence({})
                    self.assertEqual([row['action_id'] for row in owner.result['decisions']],[action,action,0])
                    self.assertEqual(owner.result['completed_actions'],2)
                    self.assertEqual([row['completion'] for row in owner.result['actions']],['handoff','stopped'])
                    self.assertEqual(len(owner.history),3)
                    self.assertEqual(owner.result['discarded_observations'],[])
                    first=owner.result['actions'][0]
                    if action==1:
                        self.assertGreater(first['actual_ned_m'][1],endpoint)
                        self.assertEqual(goals[1][0]['position_m'],[6.,0.,6.])
                    else:
                        self.assertLess(sign*first['actual_yaw_deg'],sign*90.-endpoint)
                        self.assertAlmostEqual(goals[1][0]['yaw_rad'],sign*math.radians(60.))
                    terminal.assert_called_once()

    def test_different_kind_waiting_through_turn_tail_is_refreshed_before_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[100.];began=clock[0];requested=[];goals=[]
            def measured():
                elapsed=clock[0]-began
                degrees=min(30.,elapsed if elapsed<=27. else 27.+(elapsed-27.)*.1)
                rate=0. if degrees>=30. else 1. if elapsed<27. else .1
                return state(yaw=math.radians(degrees),rate=(0.,0.,math.radians(rate)))
            def status():
                sample=measured();complete=sample['yaw_rad']>=math.radians(30.)-1e-8
                return {'state':sample,'goal':{'goal_id':'action_0','kind':'yaw','token':1},
                    'progress':{'yaw_reference_goal_token':1,'yaw_reference_complete':complete}}
            def request(**_):
                action=2 if not requested else 9
                identity='attempt_'+str(len(requested));requested.append(identity)
                owner.pending=ready_request(owner,action,captured_state=measured(),identity=identity)
            def goal(target,index):
                goals.append((target,index))
                if index==1:raise RuntimeError('fresh forward goal inspected')
            status,goal=prepare_goal_fixture(owner,status,goal)
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status), \
                 patch.object(owner,'_request',side_effect=request), \
                 patch.object(owner,'_goal',side_effect=goal):
                with self.assertRaisesRegex(RuntimeError,'fresh forward goal inspected'):
                    owner._sequence({})
            self.assertGreaterEqual(len(requested),4)
            self.assertEqual([x['ipc_request_id'] for x in owner.result['decisions']],['attempt_0'])
            discarded=owner.result['discarded_observations']
            self.assertEqual([x['request_id'] for x in discarded],requested[1:-1])
            self.assertTrue(all(6.5<=x['capture_age_s']<6.6 for x in discarded))
            self.assertTrue(all(x['reason']=='refresh_before_expiry' for x in discarded))
            self.assertTrue(all(x['discarded_monotonic_s']<began+57. for x in discarded))
            self.assertTrue(all(x['validation_context']=='waiting_for_current_primitive' for x in discarded))
            self.assertEqual(len(goals),2)
            self.assertEqual([Path(x).stem for x in owner.history],['attempt_0'])

    def test_deferred_forward_refreshes_to_a_turn_extension_before_expiry(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[100.];began=clock[0]
            requested=[];authorized=[];ready=owner._ready
            def measured():
                elapsed=clock[0]-began
                degrees=min(30.,elapsed if elapsed<=27. else 27.+(elapsed-27.)*.25)
                rate=0. if degrees>=30. else 1. if elapsed<27. else .25
                return state(yaw=math.radians(degrees),rate=(0.,0.,math.radians(rate)))
            def status():
                value=measured()
                return {'state':value,'goal':{'goal_id':'action_0','kind':'yaw','token':1},
                        'progress':{'yaw_reference_goal_token':1,
                                    'yaw_reference_complete':value['yaw_rad']>=math.radians(30.)}}
            def request(**_):
                self.assertIsNone(owner.pending)  # One live request, including replacements.
                identity='attempt_'+str(len(requested))
                action=(2,9,2)[len(requested)]
                requested.append((identity,clock[0],list(owner.history)))
                owner.pending=ready_request(owner,action,captured_state=measured(),identity=identity)
                owner.pending.ready_at=clock[0]+(.3 if len(requested)==3 else 0.)
            def poll():
                return None if clock[0]<owner.pending.ready_at else ready()
            def goal(target,index):
                authorized.append((index,clock[0],target))
                if index==1:raise RuntimeError('same-direction turn extension inspected')
            status,goal=prepare_goal_fixture(owner,status,goal)
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status), \
                 patch.object(owner,'_request',side_effect=request), \
                 patch.object(owner,'_ready',side_effect=poll), \
                 patch.object(owner,'_goal',side_effect=goal):
                with self.assertRaisesRegex(RuntimeError,'same-direction turn extension inspected'):
                    owner._sequence({})
            self.assertEqual([x[0] for x in requested],['attempt_0','attempt_1','attempt_2'])
            stale=owner.result['discarded_observations'][0]
            self.assertEqual(stale['request_id'],'attempt_1')
            self.assertEqual(stale['action_id'],9)
            self.assertEqual(stale['reason'],'refresh_before_expiry')
            self.assertGreaterEqual(stale['capture_age_s'],6.5)
            self.assertLess(stale['capture_age_s'],6.6)
            self.assertLess(authorized[1][1],began+35.)  # Before the original observation expires.
            self.assertAlmostEqual(authorized[1][2]['yaw_rad'],math.radians(60.))
            self.assertEqual(owner.result['completed_actions'],0)
            self.assertEqual([x['ipc_request_id'] for x in owner.result['decisions']],['attempt_0'])
            self.assertEqual([Path(x).stem for x in owner.history],['attempt_0'])
            self.assertEqual([Path(x).stem for x in requested[-1][2]],['attempt_0'])
            self.assertEqual(len(owner.result['decisions']),1)

    def test_fresh_different_primitive_waits_for_the_completed_turn(self):
        with tempfile.TemporaryDirectory() as folder:
            owner=self.owner(folder,'navigation');clock=[100.];began=clock[0]
            requested=[];authorized=[]
            def status():
                elapsed=clock[0]-began;complete=elapsed>=30.
                return {'state':state(yaw=math.radians(min(30.,elapsed)),
                            rate=(0.,0.,0. if complete else math.radians(1.))),
                        'goal':{'goal_id':'action_0','kind':'yaw','token':1},
                        'progress':{'yaw_reference_goal_token':1,'yaw_reference_complete':complete}}
            def request(**_):
                self.assertIsNone(owner.pending)
                sample=status()['state'];identity='attempt_'+str(len(requested))
                requested.append((identity,clock[0]))
                owner.pending=ready_request(owner,2 if len(requested)==1 else 9,
                                            captured_state=sample,identity=identity)
            def goal(target,index):
                authorized.append((index,clock[0],target))
                if index==1:raise RuntimeError('different primitive inspected')
            status,goal=prepare_goal_fixture(owner,status,goal)
            with patch.object(nav.time,'monotonic',side_effect=lambda:clock[0]), \
                 patch.object(nav.time,'sleep',side_effect=lambda dt:clock.__setitem__(0,clock[0]+dt)), \
                 patch.object(owner,'_status',side_effect=status), \
                 patch.object(owner,'_request',side_effect=request), \
                 patch.object(owner,'_goal',side_effect=goal):
                with self.assertRaisesRegex(RuntimeError,'different primitive inspected'):
                    owner._sequence({})
            self.assertEqual(len(requested),2)
            self.assertLess(requested[1][1],began+30.)
            self.assertGreaterEqual(authorized[1][1],began+30.)
            self.assertEqual(owner.result['completed_actions'],1)
            self.assertEqual(owner.result['actions'][0]['completion'],'stopped')
            self.assertEqual(owner.result['discarded_observations'],[])
            self.assertEqual([Path(x).stem for x in owner.history],['attempt_0'])


if __name__=='__main__':unittest.main()

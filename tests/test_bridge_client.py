"""Execution boundaries and IPC failures, independent of real flight acceptance."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from uav_nav import navigation as execution
from uav_nav.navigation import BridgeClient, action_target, same_direction


def serial_receipts(controls):
    """Build explicit cancel/ACK/completion proof for a synthetic serial stream."""
    receipts=[];updates=[]
    for index,row in enumerate(controls):
        row.update(control_epoch=1,native_control_protocol='serialized_velocity_updates_v1',
            previous_control_sequence=None,previous_control_completed_monotonic_s=None,
            previous_control_completion_to_send_gap_s=None,previous_update_cancel_id=None)
        receipt={'sequence':row['sequence'],'event':'completion','error':None,
            'issued_monotonic_s':row['issued_monotonic_s'],'duration_s':1.,'update_cancel_id':None}
        if index+1<len(controls):
            next_time=controls[index+1]['issued_monotonic_s'];identity='update_'+str(index+1)
            receipt.update(return_value=False,disposition='cancelled_for_update',
                update_cancel_id=identity,completed_monotonic_s=next_time-.003)
            updates.extend([
                {'event':'update_cancel_sent','cancel_id':identity,'sequence':row['sequence'],
                 'control_epoch':1,'issued_monotonic_s':next_time-.009},
                {'event':'update_cancel_ack','cancel_id':identity,'sequence':row['sequence'],
                 'control_epoch':1,'completed_monotonic_s':next_time-.001,'error':None,'result':None}])
        else:
            receipt.update(return_value=True,disposition='completed',
                completed_monotonic_s=row['issued_monotonic_s']+1.)
        receipts.append(receipt)
    for index,row in enumerate(controls[1:],1):
        previous=receipts[index-1];done=previous['completed_monotonic_s']
        row.update(previous_control_sequence=previous['sequence'],
            previous_control_completed_monotonic_s=done,
            previous_control_completion_to_send_gap_s=row['issued_monotonic_s']-done,
            previous_update_cancel_id=previous['update_cancel_id'])
    return receipts,updates


def write_completions(out,receipts):
    path=Path(out)/'control_rpcs.jsonl'
    ledger=[json.loads(line) for line in path.read_text().splitlines()
            if json.loads(line).get('event')!='completion']
    path.write_text(''.join(json.dumps(row)+'\n' for row in ledger+receipts))


def continuity_fixture(root,kind='forward',*,stopped=False,sparse=False,late_goal=False,control_count=120,
                       native_begin=5.,native_period=None,native_times=None):
    """Synthetic retained boundary samples; never actual-flight evidence."""
    root=Path(root);out=root/'execution';out.mkdir(parents=True,exist_ok=True)
    native=root/'simulator/native_flight';native.mkdir(parents=True,exist_ok=True)
    controls=[{'sequence':i,'issued_monotonic_s':5.+i*.1,
        'velocity_enu_m_s':[0.,.3,0.] if kind=='forward' else [0.,0.,0.],
        'yaw_rate_enu_rad_s':0. if kind=='forward' else math.radians(1.),
        'sdk_velocity_ned_m_s':[.3,0.,0.] if kind=='forward' else [0.,0.,0.],
        'sdk_yaw_rate_ned_deg_s':0. if kind=='forward' else -1.,
        'goal_id':'action_1' if 5.+i*.1>(6.1 if late_goal else 5.6) else 'action_0'} for i in range(control_count)]
    for row in controls:
        token=101 if row['goal_id']=='action_1' else 100
        row.update(goal_token=token,reference_kind='translation' if kind=='forward' else 'yaw',
                   trajectory_goal_token=token if kind=='forward' else None,
                   trajectory_id=token if kind=='forward' else None,yaw_reference_goal_token=token,
                   duration_s=1.,source_compute_sequence=row['sequence'],state_timestamp_ns=100+row['sequence'],
                   computed_monotonic_s=row['issued_monotonic_s']-.001,
                   source_state_observed_monotonic_s=row['issued_monotonic_s']-.003,
                   reference0={'position_m':[0.,0.,6.],'velocity_m_s':[0.,.3,0.],
                       'yaw_rad':0.,'yaw_rate_rad_s':0.})
    computes=[dict(row) for row in controls]
    goals=[{'goal_id':'action_'+str(i),'token':100+i,'kind':'translation' if kind=='forward' else 'yaw',
            'accepted_monotonic_s':0. if i==0 else (6.1 if late_goal else 5.6)} for i in range(2)]
    trajectories=([{'goal_token':100+i,'trajectory_id':100+i} for i in range(2)] if kind=='forward' else [])
    receipts,update_events=serial_receipts(controls)
    computes=[dict(row) for row in controls]
    action=1 if kind=='forward' else 2
    actions=[{'index':0,'action_id':action,'origin_ned_m':[0,0,-6],
        'target_ned_m':[3,0,-6] if kind=='forward' else [0,0,-6],
        'origin_yaw_ned_deg':0.,'target_yaw_deg':0. if kind=='forward' else -30.,
        'started_monotonic_s':0.,'ended_monotonic_s':6.},
        {'index':1,'action_id':action,'started_monotonic_s':6.,'ended_monotonic_s':12.}]
    telemetry=[]
    sample_times=(native_times if native_times is not None else
        [native_begin+i*(native_period if native_period is not None else (.5 if sparse else .1)) for i in range(25)])
    for t in sample_times:
        yaw=0. if kind=='forward' else -30.-2.*(t-6.)
        p=[t*.5,0.,-6.] if kind=='forward' else [0.,0.,-6.]
        rate=0. if kind=='forward' or stopped else math.radians(-2.)
        v=[0. if stopped else .5,0.,0.] if kind=='forward' else [0.,0.,0.]
        vector=lambda xyz:dict(zip(('x_val','y_val','z_val'),xyz))
        telemetry.append({'monotonic_s':t,'pose':{'position':vector(p)},'state':{
            'timestamp':int(t*1e9),'kinematics_estimated':{'position':vector(p),'linear_velocity':vector(v),
                'angular_velocity':vector([0,0,rate]),'orientation':{
                    'w_val':math.cos(math.radians(yaw)/2),'x_val':0.,'y_val':0.,'z_val':math.sin(math.radians(yaw)/2)}}}})
    write=lambda p,rows:p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    write(out/'controls.jsonl',controls);write(out/'control_rpcs.jsonl',update_events+receipts)
    write(out/'compute.jsonl',computes)
    write(out/'goals.jsonl',goals);write(out/'trajectories.jsonl',trajectories)
    write(native/'telemetry.jsonl',telemetry)
    (native/'model_navigation.json').write_text(json.dumps({'actions':actions,
        'forward_handoffs':999,'turn_handoffs':999}))
    return controls,receipts,telemetry


def retain_physics_fixture(root,telemetry):
    """Synthetic native RPC records; not controller references or real flight."""
    from uav_nav.geometry import ned_to_enu_vector,ned_frd_to_enu_flu_quaternion
    rows=[]
    values=lambda d:[d[k] for k in ('x_val','y_val','z_val')]
    for sample in telemetry:
        k=sample['state']['kinematics_estimated'];t=sample['monotonic_s']
        q=[k['orientation'][key] for key in ('w_val','x_val','y_val','z_val')]
        rows.append({'observed_monotonic_s':t,'rpc_began_monotonic_s':t-.001,'pose_checked_monotonic_s':t+.001,
            'fresh_physics_tick':True,'source':'SimpleFlight perfect-state feedback; not VIO',
            'timestamp_ns':sample['state']['timestamp'],
            'actual_position_ned_m':values(sample['pose']['position']),'position_ned_m':values(k['position']),
            'quaternion_wxyz':ned_frd_to_enu_flu_quaternion(q).tolist(),
            'velocity_m_s':ned_to_enu_vector(values(k['linear_velocity'])).tolist(),
            'body_rates_flu_rad_s':(np.asarray(values(k['angular_velocity']))*np.array([1.,-1.,-1.])).tolist()})
    path=Path(root)/'execution/states.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows));return rows


class BridgeClientTimeoutTests(unittest.TestCase):
    @staticmethod
    def worker(delay=.08, *, late_error=False, duplicate=False):
        return """import sys,json,time
for line in sys.stdin:
 r=json.loads(line)
 if r['op'].startswith('slow') or r['op']=='stop':
  time.sleep(DELAY)
  reply={'id':r['id'],'op':r['op'],'ok':NOT_ERROR,'result':{'passed':True,'op':r['op']}}
  if not NOT_ERROR:reply['error']='TimeoutError: original stop failed'
  print(json.dumps(reply),flush=True)
  if DUPLICATE:print(json.dumps(reply),flush=True)
 else:print(json.dumps({'id':r['id'],'op':r['op'],'ok':True,'result':{'passed':True,'op':r['op']}}),flush=True)
 if r['op']=='shutdown':break
""".replace('DELAY',repr(delay)).replace('NOT_ERROR',repr(not late_error)).replace('DUPLICATE',repr(duplicate))

    def test_timed_out_reply_cannot_complete_the_next_request(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder);client=BridgeClient([sys.executable,'-u','-c',self.worker()],None,out)
            try:
                with self.assertRaisesRegex(TimeoutError,'slow'):
                    client.request('slow',timeout=.01)
                result=client.request('status',timeout=1.)
                self.assertEqual(result['op'],'status')
                closed=client.close()
                self.assertTrue(closed['passed']);self.assertEqual(closed['request_timeouts'],1)
                self.assertEqual(closed['late_responses'],1)
                self.assertEqual(closed['unresolved_timed_out_request_ids'],[])
                rows=[json.loads(line) for line in (out/'bridge_ipc.jsonl').read_text().splitlines()]
                self.assertEqual([(r['request']['id'],r['response']['id']) for r in rows],[('2','2'),('3','3')])
                events=[json.loads(line) for line in (out/'bridge_client_events.jsonl').read_text().splitlines()]
                self.assertEqual([row['event'] for row in events],['request_timeout','late_response_after_timeout'])
                self.assertEqual(events[1]['request']['op'],'slow')
                self.assertEqual(events[1]['waiting_request_id'],'2')
            finally:client.close()

    def test_failed_stop_reply_stays_failure_evidence_without_poisoning_shutdown(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder);client=BridgeClient([sys.executable,'-u','-c',self.worker(late_error=True)],None,out)
            with self.assertRaisesRegex(TimeoutError,'stop'):client.request('stop',timeout=.01)
            closed=client.close()
            self.assertTrue(closed['shutdown_acknowledged']);self.assertTrue(closed['resources']['passed'])
            self.assertTrue(closed['process_exit_passed']);self.assertTrue(closed['passed'])
            self.assertEqual(closed['request_timeouts'],1)
            late=[json.loads(line) for line in (out/'bridge_client_events.jsonl').read_text().splitlines()][-1]
            self.assertFalse(late['response']['ok'])
            self.assertEqual(late['response']['error'],'TimeoutError: original stop failed')

    def test_two_retired_replies_are_bound_to_their_original_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient([sys.executable,'-u','-c',self.worker()],None,Path(folder))
            try:
                for op in ('slow1','slow2'):
                    with self.assertRaises(TimeoutError):client.request(op,timeout=.005)
                self.assertEqual(client.request('status',timeout=1.)['op'],'status')
                closed=client.close()
                self.assertTrue(closed['passed']);self.assertEqual(closed['late_responses'],2)
            finally:client.close()

    def test_duplicate_retired_reply_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient([sys.executable,'-u','-c',self.worker(duplicate=True)],None,Path(folder))
            try:
                with self.assertRaises(TimeoutError):client.request('slow',timeout=.01)
                with self.assertRaisesRegex(RuntimeError,'identity mismatch'):client.request('status',timeout=1.)
            finally:client.close()

    def test_late_reply_does_not_renew_the_current_timeout(self):
        import io
        from types import SimpleNamespace
        clock=SimpleNamespace(now=0.)
        timeouts=[]
        class Responses:
            def get(self,timeout):
                timeouts.append(timeout)
                if len(timeouts)==1:
                    clock.now+=.08
                    return {'id':'1','ok':True,'result':{'old':True}}
                clock.now+=timeout
                raise execution.queue.Empty
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient.__new__(BridgeClient)
            client.out=Path(folder);client.closed=False;client.request_lock=execution.threading.RLock()
            client.process=SimpleNamespace(stdin=io.StringIO());client.next_id=1;client.responses=Responses()
            client.timed_out_requests={'1':{'request':{'op':'slow','id':'1'},'timed_out_monotonic_s':0.,'timeout_s':.01}}
            client.request_timeouts=1;client.late_responses=0
            with patch.object(execution.time,'monotonic',side_effect=lambda:clock.now):
                with self.assertRaisesRegex(TimeoutError,'status'):client.request('status',timeout=.1)
            self.assertAlmostEqual(timeouts[0],.1);self.assertAlmostEqual(timeouts[1],.02)
            self.assertAlmostEqual(clock.now,.1)
            self.assertEqual(list(client.timed_out_requests),['2'])

    def test_already_elapsed_deadline_cannot_accept_a_queued_success(self):
        import io
        from types import SimpleNamespace
        clock=SimpleNamespace(now=0.)
        class Responses:
            calls=0
            def get(self,timeout):
                self.calls+=1
                if self.calls==1:
                    clock.now=.11
                    return {'id':'1','ok':True,'result':{}}
                raise AssertionError('A known late reply must not renew the elapsed deadline')
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient.__new__(BridgeClient)
            client.out=Path(folder);client.closed=False;client.request_lock=execution.threading.RLock()
            client.process=SimpleNamespace(stdin=io.StringIO());client.next_id=1;client.responses=Responses()
            client.timed_out_requests={'1':{'request':{'op':'slow','id':'1'},'timed_out_monotonic_s':0.,'timeout_s':.01}}
            client.request_timeouts=1;client.late_responses=0
            with patch.object(execution.time,'monotonic',side_effect=lambda:clock.now):
                with self.assertRaises(TimeoutError):client.request('status',timeout=.1)
            self.assertEqual(client.responses.calls,1)
            self.assertIn('2',client.timed_out_requests)

    def test_failed_resource_ack_and_exit_zero_stay_failed_on_repeat_close(self):
        program="import sys,json\nr=json.loads(sys.stdin.readline());print(json.dumps({'id':r['id'],'ok':True,'result':{'passed':False,'worker_threads_alive':['depth']}}),flush=True)\n"
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient([sys.executable,'-u','-c',program],None,Path(folder))
            first=client.close();second=client.close()
            self.assertEqual(first,second)
            self.assertFalse(first['passed']);self.assertTrue(first['process_exit_passed'])
            self.assertTrue(first['shutdown_acknowledged']);self.assertFalse(first['resources']['passed'])
            second['signals'].append('caller modification')
            self.assertEqual(client.close()['signals'],[])

    def test_exit_zero_without_shutdown_ack_does_not_prove_resource_release(self):
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient([sys.executable,'-u','-c','pass'],None,Path(folder))
            client.process.wait(timeout=1.)
            closed=client.close()
            self.assertTrue(closed['process_exit_passed']);self.assertFalse(closed['passed'])
            self.assertFalse(closed['shutdown_acknowledged'])
            self.assertIn('before shutdown acknowledgment',closed['error'])

    def test_normal_path_does_not_create_failure_diagnostics(self):
        with tempfile.TemporaryDirectory() as folder:
            client=BridgeClient([sys.executable,'-u','-c',self.worker()],None,Path(folder))
            self.assertEqual(client.request('status')['op'],'status')
            self.assertTrue(client.close()['passed'])
            self.assertFalse((Path(folder)/'bridge_client_events.jsonl').exists())


class ActionTargetAndClientTests(unittest.TestCase):


    def test_forward_and_vertical_actions_fly_a_line_and_turns_a_yaw_goal(self):
        for action,kind in ((9,'line'),(1,'line'),(2,'yaw'),(4,'line'),(5,'line')):
            with self.subTest(action=action):
                target=execution.action_target([0.,0.,6.],0.,action)
                self.assertEqual(target['kind'],kind)
        climb=execution.action_target([1.,2.,6.],0.,4)
        self.assertEqual((climb['origin_m'],climb['position_m']),([1.,2.,6.],[1.,2.,9.]))

    def test_a_route_flight_plans_targets_inside_its_own_altitude_band(self):
        band=(41.5,54.5)
        for action in (9,2,4):
            with self.subTest(action=action):
                execution.action_target([0.,0.,45.],0.,action,altitude_band=band)
        once=execution.action_target([0.,0.,45.],0.,5,altitude_band=band)
        with self.assertRaises(ValueError):
            execution.action_target(once['position_m'],0.,5,altitude_band=band)
        with self.assertRaises(ValueError):   # Without the band, 13 m stays out of reach.
            execution.action_target([0.,0.,10.],0.,4)


    def test_enu_left_turn_and_forward_accumulation(self):
        first=action_target([0,0,6],0,2)
        self.assertAlmostEqual(first['yaw_rad'],np.pi/6)
        second=action_target([.02,0,6],np.pi/6,2,previous_target=first['position_m'],
            previous_yaw=first['yaw_rad'],continuation=True)
        self.assertAlmostEqual(second['yaw_rad'],np.pi/3)
        forward=action_target([1,2,6],0,9)
        continuation=action_target([9.9,2,6],0,1,previous_target=forward['position_m'],previous_yaw=0,continuation=True)
        self.assertEqual(continuation['position_m'],[13,2,6])

    def test_unapproved_action_and_height_fail(self):
        for action in (0,6,7,999):
            with self.assertRaises(ValueError):action_target([0,0,6],0,action)
        with self.assertRaises(ValueError):action_target([0,0,3],0,5)
        self.assertFalse(same_direction(2,3));self.assertFalse(same_direction(9,2))
        self.assertTrue(same_direction(8,1));self.assertTrue(same_direction(2,2))


    def test_bridge_identity_and_clean_owned_exit(self):
        program='import sys,json\nfor line in sys.stdin:\n r=json.loads(line);print(json.dumps({"id":r["id"],"ok":True,"result":{"op":r["op"],"passed":True}}),flush=True)\n if r["op"]=="shutdown":break\n'
        with tempfile.TemporaryDirectory() as d:
            c=BridgeClient([sys.executable,'-u','-c',program],None,Path(d))
            self.assertEqual(c.request('status')['op'],'status')
            self.assertTrue(c.close()['passed'])
            self.assertEqual(c.process.returncode,0)

    def test_bridge_wrong_reply_fails(self):
        program='import sys,json\nfor line in sys.stdin:\n print(json.dumps({"id":"wrong","ok":True}),flush=True)\n'
        with tempfile.TemporaryDirectory() as d:
            c=BridgeClient([sys.executable,'-u','-c',program],None,Path(d))
            try:
                with self.assertRaises(RuntimeError):c.request('status',timeout=1)
            finally:c.close()

    def test_process_exit_zero_does_not_hide_unreleased_workers(self):
        program='import sys,json\nr=json.loads(sys.stdin.readline());print(json.dumps({"id":r["id"],"ok":True,"result":{"passed":False,"worker_threads_alive":["depth"]}}),flush=True)\n'
        with tempfile.TemporaryDirectory() as d:
            c=BridgeClient([sys.executable,'-u','-c',program],None,Path(d))
            result=c.close()
            self.assertEqual(result['returncode'],0)
            self.assertFalse(result['passed'])


    @staticmethod
    def complete_navigation_checks():
        # Independent task evidence, not a controller completion flag.
        return dict.fromkeys(('model_inputs','action_normalization','moving_inputs',
            'execution_audit','execution_qualified','ordered_stages','physical_actions',
            'explicit_stop','safe_landing','no_intervention','new_controller','lifecycle'),True)


def contract_fixture():
    states = [dict(observed_monotonic_s=i*.05, position_m=[3.,0.,6.],
        position_ned_m=[0.,3.,-6.], yaw_rad=0., velocity_m_s=[-.01,0.,0.],
        body_rates_flu_rad_s=[0.,0.,0.]) for i in range(401)]
    return dict(stage='navigation', model_used=True,
        strict=dict(passed=False, errors=[], boundaries=[dict(first_index=0,next_index=1,passed=False,
            errors=['ValueError: Actual vehicle did not cross the official boundary'])]),
        validated=dict(actions=[dict(index=0,action_id=1,ended_monotonic_s=10.,completion='untrusted'),
                                dict(index=1,action_id=1,started_monotonic_s=12.05,completion='untrusted')],
            goals={'action_0':dict(position_m=[3.,0.,6.],yaw_rad=0.,accepted_monotonic_s=.6),
                   'action_1':dict(position_m=[6.,0.,6.],yaw_rad=0.,accepted_monotonic_s=12.05)},
            states=states, attempts=[dict(index=1,request_id='physical_01_attempt_000',action_id=2,
                ready_s=3.7,capture_s=.6,capture_position_ned_m=[0.,3.,-6.],capture_yaw_enu_rad=0.,
                disposition='discarded',disposition_s=9.),
              dict(index=1,request_id='physical_01_attempt_001',action_id=1,ready_s=12.,
                capture_s=9.3,capture_position_ned_m=[0.,3.,-6.],capture_yaw_enu_rad=0.,
                disposition='accepted',disposition_s=12.01)]))


if __name__=='__main__':unittest.main()

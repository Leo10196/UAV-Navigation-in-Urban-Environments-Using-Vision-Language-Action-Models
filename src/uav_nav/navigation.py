"""The decision loop of one flight: take a frame, ask the model, hand the action to the execution bridge.

One frame request is outstanding at a time. Each action's goal is proposed to the
bridge, then committed against the frame that authorised it; a frame that has grown
too old or moved too far from where it was taken is discarded and taken again.
Actions in the same direction are handed on in motion; any other action starts once
the one before it has ended at rest. The records keep the field, phase and protocol
names that scoring and the dataset read.
"""
import copy
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import time

import numpy as np

from .action_protocol import OFFICIAL, execution_spec
from .bridge import PROTOCOL
from .sim import PROJECT_ROOT as ROOT, append_json, clean_env, dump_json
from .camera import _rotation, image_body_pose
from .model_ipc import history3, validate_result
from .openfly_actions import decode_details
from .scenario_metrics import NAVIGATION_PHASE
from .geometry import enu_to_ned_vector, wrap_radians
from .velocity_control import DIRECT_SPEED_CEILING_M_S

# Recorded with every decision; the name stays as recorded.
SCHEDULE = 'super_velocity_handoff_v1'
# A frame authorises an action only this soon and this near to where it was taken, unless the task sets its own.
OBSERVATION_LIMITS = {'max_image_age_s': 8., 'max_capture_displacement_m': 2.5}
_REOBSERVE_PROPOSAL_REASONS = frozenset(('stale_at_commit','prepared_trajectory_expired',
    'prepared_goal_expired_before_commit','prepared_reference_join_expired_or_base_changed',
    'rest_plan_requires_actual_rest_at_commit','line_start_requires_rest_on_its_origin'))


def inference_lead_seconds(latencies):
    """Measured capture-request-to-ready p95 plus 0.5s; default is 3.0s."""
    if not latencies:
        return 3.0
    if not all(math.isfinite(x) and x >= 0 for x in latencies):
        raise ValueError('Invalid capture-to-ready latency')
    return float(np.clip(np.percentile(latencies, 95)+.5, 1.5, 4.))


def yaw_degrees(state):
    rotation = _rotation(state.kinematics_estimated.orientation)
    return math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))


def action_target(position,yaw,action,*,previous_target=None,previous_yaw=None,continuation=False,
                  altitude_band=(.8,12.)):
    """ENU/FLU target of one official action, anchored to an approved boundary.

    A forward action, climb or descent is a line; a turn is a yaw goal.
    """
    spec=execution_spec(OFFICIAL)
    position=np.asarray(position,dtype=float)
    if position.shape!=(3,) or not np.isfinite(np.r_[position,yaw]).all():
        raise ValueError('Invalid action origin')
    origin=np.asarray(previous_target if continuation else position,dtype=float).copy()
    heading=float(previous_yaw if continuation else yaw)
    target=origin.copy();target_yaw=heading
    if action in (1,8,9):target[:2]+=spec['forward_m'][str(action)]*np.array([math.cos(heading),math.sin(heading)])
    elif action in (2,3):target_yaw+=math.radians(spec['turn_deg'] if action==2 else -spec['turn_deg'])
    elif action in (4,5):target[2]+=3. if action==4 else -3.
    else:raise ValueError('No moving primitive for this action')
    if not altitude_band[0]<=target[2]<=altitude_band[1]:
        raise ValueError('Target exceeds unchanged navigation altitude limits')
    kind='yaw' if action in (2,3) else 'line'
    return {'kind':kind,'position_m':target.tolist(),'yaw_rad':target_yaw,
            'origin_m':origin.tolist(),'origin_yaw_rad':heading,'action_id':action}


def same_direction(first,second):
    return (first in (1,8,9) and second in (1,8,9)) or first==second and first in (2,3)


def execution_env():
    """The bridge process's environment: the project sources and a small, fixed thread budget."""
    env=clean_env();env.pop('LD_LIBRARY_PATH',None)
    env.update(PYTHONPATH=str(ROOT/'src'),PATH='/usr/bin:/bin',MALLOC_ARENA_MAX='2',OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1')
    return env


def _capture_yaw(sample):
    q=image_body_pose(sample)['orientation']
    w,x,y,z=[float(q[k]) for k in ('w_val','x_val','y_val','z_val')]
    if not all(math.isfinite(v) for v in (w,x,y,z)) or abs(w*w+x*x+y*y+z*z-1.)>.01:
        raise ValueError('Invalid moving capture yaw quaternion')
    return math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))


def _stamp(sample):
    value = sample['checks']['image_timestamp_increasing']['timestamp']
    if type(value) is not int or value <= 0:
        raise ValueError('Invalid moving image timestamp')
    return value


class ObservationRequest:
    """One thread owns its capture connection and one model IPC request."""
    def __init__(self, owner, out, index, event, *, capture=None, sample=None, folder=None, request_id=None,
                 instruction=None):
        if type(index) is not int or not 0 <= index < owner.config['max_decisions']:
            raise RuntimeError('Decision budget exhausted before requesting another action')
        self.owner, self.out, self.index, self.event = owner, Path(out), index, event
        self.request_id = request_id or f'physical_{index:02d}'
        # A task may word one request differently, for example to name the action in flight.
        self.instruction = instruction
        self.folder = folder or f'moving_observation_{index:03d}'
        self.began = time.monotonic(); self.answers = queue.Queue(); self.value = None
        self.sample = self.images = self.timestamps = self.capture_ended = self.ready_at = None
        self.prefetched = capture is not None
        self.event('request_started', next_decision=index, request_id=self.request_id,
                   prefetched=self.prefetched)
        def work():
            try:
                current = capture(self.folder) if capture is not None else sample
                # The capture helper writes ended in finally. Read its completed
                # evidence file rather than its historically returned early copy.
                evidence = self.out/self.folder/'samples.jsonl'
                if evidence.is_file():
                    current = json.loads(evidence.read_text().splitlines()[0])
                if current.get('passed') is not True:
                    raise ValueError('Moving observation did not pass its camera checks')
                # Refuse a new navigation request without verified rigid camera
                # geometry. The image response, not the later pose RPC, owns
                # both capture position and capture heading.
                image_body_pose(current)
                frame = self.out/self.folder/'frames/000.png'
                if not frame.is_file():raise ValueError('Missing actual onboard frame')
                stamp = _stamp(current)
                if owner.timestamps and stamp <= owner.timestamps[-1]:
                    raise ValueError('Observation timestamp did not increase')
                ended = current['ended']['monotonic_ns']/1e9
                if not math.isfinite(ended) or ended > time.monotonic():
                    raise ValueError('Invalid completed capture clock')
                images = history3(owner.history+[str(frame.resolve())])
                timestamps = history3(owner.timestamps+[stamp])
                value = owner.worker.infer(self.request_id, instruction or owner.config['instruction'], images,
                    timeout=owner.config['inference_timeout_s'],
                    image_channel_order=owner.config['image_channel_order'],
                    prompt_protocol=owner.config.get('prompt_protocol','eval_raw'),
                    decoding_protocol=owner.config.get('decoding_protocol','strict_v1'))
                self.answers.put((True,(current,images,timestamps,ended,value,time.monotonic())))
            except BaseException as exc:self.answers.put((False,exc))
        self.thread = threading.Thread(target=work,name=f'moving-observation-{index}',daemon=True)
        self.thread.start()

    def poll(self):
        if self.value is not None:return self.value
        if time.monotonic()-self.began > self.owner.config['inference_timeout_s']:
            raise TimeoutError('Moving inference request timed out')
        try:ok, value = self.answers.get_nowait()
        except queue.Empty:return None
        if not ok:raise value
        self.sample,self.images,self.timestamps,self.capture_ended,value,self.ready_at = value
        protocol = self.owner.config.get('decoding_protocol','strict_v1')
        validate_result(value,decoding_protocol=protocol)
        if (type(value.get('action_id')) is not int or not 0 <= value['action_id'] <= 9
                or value.get('image_channel_order') != self.owner.config['image_channel_order']
                or value.get('prompt_protocol','eval_raw') != self.owner.config.get('prompt_protocol','eval_raw')):
            raise ValueError('Moving model result differs from the declared action/input protocol')
        self.value = value
        self.event('ready', next_decision=self.index,request_id=self.request_id,
            action_id=value['action_id'],capture_ended_monotonic_s=self.capture_ended,
            result_ready_monotonic_s=self.ready_at)
        return value

    def fresh(self,position,*,at=None):
        if self.poll() is None:return False
        age = (time.monotonic() if at is None else at)-self.capture_ended
        p = image_body_pose(self.sample)['position']
        captured = np.array([p[k] for k in ('x_val','y_val','z_val')])
        displacement = float(np.linalg.norm(np.asarray(position)-captured))
        limits = {key: self.owner.config.get(key, OBSERVATION_LIMITS[key])
                  for key in ('max_image_age_s', 'max_capture_displacement_m')}
        if age < 0 or age > limits['max_image_age_s']:
            raise TimeoutError(f"Moving observation older than {limits['max_image_age_s']:g}s; hover without consuming it")
        if not np.isfinite(captured).all() or displacement > limits['max_capture_displacement_m']:
            raise RuntimeError(f"Moving observation displaced more than {limits['max_capture_displacement_m']:g}m; hover without consuming it")
        return True

    def accept(self,position,*,authorization_receipt=None):
        now=time.monotonic();authorized=now
        if authorization_receipt is not None:
            receipt=authorization_receipt
            authorized=receipt['committed_monotonic_s']
            measured=receipt['state_at_commit']
            if (receipt.get('goal_id')!='action_'+str(self.index)
                    or type(receipt.get('goal_token')) is not int or receipt['goal_token']<=0
                    or type(receipt.get('control_epoch')) is not int or receipt['control_epoch']<0
                    or not self.ready_at<=authorized<=now
                    or not 0<=authorized-measured['observed_monotonic_s']<=.25
                    or not np.array_equal(np.asarray(position),np.asarray(measured['position_ned_m']))):
                raise ValueError('Invalid execution authorization receipt')
        if not self.fresh(position,at=authorized):raise RuntimeError('Model result is not ready')
        owner = self.owner; value = self.value
        if self.index != len(owner.result['decisions']):raise RuntimeError('Moving decision index mismatch')
        decoding = decode_details(value['raw_action'],protocol=owner.config.get('decoding_protocol','strict_v1'))
        record = {'index':self.index,'action_id':value['action_id'],'raw_action':value['raw_action'],
            'action_tokens':value['action_tokens'],'images':self.images,'timestamps':self.timestamps,
            'inference_schedule':owner.config['inference_schedule'],'prefetched':self.prefetched,'ipc_request_id':self.request_id,
            'prefetch_kind':getattr(self,'prefetch_kind','forward' if self.prefetched else 'stationary'),
            'request_age_s':authorized-self.began,'request_began_monotonic_s':self.began,
            'capture_ended_monotonic_s':self.capture_ended,'result_ready_monotonic_s':self.ready_at,
            'accepted_monotonic_s':authorized,
            'max_image_age_s':owner.config.get('max_image_age_s',OBSERVATION_LIMITS['max_image_age_s']),
            'image_channel_order':value['image_channel_order'],
            'prompt_protocol':value.get('prompt_protocol','eval_raw'),
            'decoding_protocol':owner.config.get('decoding_protocol','strict_v1'),
            'decoding':decoding,'rounded_action':decoding['rounded_action'],
            'inference_s':value['inference_s'],'executed':False}
        if getattr(self, 'instruction', None) is not None:
            record['instruction'] = self.instruction
        if authorization_receipt is not None:
            record.update(execution_authorization_receipt=authorization_receipt,
                          commit_ack_received_monotonic_s=now)
        record['capture_body_pose'] = image_body_pose(self.sample)
        record['capture_pose_protocol'] = record['capture_body_pose']['protocol']
        record['image_rpc_host_interval'] = self.sample.get('image_rpc_host_interval')
        if record['prefetch_kind']=='turn':
            record.update(capture_yaw_deg=self.capture_yaw_deg,
                capture_yaw_displacement_deg=self.capture_yaw_displacement_deg)
        owner.result['decisions'].append(record)
        owner.history.append(self.images[-1]);owner.timestamps.append(_stamp(self.sample))
        append_json(self.out/'model_decisions.jsonl',record)
        print('MODEL_FLIGHT_DECISION '+json.dumps(record),flush=True)
        if self.index:owner.result['reobservation_verified'] = True
        return record


class BridgeClient:
    """Bounded JSONL requests to one owned execution process, never other jobs."""
    def __init__(self,command,env,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.errors=(self.out/'bridge.stderr.log').open('x')
        self.process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=self.errors,text=True,bufsize=1,start_new_session=True)
        self.responses=queue.Queue();self.next_id=0;self.closed=False
        self.request_lock=threading.RLock();self.timed_out_requests={}
        self.request_timeouts=0;self.late_responses=0;self.close_result=None
        def read():
            try:
                for line in self.process.stdout:
                    try:self.responses.put(json.loads(line))
                    except ValueError:self.responses.put(RuntimeError('Non-JSON bridge response'))
            finally:self.responses.put(EOFError('Execution bridge closed stdout'))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        dump_json(self.out/'bridge_process.json',{'pid':self.process.pid,'owned':True,'command':command})

    def _client_event(self,event,**fields):
        # Failure-only diagnostics stay separate from matched request/response
        # receipts consumed by the independent execution-input audit.
        append_json(self.out/'bridge_client_events.jsonl',
                    {'monotonic_s':time.monotonic(),'event':event,**fields})

    def request(self,op,timeout=10.,**fields):
        with self.request_lock:
            if self.closed:raise RuntimeError('Execution bridge is closed')
            self.next_id+=1;identity=str(self.next_id)
            item={'op':op,'id':identity,**fields}
            self.process.stdin.write(json.dumps(item,allow_nan=False)+'\n');self.process.stdin.flush()
            deadline=time.monotonic()+timeout
            while True:
                try:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise queue.Empty
                    response=self.responses.get(timeout=remaining)
                except queue.Empty:
                    retired={'request':item,'timed_out_monotonic_s':time.monotonic(),'timeout_s':timeout}
                    self.timed_out_requests[identity]=retired;self.request_timeouts+=1
                    self._client_event('request_timeout',**retired)
                    raise TimeoutError('Execution bridge request timed out: '+op) from None
                if isinstance(response,BaseException):raise response
                if not isinstance(response,dict):raise RuntimeError('Non-object bridge response')
                response_id=str(response.get('id'))
                if response_id!=identity:
                    retired=self.timed_out_requests.get(response_id)
                    if retired is None:
                        self._client_event('unexpected_response',waiting_request=item,response=response)
                        raise RuntimeError('Execution response identity mismatch')
                    if response.get('op',retired['request']['op'])!=retired['request']['op']:
                        self._client_event('unexpected_response',waiting_request=item,response=response)
                        raise RuntimeError('Execution response operation mismatch')
                    del self.timed_out_requests[response_id];self.late_responses+=1
                    self._client_event('late_response_after_timeout',**retired,response=response,
                                       waiting_request_id=identity)
                    # The abandoned request keeps its original timeout. Its
                    # reply cannot complete or extend the current request.
                    continue
                append_json(self.out/'bridge_ipc.jsonl',{'monotonic_s':time.monotonic(),'request':item,'response':response})
                if response.get('ok') is not True:raise RuntimeError('Execution '+op+': '+str(response.get('error',response)))
                return response.get('result',response)

    def close(self):
        # Serialize shutdown with a request already in flight. RLock permits
        # the shutdown request below without creating another protocol owner.
        with self.request_lock:
            if self.closed:return copy.deepcopy(self.close_result)
            result={'passed':False,'pid':self.process.pid,'signals':[],'shutdown_acknowledged':False}
            try:
                if self.process.poll() is None:
                    resources=self.request('shutdown',timeout=8.)
                    result.update(resources=resources,shutdown_acknowledged=True)
                    if resources.get('passed') is not True:
                        result['error']='Execution bridge did not release all owned resources: '+str(resources)
                else:
                    result['error']='Owned bridge exited before shutdown acknowledgment'
                self.process.stdin.close();self.process.wait(timeout=5.)
            except BaseException as exc:
                result['error']=repr(exc)
                if self.process.poll() is None:
                    self.process.terminate();result['signals'].append('SIGTERM')
                    try:self.process.wait(timeout=5.)
                    except subprocess.TimeoutExpired:
                        result['termination_wait_timed_out']=True
                        result['error']+='; owned bridge did not exit within 5s termination wait'
            finally:
                self.closed=True
                self.reader.join(timeout=.5)
                if self.process.poll() is not None:
                    for stream in (self.process.stdin,self.process.stdout):
                        if stream is not None and not stream.closed:stream.close()
                self.errors.close()
            code=self.process.poll()
            result.update(returncode=code,process_exited=code is not None,process_exit_passed=code==0,
                request_timeouts=self.request_timeouts,late_responses=self.late_responses,
                unresolved_timed_out_request_ids=list(self.timed_out_requests),
                passed=code==0 and result['shutdown_acknowledged'] and not result['signals'] and 'error' not in result)
            dump_json(self.out/'bridge_shutdown.json',result)
            self.close_result=copy.deepcopy(result)
            return result


class Navigation:
    altitude_band_m = (.8, 12.)   # Metres above the landed start; a task sets its own.

    def __init__(self, worker, config, execution_config, run_dir):
        if execution_config.get('forward_reference') != 'line':
            raise ValueError('Every action flies the bridge\'s line or turn reference')
        yaw_rate = execution_config.get('yaw_rate_deg_s', 2.)
        if type(yaw_rate) not in (int, float) or not math.isfinite(yaw_rate) or not 0 < yaw_rate <= 10.:
            raise ValueError('Execution yaw_rate_deg_s must be finite and in(0,10]')
        self.yaw_rate_deg_s = float(yaw_rate)
        cruise = execution_config.get('cruise_speed_m_s', .5)
        if type(cruise) not in (int, float) or not math.isfinite(cruise) or not 0 < cruise <= DIRECT_SPEED_CEILING_M_S:
            raise ValueError(f'Execution cruise speed must be finite and in(0,{DIRECT_SPEED_CEILING_M_S}]')
        self.cruise_speed_m_s = float(cruise)
        # Measured speed that aborts the flight: the command cap plus .3 m/s.
        cap = execution_config.get('bridge_config', {}).get('max_speed_m_s', cruise)
        self.speed_envelope_m_s = .75 if cap <= .5 else cap+.3
        if (config.get('execution_protocol', OFFICIAL) != OFFICIAL
                or config.get('execution_spec', execution_spec(OFFICIAL)) != execution_spec(OFFICIAL)):
            raise ValueError('Navigation flies the official action scale')
        config = copy.deepcopy(config)
        config.update(inference_schedule=SCHEDULE, handoff_profile='baseline_v1',
                      cruise_speed_m_s=self.cruise_speed_m_s, navigation_timeout_s=1200.,
                      max_executed_actions=32, max_decisions=33, max_commanded_distance_m=180.,
                      yaw_rate_deg_s=self.yaw_rate_deg_s, forward_reference='line',
                      execution_protocol=OFFICIAL, execution_spec=execution_spec(OFFICIAL), turn_step_deg=30.)
        self.worker, self.config = worker, config
        self.execution_protocol, self.execution_spec = OFFICIAL, execution_spec(OFFICIAL)
        self.model_used = True
        self.execution_config = copy.deepcopy(execution_config)
        self.run_dir = Path(run_dir)
        self.bridge = None
        self.latencies = []
        self.pending = None
        self.observation_attempts = {}
        self.observe = None
        self.last_observation = None
        self.last_observation_monotonic_s = -math.inf
        self.history, self.timestamps = [], []
        self.result = {'passed': False, 'action_completed': False, 'model_action_executed': False,
                       'reobservation_verified': False, 'stop_reason': None, 'decisions': [],
                       'navigation_success_evaluated': False, 'completed_actions': 0,
                       'commanded_distance_m': 0., 'completed_distance_m': 0., 'actions': [],
                       'execution_protocol': OFFICIAL, 'execution_spec': self.execution_spec, 'turn_step_deg': 30.,
                       'controller_backend': PROTOCOL, 'inference_schedule': SCHEDULE,
                       'deferred_observation_refresh': 'inference_lead_before_expiry_v1',
                       'capture_pose_protocol': 'image_response_fixed_extrinsics_v1',
                       'execution_stage': 'navigation', 'model_used': self.model_used,
                       'action_boundaries': [], 'discarded_observations': [], 'errors': [], 'forward_handoffs': 0,
                       'turn_handoffs': 0, 'evidence_type': 'real_simulator'}

    def _event(self, name, **values):
        append_json(self.out/'navigation_events.jsonl',
                    {'event':name, 'monotonic_s':time.monotonic(), **values})

    def _open(self, ground):
        self.bridge = BridgeClient(self.execution_config['bridge_command'], execution_env(),
                                   self.run_dir/'execution_ipc')
        config = copy.deepcopy(self.execution_config.get('bridge_config', {}))
        config.update(run_dir=str(self.run_dir/'execution'),
                      ground_origin_ned_m=ground.tolist(),cruise_speed_m_s=self.cruise_speed_m_s)
        config.setdefault('airsim_port', self.config['moving_capture_endpoint']['port'])
        return self.bridge.request('configure', timeout=40., config=config)

    def _status(self):
        # A bridge snapshot may age during IPC or the read-only native monitor.
        # Re-read only stale samples; never renew the original physics timestamp.
        for _ in range(3):
            status = self.bridge.request('status')
            self.last_status = status
            if status.get('fault'):
                raise RuntimeError('Execution bridge fault: '+str(status['fault']))
            state = status['state']
            p = np.asarray(state['position_m'], dtype=float)
            v = np.asarray(state['velocity_m_s'], dtype=float)
            if (p.shape != (3,) or v.shape != (3,) or not np.isfinite(np.r_[p,v]).all()
                    or not self.altitude_band_m[0] <= p[2] <= self.altitude_band_m[1]
                    or np.linalg.norm(v) > self.speed_envelope_m_s):
                raise RuntimeError('Velocity tracking state exceeded altitude/speed envelope')
            observed = state['observed_monotonic_s']
            reported_age = status['state_age_s']
            now = time.monotonic()
            if (type(observed) not in (int,float) or type(reported_age) not in (int,float)
                    or not math.isfinite(observed) or not math.isfinite(reported_age)
                    or observed > now or reported_age < 0):
                raise RuntimeError('Invalid original physics sample clock')
            if reported_age > .25 or now-observed > .25:
                continue
            if self.observe is not None and now-self.last_observation_monotonic_s >= .10:
                # Existing telemetry/collision/estimated-pose checks are read-only.
                self.last_observation = self.observe()
                self.last_observation_monotonic_s = time.monotonic()
            if time.monotonic()-observed <= .25:
                return status
        raise RuntimeError('Velocity tracking status requires a fresh original physics sample after3 reads')

    def _goal(self, target, index):
        response=self.bridge.request('goal', **{k:target[k] for k in ('position_m','yaw_rad','kind')},
            **({'origin_m':target['origin_m']} if target.get('kind')=='line' else {}),
            speed_m_s=self.cruise_speed_m_s, yaw_rate_deg_s=self.yaw_rate_deg_s, goal_id='action_'+str(index))
        if (response.get('submitted') is not True or type(response.get('goal_token')) is not int
                or type(response.get('control_epoch')) is not int):
            raise RuntimeError('Bridge did not acknowledge a goal proposal')
        self._event('goal_proposed', index=index, target=target,goal_token=response['goal_token'])
        return response['goal_token'],response['control_epoch']

    def _wait_stopped(self, timeout=10.):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            status = self._status()
            if (np.linalg.norm(status['state']['velocity_m_s']) < .04
                    and np.linalg.norm(status['state']['body_rates_flu_rad_s']) < math.radians(.2)):
                return status
            time.sleep(.05)
        raise TimeoutError('Velocity tracking stopped-state deadline exceeded')

    def _at_rest(self, state, timeout=5.):
        """Wait until the vehicle has been still for three samples; the latest state either way.

        A line's endpoint counts as settled while the vehicle is still easing back
        from a small overshoot. The terminal check that follows a STOP takes one
        sample and must not land in that return.
        """
        deadline=time.monotonic()+timeout;still=0
        while still<3 and time.monotonic()<deadline:
            time.sleep(.05)
            state=self._status()['state']
            quiet=(np.linalg.norm(state['velocity_m_s'])<.03
                   and abs(state['body_rates_flu_rad_s'][2])<math.radians(.15))
            still=still+1 if quiet else 0
        return state

    def _request(self, sample=None, folder=None, context=None):
        if self.pending is not None:
            raise RuntimeError('Only one capture/inference request may be outstanding')
        index = len(self.result['decisions'])
        attempt = self.observation_attempts.get(index, 0)
        self.observation_attempts[index] = attempt+1
        # A discarded result consumes neither a model-history slot nor an action
        # index. Its real capture and IPC identity must nevertheless remain unique.
        identity = f'physical_{index:02d}_attempt_{attempt:03d}'
        folder = (folder if attempt == 0 and folder is not None
                  else f'moving_observation_{index:03d}_attempt_{attempt:03d}')
        context = copy.deepcopy(context)
        # Only an explicitly offline teacher may see execution context. The
        # actual model IPC remains instruction + real image history only.
        if (getattr(self.worker, 'model_used', True) is False
                and hasattr(self.worker, 'set_navigation_context')):
            self.worker.set_navigation_context(copy.deepcopy(context))
        instruction = self._instruction(context)
        self.pending = ObservationRequest(self,self.out,index,self._event,
            request_id=identity, folder=folder,
            **({} if instruction is None else {'instruction':instruction}),
            **({'sample':sample} if sample is not None else {'capture':self.capture_moving}))
        self.pending.schedule_context = context

    def _instruction(self, context):
        """The wording of one request when it differs from the task instruction; None keeps that."""
        return None

    def _observation_context(self, current, state, remaining, remaining_s, *, snapshot=None):
        """Archive the approved endpoint separately from the image-time pose."""
        return {'current_action': {'index': current['decision']['index'],
                                   'action_id': current['decision']['action_id']},
                'current_approved_target': copy.deepcopy(current['target']),
                'remaining_to_brake_s': remaining_s,
                'remaining_distance_m_or_angle_rad': remaining,
                'lead_s': inference_lead_seconds(self.latencies),
                'reference_progress':copy.deepcopy((snapshot or {}).get('progress')),
                'state_at_trigger': copy.deepcopy(state),
                'ground_origin_ned_m': self.ground.tolist()}

    def _ready(self):
        if self.pending is None:
            return None
        value = self.pending.poll()
        if value is not None and not getattr(self.pending, 'latency_recorded', False):
            self.latencies.append(self.pending.ready_at-self.pending.began)
            self.pending.latency_recorded = True
        return value

    def _discard_observation(self, state, reason, **measurements):
        request = self.pending
        record = {'request_id':request.request_id, 'decision_index':request.index,
                  'reason':reason, 'action_id':request.value['action_id'],
                  'action_tokens':request.value['action_tokens'],'raw_action':request.value['raw_action'],
                  'images':request.images, 'timestamps':request.timestamps,
                  'capture_ended_monotonic_s':request.capture_ended,
                  'result_ready_monotonic_s':request.ready_at,
                  'discarded_monotonic_s':time.monotonic(),
                  'state_at_authorization':copy.deepcopy(state),
                  'accepted':False, 'executed':False, **measurements}
        record['capture_body_pose'] = image_body_pose(request.sample)
        record['capture_pose_protocol'] = record['capture_body_pose']['protocol']
        record['image_rpc_host_interval'] = request.sample.get('image_rpc_host_interval')
        self.result['discarded_observations'].append(record)
        append_json(self.out/'discarded_observations.jsonl', record)
        self._event('observation_discarded', **record)
        self.pending = None

    def _capture_due(self,current,state,remaining,remaining_s,*,snapshot=None):
        return remaining_s<=inference_lead_seconds(self.latencies)

    def _validate_candidate(self, state, *, validation_context):
        """Check a ready observation without committing model/action history."""
        if not 0<=time.monotonic()-state['observed_monotonic_s']<=.25:
            raise RuntimeError('Decision acceptance requires a fresh original physics sample')
        if self._ready() is None:
            raise RuntimeError('Cannot authorize an unfinished model request')
        p = image_body_pose(self.pending.sample)['position']
        captured_position = np.asarray([p[k] for k in ('x_val','y_val','z_val')], dtype=float)
        actual_position = np.asarray(state['position_ned_m'], dtype=float)
        if (captured_position.shape != (3,) or actual_position.shape != (3,)
                or not np.isfinite(np.r_[captured_position,actual_position]).all()):
            raise ValueError('Invalid RGB capture or actual body position')
        age = time.monotonic()-self.pending.capture_ended
        position_displacement = float(np.linalg.norm(actual_position-captured_position))
        captured_yaw = _capture_yaw(self.pending.sample)
        actual_yaw = math.degrees(wrap_radians(math.pi/2-state['yaw_rad']))
        displacement = abs((captured_yaw-actual_yaw+180.)%360.-180.)
        measurements = {'capture_age_s':age, 'capture_displacement_m':position_displacement,
                        'capture_yaw_displacement_deg':displacement}
        if (age < 0 or age > self.config.get('max_image_age_s', OBSERVATION_LIMITS['max_image_age_s'])
                or position_displacement > self.config.get('max_capture_displacement_m', 2.5)
                or displacement > self.config.get('max_capture_yaw_displacement_deg', 8.)):
            self._discard_observation(state, 'stale_at_authorization',
                validation_context=validation_context, **measurements)
            return None
        return measurements

    def _accept(self, state, *, receipt=None):
        """Recheck the candidate, then commit immediately before authorization."""
        measurements = (self._validate_candidate(state, validation_context='authorization') if receipt is None else
                        {key:receipt[key] for key in ('capture_age_s','capture_displacement_m','capture_yaw_displacement_deg')})
        if measurements is None:
            return None
        decision = self.pending.accept(state['position_ned_m'],**({'authorization_receipt':receipt} if receipt is not None else {}))
        decision['inference_schedule'] = SCHEDULE
        decision['capture_yaw_displacement_deg'] = measurements['capture_yaw_displacement_deg']
        decision['capture_displacement_m'] = measurements['capture_displacement_m']
        decision['authorization_image_age_s'] = measurements['capture_age_s']
        decision['authorized_monotonic_s'] = time.monotonic() if receipt is None else receipt['committed_monotonic_s']
        decision['schedule_context'] = getattr(self.pending,'schedule_context',None)
        self._event('decision_authorized', index=decision['index'],
            request_id=decision['ipc_request_id'], action_id=decision['action_id'],
            **measurements)
        self.pending = None
        return decision

    def _begin(self, decision, state, previous=None):
        action = decision['action_id']
        if action not in (1,2,3,4,5,8,9) or action not in self.config.get('supported_action_ids',(action,)):
            raise ValueError('Unsupported official physical action')
        if sum(bool(row.get('executed')) for row in self.result['decisions']) >= self.config['max_executed_actions']:
            raise RuntimeError('Action budget exhausted before another goal was authorized')
        distance = (self.execution_spec['forward_m'][str(action)] if action in (1,8,9)
                    else 3. if action in (4,5) else 0.)
        if self.result['commanded_distance_m']+distance > self.config['max_commanded_distance_m']:
            raise RuntimeError('Navigation distance budget exhausted')
        continuation = previous is not None
        target = action_target(state['position_m'],state['yaw_rad'],action,
            altitude_band=self.altitude_band_m,continuation=continuation,
            previous_target=previous['target']['position_m'] if continuation else None,
            previous_yaw=previous['target']['yaw_rad'] if continuation else None)
        current = {'decision':decision,'target':target,'distance_m':distance,
                   'before':copy.deepcopy(state),'started_monotonic_s':time.monotonic()}
        current['goal_token'],current['control_epoch']=self._goal(target,decision['index'])
        return current

    def _commit(self,proposal,state,*,scripted=False):
        authorization=None
        if not scripted:
            if self._validate_candidate(state,validation_context='ready_before_commit') is None:
                self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason='stale_at_authorization')
                return None
            p=image_body_pose(self.pending.sample)['position']
            authorization={'capture_ended_monotonic_s':self.pending.capture_ended,
                'capture_position_ned_m':[p[k] for k in ('x_val','y_val','z_val')],
                'capture_yaw_ned_deg':_capture_yaw(self.pending.sample)}
        response=self.bridge.request('commit_goal',goal_token=proposal['goal_token'],authorization=authorization)
        if response.get('committed') is not True:
            reason=response.get('reason','commit_rejected')
            self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason=reason)
            if not scripted and self.pending is not None:
                self._discard_observation(state,reason,proposed_target=proposal['target'],goal_token=proposal['goal_token'])
            if reason in _REOBSERVE_PROPOSAL_REASONS:
                return None
            return {'rejected':True,'reason':reason,'goal_token':proposal['goal_token'],
                    'target':proposal['target']}
        receipt=response['receipt']
        if (receipt.get('goal_token')!=proposal['goal_token'] or receipt.get('control_epoch')!=proposal['control_epoch']
                or receipt.get('goal_id')!='action_'+str(proposal['decision']['index'])
                or receipt.get('authorization')!=authorization):
            raise RuntimeError('Actual goal commit receipt differs from the submitted token/epoch')
        decision=proposal['decision'] if scripted else self._accept(receipt['state_at_commit'],receipt=receipt)
        if scripted:self.result['decisions'].append(decision)
        proposal.update(decision=decision,before=copy.deepcopy(receipt['state_at_commit']),
                        started_monotonic_s=receipt['committed_monotonic_s'],commit_receipt=receipt)
        self.result['commanded_distance_m'] += proposal['distance_m']
        decision['executed'] = True
        if self.model_used:
            self.result['model_action_executed'] = True
        self._event('goal_authorized',index=decision['index'],target=proposal['target'],receipt=receipt)
        if response.get('fault'):
            self._event('goal_failed_after_authorization',index=decision['index'],receipt=receipt,fault=response['fault'])
            raise RuntimeError('Execution fault after actual goal authorization: '+str(response['fault']))
        return proposal

    def _remaining(self,current,state):
        target = current['target']; action=current['decision']['action_id']
        if action in (2,3):
            sign = 1. if action == 2 else -1.
            angle = sign*wrap_radians(target['yaw_rad']-state['yaw_rad'])
            # Braking uses the existing2deg/s^2 acceleration assumption;
            # only the cruise-rate divisor follows the execution setting.
            stop_distance=state['body_rates_flu_rad_s'][2]**2/(2*math.radians(2.))
            return angle, max(0.,angle-stop_distance)/math.radians(self.yaw_rate_deg_s)
        delta=np.asarray(target['position_m'])-state['position_m']
        origin=np.asarray(target['origin_m']); direction=np.asarray(target['position_m'])-origin
        direction/=np.linalg.norm(direction)
        remaining=float(np.dot(delta,direction))
        speed=max(0.,float(np.dot(state['velocity_m_s'],direction)))
        stop_distance=speed**2/(2*.5)
        return remaining,max(0.,remaining-stop_distance)/self.cruise_speed_m_s

    @staticmethod
    def _settled(current,state,snapshot=None):
        target=current['target']
        if current['decision']['action_id'] in (2,3):
            goal=(snapshot or {}).get('goal') or {}
            progress=(snapshot or {}).get('progress') or {}
            token=goal.get('token')
            # Low angular speed can occur in the tail of an unfinished turn.
            # Finish that approved reference before changing primitive types.
            if (goal.get('goal_id')!='action_'+str(current['decision']['index'])
                    or goal.get('kind')!='yaw' or type(token) is not int or token<=0
                    or progress.get('yaw_reference_goal_token')!=token
                    or progress.get('yaw_reference_complete') is not True):
                return False
        # Yaw must be still and on target before the next primitive: a forward leg
        # keeps the heading it starts with, and a turn overshoots most where its rate
        # is zero (.26deg at .95deg/s, .94deg at 2deg/s). Hover pitch/roll wobble of
        # .2-.3deg/s kept a stopped drone waiting about 1.6s (acceptance-03).
        roll_rate,pitch_rate,yaw_rate=state['body_rates_flu_rad_s']
        return (np.linalg.norm(np.asarray(state['position_m'])-target['position_m']) <= .15
                and abs(wrap_radians(state['yaw_rad']-target['yaw_rad'])) <= math.radians(.4)
                and np.linalg.norm(state['velocity_m_s']) < .04
                and abs(yaw_rate) < math.radians(.2)
                and math.hypot(roll_rate,pitch_rate) < math.radians(1.))

    def _finish(self, current,state,completion):
        decision=current['decision'];target=current['target'];index=decision['index']
        before=current['before'];actual_ned=state['position_ned_m']
        target_ned=(self.ground+enu_to_ned_vector(target['position_m'])).tolist()
        yaw_ned=lambda y:math.degrees(wrap_radians(math.pi/2-y))
        error=float(np.linalg.norm(np.asarray(state['position_m'])-target['position_m']))
        yaw_error=math.degrees(wrap_radians(target['yaw_rad']-state['yaw_rad']))
        if completion=='handoff' and decision['action_id'] in (1,8,9):
            direction=np.asarray(target['position_m'])-target['origin_m']
            direction/=np.linalg.norm(direction)
            progress=float(np.dot(np.asarray(state['position_m'])-target['position_m'],direction))
            if progress < -1e-8:
                raise RuntimeError('Forward action plane has not been crossed')
        else:
            if completion=='handoff' and decision['action_id'] in (2,3):
                sign=1. if decision['action_id']==2 else -1.
                progress=sign*wrap_radians(state['yaw_rad']-target['yaw_rad'])
                if progress < -1e-8:
                    raise RuntimeError('Turn action angle has not been crossed')
            if error > .15:
                raise RuntimeError('Stopped action target exceeds .15m completion tolerance')
        if abs(yaw_error) > 2.:
            raise RuntimeError('Action heading exceeds 2degree completion tolerance')
        row={'index':index,'decision_index':index,'action_id':decision['action_id'],
             'before_ned_m':before['position_ned_m'],'after_ned_m':actual_ned,
             'origin_ned_m':(self.ground+enu_to_ned_vector(target['origin_m'])).tolist(),
             'target_ned_m':target_ned,
             'actual_ned_m':actual_ned,'before_yaw_deg':yaw_ned(before['yaw_rad']),
             'after_yaw_deg':yaw_ned(state['yaw_rad']),
             'origin_yaw_ned_deg':yaw_ned(target['origin_yaw_rad']),
             'actual_yaw_deg':yaw_ned(state['yaw_rad']),
             'target_yaw_deg':yaw_ned(target['yaw_rad']),
             'started_monotonic_s':current['started_monotonic_s'],
             'ended_monotonic_s':time.monotonic(),'completion':completion,
             'target_error_m':error,'yaw_error_deg':yaw_error,
             'distance_m':current['distance_m'],'yaw_frame':'NED degrees',
             'boundary_speed_m_s':float(np.linalg.norm(state['velocity_m_s'])),
             'boundary_yaw_rate_deg_s':math.degrees(state['body_rates_flu_rad_s'][2])}
        self.result['actions'].append(row);self.result['action_boundaries'].append(row)
        self.result['completed_actions'] += 1
        self.result['completed_distance_m'] += current['distance_m']
        self.result['action_completed'] = True
        append_json(self.out/'action_boundaries.jsonl',row)

    def _terminal(self,decision,state):
        if self.observe is None:
            raise RuntimeError('Native read-only observation is required for terminal evidence')
        raw,position,velocity = self.observe()
        rate=math.degrees(float(raw.kinematics_estimated.angular_velocity.z_val))
        if np.linalg.norm(velocity) >= .04 or abs(rate) > .2:
            raise RuntimeError('Actual native terminal state has not stopped')
        self.last_observation = (raw,position,velocity)
        self.last_observation_monotonic_s = time.monotonic()
        if self.model_used:
            origin=decision.get('decoding',{}).get('stop_origin')
            reason='model_explicit_stop' if origin=='explicit' else 'decoder_fallback_stop'
            self.result.update(passed=origin=='explicit', stop_reason=reason,
                               terminal_decoding=decision.get('decoding'))
        else:
            self.result.update(passed=True, stop_reason='scripted_sequence_completed')
        self.result['terminal_state']={'position_ned_m':np.asarray(position).tolist(),
            'actual_ned_m':np.asarray(position).tolist(),'state_timestamp':int(raw.timestamp),
            'position_enu_m':state['position_m'],'yaw_enu_rad':state['yaw_rad'],
            'actual_yaw_deg':yaw_degrees(raw),'yaw_rate_deg_s':rate,
            'velocity_ned_m_s':np.asarray(velocity).tolist(),
            'monotonic_s':time.monotonic()}

    def _cleanup_error(self,where,error):
        text=where+': '+repr(error)
        self.result['passed']=False
        self.result['errors'].append(text)
        self._event('cleanup_error',where=where,error=repr(error))

    def _cleanup_observe(self):
        """Keep the native RPC loop and safety evidence alive during cleanup."""
        try:
            self.last_observation=self.observe()
            self.last_observation_monotonic_s=time.monotonic()
        except BaseException as exc:
            self._cleanup_error('Native handoff observation',exc)

    @staticmethod
    def _quiesced(status):
        return (status.get('control_publisher_quiesced') is True
                and status.get('control_active') is False
                and status.get('ownership_held') is False
                and status.get('control_lease_expired') is True)

    def _drain_pending_observation(self, maintain_hold=None, timeout_s=5.):
        """Discard an in-flight observation while preserving a healthy model IPC.

        A navigation fault does not cancel the model's already-sent request.
        Its capture/infer thread must finish before ModelClient.close owns the
        response queue. Never accept or execute its now-unneeded action.
        """
        if self.pending is None:return
        began=time.monotonic();deadline=began+timeout_s
        record={'request_id':self.pending.request_id,'timeout_s':timeout_s,
                'action_executed':False,'completed':False}
        try:
            while self.pending.thread.is_alive() and time.monotonic()<deadline:
                if maintain_hold is not None:maintain_hold()
                self._cleanup_observe()
                self.pending.thread.join(timeout=min(.05,max(0.,deadline-time.monotonic())))
            record['completed']=not self.pending.thread.is_alive()
            if not record['completed']:
                # Includes capture-before-infer: block any late model send once
                # the bounded cleanup period expires, before closing its pipes.
                self.worker.broken=True
                self._cleanup_error('Pending observation cleanup',
                    TimeoutError(f'Capture/inference thread did not finish within{timeout_s:g}s'))
        except BaseException as exc:
            record['error']=repr(exc)
            if self.pending.thread.is_alive():self.worker.broken=True
            self._cleanup_error('Pending observation cleanup',exc)
        finally:
            record['elapsed_s']=time.monotonic()-began
            self.result['pending_observation_cleanup']=record
            self._event('pending_observation_discarded',**record)
            if record['completed']:
                self.pending = None

    def _cleanup_bridge(self,call,airsim):
        """Take over a proved-quiescent publisher before slow process cleanup."""
        if self.bridge is None:return
        handoff={'quiescence_confirmed':False,'native_hold_started':False,
                 'forced_termination':False,'passed':False}
        self.result['native_control_handoff']=handoff
        hold=None
        try:
            try:
                status=self.bridge.request('stop',timeout=5.)
                self.result['bridge_stop']=status
                if status.get('fault'):
                    self._cleanup_error('Bridge fault at handoff',RuntimeError(str(status['fault'])))
                handoff['quiescence_confirmed']=self._quiesced(status)
                if not handoff['quiescence_confirmed']:
                    raise RuntimeError('Bridge did not acknowledge publisher quiescence')
            except BaseException as exc:
                self.result['bridge_stop_error']=repr(exc)
                self._cleanup_error('Bridge stop/quiescence',exc)
            process=getattr(self.bridge,'process',None)
            safe_to_take_over=handoff['quiescence_confirmed']
            if not safe_to_take_over and process is not None:
                # This PID was created by BridgeClient, never a pre-existing job.
                try:
                    if process.poll() is None:
                        process.terminate();handoff['forced_termination']=True
                        self._event('owned_bridge_terminated_before_native_takeover',pid=process.pid)
                    deadline=time.monotonic()+3.
                    while process.poll() is None and time.monotonic()<deadline:
                        self._cleanup_observe();time.sleep(.05)
                    safe_to_take_over=process.poll() is not None
                    handoff['bridge_exit_before_takeover']=process.poll()
                    if not safe_to_take_over:
                        self._cleanup_error('Native takeover blocked',RuntimeError('Owned bridge still alive without quiescence ACK'))
                except BaseException as exc:self._cleanup_error('Owned bridge termination',exc)
            if safe_to_take_over:
                try:
                    hold=call('moveByVelocityAsync',vx=0.,vy=0.,vz=0.,duration=20.,
                              yaw_mode=airsim.YawMode(True,0.))
                    handoff.update(native_hold_started=True,native_hold_duration_s=20.,
                                   native_hold_started_monotonic_s=time.monotonic())
                    self._event('native_handoff_hold_started',duration_s=20.,
                                after_quiescence=handoff['quiescence_confirmed'])
                except BaseException as exc:self._cleanup_error('Native handoff hold start',exc)
            closed=threading.Event();answer={}
            def close_owned_bridge():
                # No SDK or telemetry client is used by this worker.
                try:answer['result']=self.bridge.close()
                except BaseException as exc:answer['error']=exc
                finally:closed.set()
            worker=threading.Thread(target=close_owned_bridge,name='bridge-close',daemon=True)
            worker.start();next_observe=0.
            while not closed.is_set():
                now=time.monotonic()
                if now>=next_observe:
                    self._cleanup_observe();next_observe=time.monotonic()+.10
                # A healthy close is bounded by BridgeClient's transport/wait deadlines.
                # Reissue only our native hold if an exceptional slow close reaches15s.
                if hold is not None and now-handoff['native_hold_started_monotonic_s']>15.:
                    self._cleanup_error('Slow bridge cleanup',TimeoutError('Owned bridge close exceeded15s'))
                    replacement=call('moveByVelocityAsync',vx=0.,vy=0.,vz=0.,duration=20.,
                                     yaw_mode=airsim.YawMode(True,0.))
                    handoff.setdefault('renewals',[]).append({'monotonic_s':now,'previous_hold_preempted':True})
                    hold=replacement;handoff['native_hold_started_monotonic_s']=time.monotonic()
                closed.wait(.02)
            worker.join(timeout=.1)
            if 'error' in answer:
                self.result['bridge_shutdown']={'passed':False,'error':repr(answer['error'])}
                self._cleanup_error('Owned bridge close',answer['error'])
            else:
                self.result['bridge_shutdown']=answer['result']
                if answer['result'].get('passed') is not True:
                    self._cleanup_error('Owned bridge close',RuntimeError(str(answer['result'])))
            # A failed stop without a process handle must first prove shutdown.
            if hold is None and not safe_to_take_over:
                shutdown=self.result.get('bridge_shutdown',{})
                dead=(process is not None and process.poll() is not None
                      or shutdown.get('returncode') is not None)
                if dead:
                    hold=call('moveByVelocityAsync',vx=0.,vy=0.,vz=0.,duration=20.,
                              yaw_mode=airsim.YawMode(True,0.))
                    handoff.update(native_hold_started=True,bridge_exit_before_takeover=shutdown.get('returncode'))
                else:self._cleanup_error('Native takeover blocked',RuntimeError('Bridge exit not confirmed'))
            handoff['passed']=(handoff['quiescence_confirmed'] and hold is not None
                               and self.result.get('bridge_shutdown',{}).get('passed') is True)
        except BaseException as exc:
            self._cleanup_error('Bridge/native handoff',exc)
        finally:
            def maintain_pending_hold():
                nonlocal hold
                if hold is not None and time.monotonic()-handoff['native_hold_started_monotonic_s']>15.:
                    replacement=call('moveByVelocityAsync',vx=0.,vy=0.,vz=0.,duration=20.,
                                     yaw_mode=airsim.YawMode(True,0.))
                    handoff.setdefault('renewals',[]).append({'monotonic_s':time.monotonic(),
                        'previous_hold_preempted':True,'reason':'pending_observation_cleanup'})
                    hold=replacement;handoff['native_hold_started_monotonic_s']=time.monotonic()
            # Keep the native hold active while the background receiver drains.
            # A short join followed by broken=True used to SIGTERM a healthy
            # worker whenever a navigation fault interrupted its normal inference.
            self._drain_pending_observation(maintain_pending_hold)
            if hold is not None:
                try:
                    handoff['native_hold_cancel_ack']=call('cancelLastTask')
                    deadline=time.monotonic()+2.
                    while (getattr(hold,'result',None) is None and getattr(hold,'error',None) is None
                           and time.monotonic()<deadline):
                        self._cleanup_observe();time.sleep(.05)
                    if getattr(hold,'result',None) is None and getattr(hold,'error',None) is None:
                        raise TimeoutError('Native hold cancellation did not acknowledge within2s')
                    value=hold.get()
                    handoff['native_hold_return_value']=value
                    handoff['native_hold_completion']='deliberately_preempted' if value is False else 'completed'
                    if type(value) is not bool:
                        raise RuntimeError('Native handoff hold did not acknowledge with bool')
                except BaseException as exc:
                    handoff['passed']=False;self._cleanup_error('Native hold acknowledgment',exc)
            self._event('native_control_handoff_complete',**handoff)

    def _after_action_boundary(self, current, state, successor=None):
        """Optional task completion hook; the shared executor owns all targets."""
        return False

    def _sequence(self, first_sample, ids=None):
        script=iter(ids) if ids is not None else None
        def next_script():
            return {'index':len(self.result['decisions']),'action_id':next(script),
                'source':'controller_diagnostic',
                'model_used':False,'executed':False}

        current=None;queued=None;proposal=None;candidate=None;rejected=None;stable=0;drain=False
        # With straight references the next action starts on the approved endpoint of the
        # action last completed at a settled stop, not on the pose measured there.
        anchor=None
        def started_from(completed):
            return None if completed is None else {
                **self._observation_context(completed,state,0.,0.,snapshot=snapshot),'stationary':True}
        start=time.monotonic();budget=self.config['navigation_timeout_s']
        if script is None:self._request()
        else:candidate=next_script()
        while True:
            if time.monotonic()-start>budget:
                raise TimeoutError('Navigation time budget exhausted')
            snapshot=self._status();state=snapshot['state']
            if candidate is None and self.pending is not None:
                candidate=self._ready()
                if candidate is not None:snapshot=self._status();state=snapshot['state']

            if proposal is not None:
                pending=snapshot.get('pending_goal')
                if pending is None or pending['goal']['token']!=proposal['goal_token']:
                    raise RuntimeError('Bridge lost the outstanding goal proposal')
                if pending['phase']=='rejected' and pending.get('reason') in _REOBSERVE_PROPOSAL_REASONS:
                    self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason=pending['reason'])
                    if script is None:
                        self._discard_observation(state,pending['reason'],proposed_target=proposal['target'],
                            goal_token=proposal['goal_token'])
                    retry=proposal['decision'] if script is not None else None
                    proposal=None;candidate=retry;drain=current is not None
                elif pending['phase']=='rejected':
                    rejected={'goal_token':proposal['goal_token'],'target':proposal['target'],
                        'reason':pending.get('reason')}
                    self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason='goal_rejected')
                    if script is None:
                        self._discard_observation(state,'goal_rejected',
                            goal_token=rejected['goal_token'],proposed_target=rejected['target'],
                            rejection_reason=rejected['reason'])
                    self.result.setdefault('rejected_goals',[]).append(rejected)
                    self._event('goal_rejected',**rejected)
                    proposal=None;candidate=None
                elif pending['phase']=='ready':
                    committed=self._commit(proposal,state,scripted=script is not None)
                    if committed is None:
                        retry=proposal['decision'] if script is not None else None
                        proposal=None;candidate=retry
                        drain=current is not None
                    elif committed.get('rejected'):
                        proposal=None;candidate=None
                        rejected=committed
                        self.result.setdefault('rejected_goals',[]).append(rejected)
                        self._event('goal_rejected',**rejected)
                    else:
                        proposal=None;candidate=None
                        if current is None:current=committed
                        else:
                            queued=committed
                            key='turn_handoffs' if current['decision']['action_id'] in (2,3) else 'forward_handoffs'
                            self.result[key]+=1
                            self._event('same_direction_extension',previous_index=current['decision']['index'],
                                next_index=queued['decision']['index'],measured_state=state)
                elif script is None and self._validate_candidate(state,validation_context='waiting_for_bridge') is None:
                    self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason='stale_at_authorization')
                    proposal=None;candidate=None;drain=current is not None

            if rejected is not None and current is None:
                raise RuntimeError('Bridge rejected an unexecuted goal after the approved action ended: '+str(rejected['reason']))
            if proposal is None and script is None and candidate is not None and current is not None:
                measurements = self._validate_candidate(state,validation_context='waiting_for_current_primitive')
                if measurements is None:
                    candidate=None
                elif (candidate['action_id'] != 0
                        and not same_direction(current['decision']['action_id'], candidate['action_id'])
                        and not self._settled(current,state,snapshot)
                        and measurements['capture_age_s'] + inference_lead_seconds(self.latencies)
                            >= self.config.get('max_image_age_s', OBSERVATION_LIMITS['max_image_age_s'])):
                    # The completed request is no longer useful for the wait
                    # ahead. Recapture while the approved primitive still runs,
                    # rather than first paying that latency at its endpoint.
                    # STOP, goal proposals and accepted history stay intact.
                    self._discard_observation(state,'refresh_before_expiry',
                        validation_context='waiting_for_current_primitive', **measurements)
                    candidate=None
            if current is None and proposal is None:
                if candidate is None:
                    if self.pending is None:self._request(context=started_from(anchor))
                    time.sleep(.05);continue
                action=candidate['action_id']
                if action==0:
                    state=self._at_rest(state)
                    decision=self._accept(state) if script is None else candidate
                    if decision is None: candidate=None;continue
                    if script is not None:self.result['decisions'].append(decision)
                    self._terminal(decision,state);return
                decision=({'index':self.pending.index,'action_id':action} if script is None else candidate)
                proposal=self._begin(decision,state,previous=anchor)
                continue
            if current is None:
                time.sleep(.05);continue

            remaining,remaining_s=self._remaining(current,state)
            if (not drain and queued is None and proposal is None and rejected is None and candidate is None and self.pending is None
                    and self._capture_due(current,state,remaining,remaining_s,snapshot=snapshot)):
                if script is None:self._request(context=self._observation_context(current,state,remaining,remaining_s,snapshot=snapshot))
                else:
                    candidate=next_script()
                    self._event('scripted_decision_ready',decision_index=candidate['index'],model_used=False)
            if (not drain and candidate is not None and queued is None and proposal is None and rejected is None
                    and same_direction(current['decision']['action_id'],candidate['action_id'])):
                decision=({'index':self.pending.index,'action_id':candidate['action_id']} if script is None else candidate)
                proposal=self._begin(decision,state,previous=current)
            if queued is not None and remaining<=0.:
                self._finish(current,state,'handoff')
                if self._after_action_boundary(current,state,successor=queued):return
                current=queued;queued=None;stable=0
                current['before']=copy.deepcopy(state)
                current['started_monotonic_s']=time.monotonic()
            elif queued is None:
                stable=stable+1 if self._settled(current,state,snapshot) else 0
                if stable>=3:
                    self._finish(current,state,'stopped')
                    if self._after_action_boundary(current,state):
                        if proposal is not None:
                            self.bridge.request('cancel_goal',goal_token=proposal['goal_token'],reason='task_completed')
                            if self.pending is not None:
                                self._discard_observation(state,'task_completed_before_goal_commit',
                                    proposed_target=proposal['target'],goal_token=proposal['goal_token'])
                        return
                    anchor=current
                    current=None;stable=0;drain=False
                    if rejected is None and proposal is None and candidate is None and self.pending is None:
                        if script is not None:candidate=next_script()
                        else:self._request(context=started_from(anchor))
            time.sleep(.05)

    def _initial_hold(self):
        """Qualify ten contiguous stable seconds after native control handover.

        Switching from the parent's native position hold to velocity tracking
        may have a bounded acquisition transient. The original anchor/drift
        bound applies throughout acquisition; only the stable-window clock
        restarts when the original speed bound is exceeded.
        """
        status=self._status();anchor=np.asarray(status['state']['position_m'])
        began=time.monotonic();deadline=began+25.;stable_since=None
        evidence={'passed':False,'started_monotonic_s':began,'deadline_s':25.,
            'required_stable_s':10.,'speed_limit_m_s':.05,'drift_limit_m':.20,
            'anchor_enu_m':anchor.tolist(),'maximum_speed_m_s':0.,'maximum_drift_m':0.,
            'stable_window_resets':0,'stable_started_monotonic_s':None,
            'initial_settling_s':None,'ended_monotonic_s':None}
        self.result['hover_10s_passed']=False
        self.result['initial_hover']=evidence
        try:
            while True:
                sample=status['state'];now=time.monotonic()
                drift=float(np.linalg.norm(np.asarray(sample['position_m'])-anchor))
                speed=float(np.linalg.norm(sample['velocity_m_s']))
                evidence['maximum_drift_m']=max(evidence['maximum_drift_m'],drift)
                evidence['maximum_speed_m_s']=max(evidence['maximum_speed_m_s'],speed)
                if drift>.20:
                    raise RuntimeError('Ten-second velocity hover drift exceeded .20m during acquisition')
                if speed<=.05:
                    if stable_since is None:
                        stable_since=now
                        evidence['stable_started_monotonic_s']=now
                        evidence['initial_settling_s']=now-began
                        self._event('initial_hover_stable_window_started',
                            started_monotonic_s=now,elapsed_since_handover_s=now-began)
                    if now-stable_since>=10. and now<=deadline:
                        evidence['passed']=True
                        self.result['hover_10s_passed']=True
                        return
                elif stable_since is not None:
                    evidence['stable_window_resets']+=1
                    self._event('initial_hover_stable_window_reset',speed_m_s=speed,
                        stable_elapsed_s=now-stable_since)
                    stable_since=None
                    evidence['stable_started_monotonic_s']=None
                    evidence['initial_settling_s']=None
                if now>=deadline:
                    raise TimeoutError('Velocity handover did not provide ten contiguous stable hover seconds within25s')
                time.sleep(min(.05,max(0.,deadline-now)))
                status=self._status()
        finally:
            evidence['ended_monotonic_s']=time.monotonic()
            evidence['elapsed_s']=evidence['ended_monotonic_s']-began
            evidence['stable_elapsed_s']=0. if stable_since is None else evidence['ended_monotonic_s']-stable_since
            self._event('initial_hover_qualification',**evidence)

    def run(self, *, call, observe, wait_for, capture, set_phase, airsim, out,
            first_sample, capture_moving=None, ground_origin_ned_m=None):
        self.out=Path(out);self.ground=np.asarray(ground_origin_ned_m,dtype=float)
        self.capture_moving=capture_moving
        self.observe=observe
        if self.ground.shape!=(3,) or not np.isfinite(self.ground).all():
            raise ValueError('Measured landed body origin is required')
        if self.model_used and capture_moving is None:
            raise ValueError('Navigation requires an independent moving RGB connection')
        dump_json(self.out/'model_flight_config.json',self.config)
        set_phase(NAVIGATION_PHASE)
        try:
            self._open(self.ground)
            self.bridge.request('start_tracking')
            self._initial_hold()
            self._sequence(first_sample)
            return self.result
        except BaseException as exc:
            self.result.update(passed=False,stop_reason='error',error=f'{type(exc).__name__}: {exc}',
                               interrupted=isinstance(exc,KeyboardInterrupt))
            self.result['errors'].append(self.result['error'])
            raise
        finally:
            self._cleanup_bridge(call,airsim)
            dump_json(self.out/'model_navigation.json',self.result)

"""Execution bridge for flights the model steers by sight alone (JSON Lines on stdin/stdout).

The bridge tracks references it builds itself: a straight line for a forward
action (level) or a climb or descent (vertical), a bounded rotation for a turn.
It reads the vehicle's own state and nothing else; what stands in the way is the
model's business, decided from its camera, and a collision ends the flight.

No command in this process arms, takes off, lands or changes API control.
Configure starts only the state poll; start_tracking is required before any
control RPC is sent. Velocity commands stream at 10 Hz with a 1 s lease.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

from .geometry import (BoundedYawReference, LineReference, finite_vector, ned_to_enu_vector,
    ned_frd_to_enu_flu_quaternion, yaw_from_quaternion, wrap_radians)
from .velocity_control import (DIRECT_SPEED_CEILING_M_S, VelocityTracker, sdk_velocity_arguments,
    execution_speed_limits)


# Recorded as every flight's controller_backend; the name stays as recorded.
PROTOCOL = "super_velocity_physical_v1"
CONTROL_DT_S = .1
STATE_DT_S = .02
STATE_FRESH_S = .25
COMMAND_LEASE_S = 1.
SDK_TRANSPORT_TIMEOUT_S = 3
FAST_MSGPACK_TARGET=Path(__file__).resolve().parents[2]/".venv-execution/vendor/msgpack-c/msgpack"
_FAST_CODEC_LOCK=threading.Lock()
# An observation may authorise a goal only this soon and this near to where its
# image was taken. A line accelerates and brakes at the last value.
SETTINGS = {'max_image_age_s': 8., 'max_capture_displacement_m': 2.5,
            'max_capture_yaw_displacement_deg': 8., 'line_acceleration_m_s2': .8}
OPTIONAL_SETTINGS = ('yaw_reference_acceleration_rad_s2',)   # Default: the tracker's yaw slew limit.


def install_fast_rpc_codec():
    # State and publisher connections start concurrently. Never expose the
    # alias module while its C-extension package is only partially initialized.
    with _FAST_CODEC_LOCK:
        return _install_fast_rpc_codec()


def _install_fast_rpc_codec():
    """Swap only this process's RPC socket codec, retaining the legacy package.

    The vendored1.0.8 package is loaded under its own module namespace. The
    old SDK still owns request IDs, callbacks and transport; wire packing keeps
    legacy raw/UTF8 semantics rather than modern bin-default semantics.
    """
    import msgpackrpc.transport.tcp as transport
    alias="_uav_execution_msgpack"
    if alias not in sys.modules:
        source=FAST_MSGPACK_TARGET/"__init__.py"
        if not source.is_file():raise RuntimeError("Missing isolated msgpack C vendor; run scripts/bridge-env.sh")
        spec=importlib.util.spec_from_file_location(alias,source,submodule_search_locations=[str(FAST_MSGPACK_TARGET)])
        module=importlib.util.module_from_spec(spec);sys.modules[alias]=module
        try:spec.loader.exec_module(module)
        except BaseException:sys.modules.pop(alias,None);raise
    fast=sys.modules[alias]
    if fast.__version__!="1.0.8" or not fast.Unpacker.__module__.endswith("._cmsgpack"):
        raise RuntimeError("Execution RPC requires pinned msgpack1.0.8 C codec")
    if not getattr(transport.BaseSocket,"_uav_fast_codec",False):
        def socket_init(instance,stream,encodings):
            if encodings[0] not in ("utf-8",None) or encodings[1] not in ("utf-8",None):
                raise ValueError("Unreviewed legacy RPC encoding")
            instance._stream=stream
            instance._packer=fast.Packer(use_bin_type=False,default=lambda value:value.to_msgpack())
            instance._unpacker=fast.Unpacker(raw=encodings[1] is None,strict_map_key=False,max_buffer_size=8*1024**2)
        transport.BaseSocket.__init__=socket_init
        transport.BaseSocket._uav_fast_codec=True
    return fast


def vector(value):
    return [float(value.x_val),float(value.y_val),float(value.z_val)]


def quaternion(value):
    return [float(value.w_val),float(value.x_val),float(value.y_val),float(value.z_val)]


def state_record(state, pose, origin, began, ended, wall_midpoint_ns):
    k = state.kinematics_estimated
    p = finite_vector(vector(k.position)); v = finite_vector(vector(k.linear_velocity))
    actual = finite_vector(vector(pose.position))
    q = ned_frd_to_enu_flu_quaternion(quaternion(k.orientation))
    rates_frd = finite_vector(vector(k.angular_velocity))
    rates_flu = rates_frd*np.array([1.,-1.,-1.])
    if np.linalg.norm(p-actual) > .15: raise RuntimeError("Estimated/actual body position differs by >0.15m")
    acceleration=ned_to_enu_vector(vector(k.linear_acceleration)).tolist()
    position=ned_to_enu_vector(p-origin).tolist(); velocity=ned_to_enu_vector(v).tolist()
    return {"timestamp_ns":int(state.timestamp),"timestamp":int(state.timestamp),"observed_monotonic_s":ended,
        "rpc_began_monotonic_s":began,"rpc_duration_s":ended-began,
        "host_wall_midpoint_ns":int(wall_midpoint_ns),"position_ned_m":p.tolist(),
        "actual_position_ned_m":actual.tolist(),"position_m":position,"position_enu_m":position,
        "velocity_m_s":velocity,"velocity_enu_m_s":velocity,"quaternion_wxyz":q.tolist(),
        "yaw_rad":yaw_from_quaternion(q),"body_rates_flu_rad_s":rates_flu.tolist(),
        "angular_velocity_flu_rad_s":rates_flu.tolist(),"linear_acceleration_enu_m_s2":acceleration,
        "landed_state":int(state.landed_state),"source":"SimpleFlight perfect-state feedback; not VIO"}


class PhysicsTickCache:
    """Duplicate physics timestamps do not make the retained sample younger."""
    def __init__(self):
        self.current=None

    def accept(self,candidate,now):
        if self.current is not None:
            if candidate["timestamp_ns"]<self.current["timestamp_ns"]:
                raise RuntimeError("State physics timestamp rolled back")
            if candidate["timestamp_ns"]==self.current["timestamp_ns"]:
                if now-self.current["observed_monotonic_s"]>COMMAND_LEASE_S:
                    raise TimeoutError("No new physics state within1s")
                return self.current,False
        self.current=candidate
        return candidate,True


class HostObservationClock:
    """Host wall stamps are observations, never a fixed simulation-clock rate."""
    def __init__(self):self.last_monotonic_s=None;self.last_wall_ns=None

    def observe(self,monotonic_s,wall_ns):
        if (not math.isfinite(monotonic_s) or int(wall_ns)<=0 or
                self.last_monotonic_s is not None and monotonic_s<self.last_monotonic_s):
            raise RuntimeError("Host observation monotonic clock rolled back/invalid")
        if self.last_wall_ns is not None and int(wall_ns)<self.last_wall_ns:
            raise RuntimeError("Host wall clock rolled back")
        self.last_monotonic_s=monotonic_s;self.last_wall_ns=int(wall_ns)


def simulation_time_s(state):
    """AirSim's original clock is the single time base for physical references."""
    stamp=state["timestamp_ns"]
    if type(stamp) is not int or stamp<=0:raise ValueError("Invalid AirSim simulation timestamp")
    return stamp/1e9


def next_periodic_deadline(previous_deadline,now,period_s):
    """Never compensate for startup/overrun with an immediate catch-up burst."""
    target=previous_deadline+period_s
    return target if target>now else now+period_s


class ControlOwnership:
    def __init__(self, host, port, vehicle):
        key = hashlib.sha256(f"{host}:{port}:{vehicle}".encode()).hexdigest()[:20]
        self.path = Path("/tmp")/("uav-bridge-control-"+key+".lock")
        self.stream = None

    def acquire(self):
        if self.stream is not None: return
        stream = self.path.open("a+")
        try: fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close(); raise RuntimeError("Another execution bridge owns this vehicle") from None
        self.stream = stream
        stream.seek(0); stream.truncate(); stream.write(str(os.getpid())+"\n"); stream.flush()

    def release(self):
        if self.stream is not None:
            fcntl.flock(self.stream,fcntl.LOCK_UN); self.stream.close(); self.stream=None


class Bridge:
    SPEED_CEILING_M_S=DIRECT_SPEED_CEILING_M_S

    def __init__(self):
        self.lock=threading.RLock();self.condition=threading.Condition(self.lock)
        self.quit=threading.Event();self.threads=[];self.config=None
        self.mode="unconfigured";self.state=None;self.fault=None
        self.trajectory=None;self.goal=None;self.yaw_reference=None
        self.pending_goal=None;self.last_goal_transaction=None
        self.last_goal_token=0
        self.native_transport_errors=[]
        self.last_control=None;self.clock_offset_ns=None
        self.latest_control_candidate=None;self.compute_sequence=0;self.control_epoch=0
        self.control_tasks={};self.cancel_tasks={};self.cancel_epoch=None
        self.update_cancellations={};self.pending_update_cancel_id=None
        self.update_cancel_sequence=0;self.previous_update_handoff=None
        self.cancel_ack_epoch=None;self.cancel_ack_received=True;self.cancel_future=None
        self.publisher_inflight=False;self.publisher_ready=False;self.publisher_thread_id=None
        self.ownership=None
        self.control_pending=False;self.control_active=False;self.control_pending_since=None
        self.stop_stable_ticks=0;self.stop_requested=False;self.stop_deadline_monotonic_s=None;self.sequence=0
        self.stop_native_error_start=None;self.stop_physical_confirmed=False
        self.tracker=VelocityTracker()
        self.settings=dict(SETTINGS)

    def configure(self, config):
        if self.config is not None:
            raise RuntimeError('Bridge is already configured')
        settings = {**SETTINGS, **{key: config[key] for key in (*SETTINGS, *OPTIONAL_SETTINGS) if key in config}}
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in settings.values()):
            raise ValueError('Direct bridge settings must be positive finite numbers')
        self.settings = settings
        return self._start(config)

    def _workers(self):
        return (('state_control', self._state_control_loop),
                ('control_publisher', self._control_publisher_loop), ('watchdog', self._watchdog_loop))

    def _sources_fresh(self, now=None):
        now = time.monotonic() if now is None else now
        return self.state is not None and 0 <= now-self.state['observed_monotonic_s'] <= STATE_FRESH_S

    def set_goal(self, request):
        kind = request.get('kind')
        position = finite_vector(request['position_m']); yaw = float(request['yaw_rad'])
        yaw_limit = float(request.get('yaw_rate_deg_s', 2.)); speed = float(request.get('speed_m_s', .5))
        if kind not in ('line', 'yaw') or not math.isfinite(yaw):
            raise ValueError('The direct bridge flies line and yaw goals')
        if not 0 < yaw_limit <= 10 or not math.isfinite(speed) or not 0 < speed <= 2.:
            raise ValueError('Invalid goal speed or yaw rate')
        origin = finite_vector(request['origin_m']) if kind == 'line' else None
        with self.lock:
            self._ready_for_control()
            if not self.control_active or self.stop_requested:
                raise RuntimeError('Tracking must be active')
            if self.pending_goal is not None:
                raise RuntimeError('Another goal proposal is pending')
            token = self._next_goal_token_locked()
            goal = {'goal_id': str(request.get('goal_id', request.get('id', token))), 'kind': kind,
                    'position_m': position.tolist(), 'yaw_rad': yaw, 'token': token,
                    'proposed_monotonic_s': time.monotonic(), 'speed_m_s': speed}
            refusal = None
            if kind == 'line':
                goal['origin_m'] = origin.tolist()
                refusal = self._line_start_locked(goal, simulation_time_s(self.state), self.state).get('reason')
            self.pending_goal = {'goal': goal, 'epoch': self.control_epoch,
                                 'yaw_limit_rad_s': math.radians(yaw_limit),
                                 **({'phase': 'ready'} if refusal is None else {'phase': 'rejected', 'reason': refusal})}
            self._log('goal_transactions.jsonl', {'event': 'proposal', 'control_epoch': self.control_epoch, **goal})
            return {'accepted': False, 'submitted': True, 'goal_id': goal['goal_id'], 'goal_token': token,
                    'control_epoch': self.control_epoch, 'kind': kind}

    def _line_start_locked(self, goal, now, state):
        """Where the reference of a proposed line starts, or why the line is refused.

        A line that continues the line in force starts from that reference's
        present position and speed, so cruise is held across the boundary. Any
        other line starts at rest on its origin, where the vehicle must be.
        """
        origin = np.asarray(goal['origin_m']); target = np.asarray(goal['position_m'])
        delta = target-origin; length = float(np.linalg.norm(delta))
        # A forward action flies level and a climb or descent straight up or down; no action is diagonal.
        if length < 1e-3 or min(float(np.linalg.norm(delta[:2])), abs(float(delta[2]))) > 1e-6:
            return {'reason': 'line_must_be_horizontal_or_vertical_and_nonzero'}
        active = self.trajectory if self.goal['kind'] == 'line' else None
        if (active is not None and np.linalg.norm(active.target_m-origin) <= 1e-6
                and float(active.direction@(target-origin))/length >= 1.-1e-6):
            position, velocity, _, _ = active.sample(now)
            return {'position_m': position, 'speed_m_s': float(np.linalg.norm(velocity)), 'extends_reference': True}
        if (np.linalg.norm(np.asarray(state['position_m'])-origin) > .3
                or np.linalg.norm(state['velocity_m_s']) > .1):
            return {'reason': 'line_start_requires_rest_on_its_origin'}
        return {'position_m': origin, 'speed_m_s': 0., 'extends_reference': False}

    def _stale(self, authorization, state, committed):
        """Age and displacement of the authorising image at commit, and whether they exceed the limits."""
        capture = float(authorization['capture_ended_monotonic_s'])
        yaw = float(authorization['capture_yaw_ned_deg'])
        displacement = float(np.linalg.norm(
            np.asarray(state['position_ned_m'])-finite_vector(authorization['capture_position_ned_m'])))
        actual_yaw = math.degrees(wrap_radians(math.pi/2-state['yaw_rad']))
        measurements = {'capture_age_s': committed-capture, 'capture_displacement_m': displacement,
                        'capture_yaw_displacement_deg': abs((actual_yaw-yaw+180.) % 360.-180.)}
        limits = self.settings
        stale = (not math.isfinite(capture) or not math.isfinite(yaw)
                 or not 0 <= measurements['capture_age_s'] <= limits['max_image_age_s']
                 or displacement > limits['max_capture_displacement_m']
                 or measurements['capture_yaw_displacement_deg'] > limits['max_capture_yaw_displacement_deg'])
        return measurements, stale

    def commit_goal(self, request):
        with self.condition:
            done = self.last_goal_transaction
            if (done is not None and done.get('goal_token') == request.get('goal_token')
                    and 'committed_monotonic_s' in done):
                receipt = {key: value for key, value in done.items() if key != 'phase'}
                return {'committed': True, 'receipt': receipt, 'fault': self.fault,
                        'native_activation_pending': False, 'phase': done['phase'], 'idempotent': True}
            pending = self.pending_goal
            if (pending is None or request.get('goal_token') != pending['goal']['token']
                    or pending['epoch'] != self.control_epoch or self.stop_requested
                    or not self.control_active or self.fault is not None):
                return {'committed': False, 'reason': 'proposal_revoked_or_different_token'}
            if pending['phase'] != 'ready':
                return {'committed': False, 'reason': pending.get('reason', 'proposal_not_ready')}
            self._ready_for_control()
            committed = time.monotonic(); state = dict(self.state); goal = dict(pending['goal'])
            now = simulation_time_s(state)
            authorization = request.get('authorization'); measurements = {}
            if authorization is not None:
                measurements, stale = self._stale(authorization, state, committed)
                if stale:
                    self._cancel_pending_locked('stale_at_commit')
                    return {'committed': False, 'reason': 'stale_at_commit', **measurements}
            line = None
            if goal['kind'] == 'line':
                start = self._line_start_locked(goal, now, state)
                if 'reason' in start:
                    self._cancel_pending_locked(start['reason'])
                    return {'committed': False, 'reason': start['reason']}
                line = LineReference(now, start['position_m'], start['speed_m_s'], goal['position_m'],
                                     min(goal['speed_m_s'], self.tracker.max_speed_m_s),
                                     self.settings['line_acceleration_m_s2'], goal['token'])
                goal['line_reference'] = {
                    'profile': 'bounded_line_v1', 'start_m': line.start_m.tolist(),
                    'start_speed_m_s': start['speed_m_s'], 'extends_reference': start['extends_reference'],
                    'max_speed_m_s': line.profile.max_rate, 'max_acceleration_m_s2': line.profile.max_acceleration,
                    'duration_s': line.duration_s}
            # The heading continues from the reference in force, not from the lagging
            # measurement, so a following turn keeps its rate across the boundary.
            yaw, rate = self.yaw_reference.sample(now)
            acceleration = self.settings.get('yaw_reference_acceleration_rad_s2',
                                             self.tracker.max_yaw_acceleration_rad_s2)
            yaw_reference = BoundedYawReference(now, yaw, rate, goal['yaw_rad'], pending['yaw_limit_rad_s'],
                                                acceleration)
            yaw_reference.goal_token = goal['token']
            goal.update(accepted_monotonic_s=committed, yaw_reference={
                'profile': 'bounded_yaw_v1', 'initial_yaw_rad': yaw, 'initial_rate_rad_s': rate,
                'max_rate_rad_s': pending['yaw_limit_rad_s'], 'max_acceleration_rad_s2': acceleration,
                'initial_rate_exceeded': yaw_reference.initial_rate_exceeded,
                'duration_s': yaw_reference.duration_s})
            self.goal, self.trajectory, self.yaw_reference = goal, line, yaw_reference
            self.pending_goal = None; self.latest_control_candidate = None
            receipt = {'goal_id': goal['goal_id'], 'goal_token': goal['token'], 'control_epoch': self.control_epoch,
                       'committed_monotonic_s': committed, 'state_at_commit': state,
                       'authorization': authorization, **measurements}
            self.last_goal_transaction = {'phase': 'committed', **receipt}
            self._log('goals.jsonl', goal)
            self._log('goal_transactions.jsonl', self.last_goal_transaction)
            return {'committed': True, 'receipt': receipt, 'native_activation_pending': False}

    def _reference(self, state):
        with self.lock:
            reference, identity = self._hold_reference(state)   # Position hold, heading and the stop brake.
            if self.stop_requested:
                return reference, identity
            now = simulation_time_s(state)
            if identity['reference_kind'] == 'line':
                position, velocity, acceleration, _ = self.trajectory.sample(now)
                reference.update(position_m=position.tolist(), velocity_m_s=velocity.tolist())
                if self.tracker.acceleration_lead_s:
                    # The lead makes up for horizontal velocity lagging while the body tilts. Vertical
                    # velocity follows its command at once: led, a 3 m climb at 1 m/s braked early and
                    # came to rest 0.15 m short (qualification 2026-11-21). A climb or descent is not led.
                    reference['acceleration_m_s2'] = [float(acceleration[0]), float(acceleration[1]), 0.]
            if self.tracker.yaw_acceleration_lead_s:
                reference['yaw_acceleration_rad_s2'] = self.yaw_reference.acceleration(now)
            return reference, identity

    def _start(self, config):
        if config.get("vehicle_name","SimpleFlight") != "SimpleFlight": raise ValueError("Unexpected vehicle")
        startup_timeout=config.get("startup_timeout_s",30.)
        if not math.isfinite(float(startup_timeout)) or float(startup_timeout)<=0:
            raise ValueError("startup_timeout_s must be finite and positive")
        if "cruise_speed_m_s" not in config:
            raise ValueError("Bridge requires cruise_speed_m_s")
        _,max_speed=execution_speed_limits(config["cruise_speed_m_s"],
            config.get("max_speed_m_s",config["cruise_speed_m_s"]),self.SPEED_CEILING_M_S)
        self.origin=finite_vector(config["ground_origin_ned_m"])
        self.tracker=VelocityTracker(max_speed_m_s=max_speed,**{key:config[key] for key in (
            "position_gain_s","velocity_gain","yaw_gain_s","max_yaw_rate_rad_s",
            "max_acceleration_m_s2","max_yaw_acceleration_rad_s2",
            "acceleration_lead_s","yaw_acceleration_lead_s") if key in config})
        self.output=Path(config["run_dir"]).resolve(); self.output.mkdir(parents=True,exist_ok=False)
        self.config=dict(config); self.config.setdefault("airsim_host","127.0.0.1")
        self.config.setdefault("airsim_port",41451); self.config.setdefault("vehicle_name","SimpleFlight")
        self.config.setdefault("startup_timeout_s",30.)
        self.ownership=ControlOwnership(self.config["airsim_host"],self.config["airsim_port"],"SimpleFlight")
        self.mode="read_only"
        for name,target in self._workers():
            thread=threading.Thread(target=target,name="bridge-"+name,daemon=True)
            self.threads.append(thread); thread.start()
        deadline=time.monotonic()+float(self.config["startup_timeout_s"])
        with self.condition:
            while not self._sources_fresh() and self.fault is None and time.monotonic()<deadline:
                self.condition.wait(timeout=.05)
        self._log("configuration.jsonl",{"protocol":PROTOCOL,"config":self.config,"model_inputs_unchanged":True,
            "control_lease_s":COMMAND_LEASE_S,
            "control_rpc_duration_s":COMMAND_LEASE_S,"control_period_s":CONTROL_DT_S,
            "control_protocol":"serialized_velocity_updates_v1",
            "sdk_transport_timeout_s":SDK_TRANSPORT_TIMEOUT_S})
        if self.fault: raise RuntimeError(str(self.fault))
        if not self._sources_fresh():raise TimeoutError("Vehicle state did not become ready")
        return self.status()

    def _log(self, filename, value):
        if self.config is None: return
        line=json.dumps({"monotonic_s":time.monotonic(),**value},allow_nan=False)+"\n"
        with self.lock:
            with (self.output/filename).open("a") as stream: stream.write(line)

    def _set_fault(self, reason):
        with self.condition:
            if self.fault is None:
                self.fault={"reason":str(reason),"monotonic_s":time.monotonic(),"phase":self.mode}
            if self.mode!="fault":self.control_epoch+=1
            self.mode="fault"; self.control_active=False; self.control_pending=False
            self.latest_control_candidate=None
            self.condition.notify_all()
            self._cancel_pending_locked('execution_fault')
        self._log("events.jsonl",{"event":"fault","fault":self.fault})


    def _watchdog_loop(self):
        while not self.quit.wait(.02):
            with self.lock:
                now=time.monotonic();active=self.control_active;state=self.state;last=self.last_control
                pending=self.control_pending;began=self.control_pending_since
            if not active:continue
            if state is None or now-state['observed_monotonic_s']>COMMAND_LEASE_S:
                self._set_fault('Watchdog: no fresh physics state within command validity')
            elif pending and began is not None and now-began>COMMAND_LEASE_S:
                self._set_fault('Watchdog: velocity control did not start within1s')
            elif not pending and (last is None or now-last['issued_monotonic_s']>=COMMAND_LEASE_S):
                self._set_fault('Watchdog: velocity stream exhausted its1s validity')

    def _client(self):
        import airsim
        install_fast_rpc_codec()
        return airsim.MultirotorClient(ip=self.config["airsim_host"],port=self.config["airsim_port"],
            timeout_value=SDK_TRANSPORT_TIMEOUT_S)

    @staticmethod
    def _close_client(client):
        if client is None: return
        try: client.client.close()
        finally:
            loop=getattr(client.client,"_loop",None)
            if loop is not None:
                loop.dettach_periodic_callback(); loop._ioloop.close(all_fds=True)

    def _stamp(self, header, simulation_timestamp_ns):
        stamp=int(simulation_timestamp_ns)
        header.stamp.sec=stamp//10**9; header.stamp.nanosec=stamp%10**9; header.frame_id="world"


    def _state_control_loop(self):
        client=None; previous_ended=None; ticks=PhysicsTickCache();host_clock=HostObservationClock()
        baseline_collision=None; api_checked_at=0.; next_tick=time.monotonic();next_compute=None
        try:
            client=self._client()
            next_tick=time.monotonic()
            while not self.quit.is_set():
                began=time.monotonic(); wall_began=time.time_ns()
                host_clock.observe(began,wall_began)
                state=client.getMultirotorState(vehicle_name="SimpleFlight")
                state_ended=time.monotonic();state_wall_ended=time.time_ns()
                host_clock.observe(state_ended,state_wall_ended)
                pose=client.simGetVehiclePose(vehicle_name="SimpleFlight")
                ended=time.monotonic(); wall_ended=time.time_ns()
                host_clock.observe(ended,wall_ended)
                candidate=state_record(state,pose,self.origin,began,state_ended,(wall_began+state_wall_ended)//2)
                candidate["pose_checked_monotonic_s"]=ended
                record,fresh_tick=ticks.accept(candidate,ended)
                period=None if previous_ended is None else ended-previous_ended
                previous_ended=ended
                with self.condition:
                    if self.clock_offset_ns is None:
                        self.clock_offset_ns=record["host_wall_midpoint_ns"]-record["timestamp_ns"]
                        self._log("events.jsonl",{"event":"clock_mapping",
                            "method":"raw AirSim simulation timestamps; host offset is diagnostic only",
                            "initial_server_to_host_offset_ns":self.clock_offset_ns,
                            "server_clock_offset_is_diagnostic_only":True})
                    offset=record["host_wall_midpoint_ns"]-record["timestamp_ns"]
                    record.update(server_to_host_offset_ns=offset,
                        clock_offset_drift_s=(offset-self.clock_offset_ns)/1e9,
                        clock_source="raw_airsim_simulation_timestamp")
                    if fresh_tick:
                        self.state=record; self.condition.notify_all()
                    active=self.control_active
                self._log("states.jsonl",{**record,"poll_ended_monotonic_s":ended,
                    "fresh_physics_tick":fresh_tick,"sample_age_s":ended-record["observed_monotonic_s"],
                    "poll_timestamp_ns":candidate["timestamp_ns"],"period_s":period,
                    "period_jitter_s":None if period is None else period-STATE_DT_S})
                if active:
                    if ended-api_checked_at>.5:
                        if client.isApiControlEnabled(vehicle_name="SimpleFlight") is not True:
                            raise RuntimeError("Parent API ownership is not enabled")
                        collision=client.simGetCollisionInfo(vehicle_name="SimpleFlight")
                        if baseline_collision is None: baseline_collision=int(collision.time_stamp)
                        elif int(collision.time_stamp)>baseline_collision: raise RuntimeError("New collision during velocity control")
                        api_checked_at=ended
                    if record["landed_state"]!=1: raise RuntimeError("Control requires an airborne vehicle; bridge never takes off")
                    compute_now=time.monotonic()
                    if next_compute is None:next_compute=compute_now
                    if self.control_active and compute_now>=next_compute:
                        self._execute_tracking(client,record)
                        next_compute=next_periodic_deadline(next_compute,time.monotonic(),CONTROL_DT_S)
                else:
                    next_compute=None
                next_tick=next_periodic_deadline(next_tick,time.monotonic(),STATE_DT_S)
                self.quit.wait(max(0.,next_tick-time.monotonic()))
        except BaseException as exc:
            if not self.quit.is_set(): self._set_fault("State/control worker: "+repr(exc))
        finally:
            self._close_client(client)


    def _ready_for_control(self):
        if self.config is None or self.fault is not None:raise RuntimeError('Bridge not healthy/configured')
        if self.state is None or time.monotonic()-self.state['observed_monotonic_s']>STATE_FRESH_S:
            raise RuntimeError('Fresh physics state is required')
        if self.state['landed_state']!=1:raise RuntimeError('Parent must first take off')

    def start_tracking(self):
        with self.condition:
            self._ready_for_control()
            if self.control_active or self.stop_requested:raise RuntimeError('Another control epoch is active or already stopped')
            self.ownership.acquire();self.mode='tracking';self.control_pending=True
            self.control_epoch+=1;self.latest_control_candidate=None;self.control_pending_since=time.monotonic()
            self.goal={'goal_id':'initial_hold','kind':'hold','position_m':list(self.state['position_m']),
                'yaw_rad':self.state['yaw_rad'],'accepted_monotonic_s':time.monotonic(),'token':0}
            now=simulation_time_s(self.state)
            self.tracker.reset(self.state['velocity_m_s'],self.state['body_rates_flu_rad_s'][2],now)
            self.yaw_reference=BoundedYawReference(now,self.state['yaw_rad'],self.state['body_rates_flu_rad_s'][2],self.state['yaw_rad'],
                max_yaw_acceleration_rad_s2=self.tracker.max_yaw_acceleration_rad_s2)
            self.yaw_reference.goal_token=0;self.trajectory=None;self.control_active=True;self.stop_requested=False
            self._log('events.jsonl',{'event':'control_started','api_control_changed':False,'armed':False})
        return self.status()


    def _next_goal_token_locked(self):
        self.last_goal_token=max(time.time_ns(),self.last_goal_token+1)
        return self.last_goal_token


    def _native_transport_error_locked(self,operation,token,error):
        record={'operation':operation,'goal_token':token,'control_epoch':self.control_epoch,
            'error':repr(error),'monotonic_s':time.monotonic()}
        self.native_transport_errors.append(record)
        self._log('events.jsonl',{'event':'native_goal_transport_error',**record})
        return record

    def _cancel_pending_locked(self,reason):
        pending=self.pending_goal
        if pending is None:return None
        goal=pending['goal']
        self.last_goal_transaction={'phase':'cancelled','reason':reason,'goal':dict(goal),
            'control_epoch':pending['epoch'],'monotonic_s':time.monotonic()}
        self.pending_goal=None
        self._log('goal_transactions.jsonl',self.last_goal_transaction)
        return self.last_goal_transaction

    def cancel_goal(self,request):
        with self.condition:
            if self.pending_goal is None:return {'cancelled':False,'reason':'no_pending_goal'}
            if request.get('goal_token')!=self.pending_goal['goal']['token']:
                return {'cancelled':False,'reason':'different_pending_token'}
            result=self._cancel_pending_locked(request.get('reason','caller_cancelled'))
            return {'cancelled':True,'transaction':result,'fault':self.fault}


    def _hold_reference(self,state):
        now=simulation_time_s(state)
        with self.lock:
            goal=dict(self.goal);trajectory=self.trajectory;yaw_reference=self.yaw_reference
            identity={'control_epoch':self.control_epoch,'goal_id':goal['goal_id'],'goal_token':goal['token'],'reference_kind':goal['kind'],
                'trajectory_goal_token':None if trajectory is None else trajectory.goal_token,
                'trajectory_id':None if trajectory is None else trajectory.trajectory_id,
                'yaw_reference_goal_token':getattr(yaw_reference,'goal_token',None)}
            if self.stop_requested:
                # STOP requests zero motion, not a return to the point where
                # braking began. Retaining that old position/yaw as a hold
                # target reverses the vehicle after its normal braking drift.
                # Use the same tracker and slew limits with a measured-pose,
                # zero-velocity reference until physical stop is confirmed.
                p=np.asarray(state['position_m']);v=np.zeros(3)
                yaw=state['yaw_rad'];rate=0.
                identity['braking_reference']='zero_velocity_at_measured_pose'
            else:
                p=np.asarray(goal['position_m']);v=np.zeros(3)
                yaw,rate=yaw_reference.sample(now)
        reference={'position_m':p.tolist(),'velocity_m_s':v.tolist(),'yaw_rad':yaw,'yaw_rate_rad_s':rate}
        return reference,identity

    def _queue_control(self,command,evidence,state):
        velocity=finite_vector(command['velocity_enu_m_s']).tolist();rate=float(command['yaw_rate_enu_rad_s'])
        vx,vy,vz,yaw_rate=sdk_velocity_arguments(velocity,rate)
        computed=time.monotonic()
        with self.condition:
            if (self.fault is not None or not self.control_active or
                    evidence.get('control_epoch',self.control_epoch)!=self.control_epoch or
                    self.goal is not None and evidence.get('goal_token',self.goal['token'])!=self.goal['token']):
                self._log('events.jsonl',{'event':'revoked_compute_discarded',**evidence});return
            candidate={'velocity_enu_m_s':velocity,'yaw_rate_enu_rad_s':rate,'control_epoch':self.control_epoch,
                'evidence':{'source_compute_sequence':self.compute_sequence,'computed_monotonic_s':computed,
                    'source_state_observed_monotonic_s':state['observed_monotonic_s'],
                    'source_state_age_at_compute_s':computed-state['observed_monotonic_s'],
                    'velocity_enu_m_s':velocity,'yaw_rate_enu_rad_s':rate,
                    'sdk_velocity_ned_m_s':[vx,vy,vz],'sdk_yaw_rate_ned_deg_s':yaw_rate,**evidence}}
            previous=self.latest_control_candidate;self.latest_control_candidate=candidate;self.compute_sequence+=1
            self._log('compute.jsonl',candidate['evidence'])
            if previous is not None:self._log('events.jsonl',{'event':'candidate_overwritten',
                'source_compute_sequence':previous['evidence']['source_compute_sequence'],
                'successor_compute_sequence':candidate['evidence']['source_compute_sequence']})
            self.condition.notify_all()

    @staticmethod
    def _pump_rpc_loop(client,timeout_s=.005):
        # Legacy SDK futures require their owner's loop to receive completions.
        # This is a bounded event-loop slice, not a task-completion deadline.
        loop=client.client._loop
        timer=loop._ioloop.add_timeout(loop._ioloop.time()+timeout_s,loop.stop)
        try:loop.start()
        finally:loop._ioloop.remove_timeout(timer)


    def _control_publisher_loop(self):
        """One native task: cancel and drain it before sending the latest update."""
        client=None;next_publish=None
        try:
            client=self._client()
            if client.ping() is not True:raise RuntimeError('Velocity connection ping failed')
            with self.condition:
                self.publisher_ready=True;self.publisher_thread_id=threading.get_ident();self.condition.notify_all()
            while not self.quit.is_set():
                self._pump_rpc_loop(client)
                self._poll_control_tasks()
                with self.condition:
                    active=self.control_active and self.mode=='tracking' and self.fault is None
                    owns_control=self.ownership is not None and self.ownership.stream is not None
                    cancel=(not active and owns_control and (self.stop_requested or self.fault is not None)
                            and self.cancel_epoch!=self.control_epoch)
                    if cancel:
                        issued_epoch=self.control_epoch
                        self.cancel_epoch=issued_epoch;self.cancel_ack_received=False
                        for task in self.control_tasks.values():
                            if not task['completed']:task['stop_cancelled']=True
                        future=client.client.call_async('cancelLastTask','SimpleFlight')
                        self.cancel_future=future
                        cancellation={'control_epoch':issued_epoch,'completed':False,'error':None}
                        self.cancel_tasks[issued_epoch]=cancellation
                        def cancelled(done, issued_epoch=issued_epoch, cancellation=cancellation):
                            with self.condition:
                                cancellation.update(completed=True,
                                    error=None if done.error is None else str(done.error))
                                if issued_epoch==self.control_epoch and issued_epoch==self.cancel_epoch:
                                    self.cancel_ack_received=done.error is None
                                    if done.error is None:self.cancel_ack_epoch=issued_epoch
                                if done.error is not None:self._set_fault('Velocity cancellation: '+str(done.error))
                                self._log('control_rpcs.jsonl',{'event':'cancel_ack','control_epoch':issued_epoch,
                                    'error':None if done.error is None else str(done.error)})
                                self._refresh_publisher_inflight_locked()
                                self.condition.notify_all()
                        future.attach_callback(cancelled)
                    self._refresh_publisher_inflight_locked()
                    candidate=self.latest_control_candidate
                    if not active:next_publish=None
                    if not active or candidate is None:
                        self.condition.notify_all();continue
                    now=time.monotonic()
                    if next_publish is None:next_publish=now
                    if now<next_publish:continue
                    if candidate['control_epoch']!=self.control_epoch:
                        self.latest_control_candidate=None;continue
                    if self.goal is not None and candidate['evidence'].get('goal_token',self.goal['token'])!=self.goal['token']:
                        self.latest_control_candidate=None
                        self._log('events.jsonl',{'event':'superseded_goal_compute_discarded',
                            'source_compute_sequence':candidate['evidence']['source_compute_sequence']})
                        continue
                    if now-candidate['evidence']['source_state_observed_monotonic_s']>STATE_FRESH_S:
                        self.latest_control_candidate=None
                        self._log('events.jsonl',{'event':'stale_compute_discarded','source_compute_sequence':candidate['evidence']['source_compute_sequence']})
                        continue
                    # A cancel ACK only proves the flag was set. The old
                    # SingleTaskCall must also have returned and released its
                    # server mutex before a new native task can be submitted.
                    if self.pending_update_cancel_id is not None:continue
                    unfinished=[task for task in self.control_tasks.values() if not task['completed']]
                    if len(unfinished)>1:raise RuntimeError('More than one native velocity task is active')
                    if unfinished:
                        self._begin_update_cancel(client,unfinished[0])
                        continue
                    self.latest_control_candidate=None
                    self._send_control(client,candidate)
                    next_publish=next_periodic_deadline(next_publish,time.monotonic(),CONTROL_DT_S)
                    self.control_pending=False;self.condition.notify_all()
        except BaseException as exc:
            if not self.quit.is_set():self._set_fault('Velocity publisher: '+repr(exc))
        finally:
            if client is not None:
                # Never close a live transport before recording its outstanding tasks.
                deadline=time.monotonic()+5.
                try:
                    for task in self.control_tasks.values():
                        if not task['completed']:task['stop_cancelled']=True
                    if any(not t['completed'] for t in self.control_tasks.values()):client.cancelLastTask(vehicle_name='SimpleFlight')
                    while (any(not t['completed'] for t in self.control_tasks.values())
                           or any(not t['completed'] for t in self.update_cancellations.values())
                           or any(not t['completed'] for t in self.cancel_tasks.values())) and time.monotonic()<deadline:
                        self._pump_rpc_loop(client)
                except BaseException as exc:self._log('events.jsonl',{'event':'publisher_drain_error','error':repr(exc)})
                self._close_client(client)
            with self.condition:
                self.publisher_ready=False
                self._refresh_publisher_inflight_locked()
                self.condition.notify_all()

    def _begin_update_cancel(self,client,task):
        """Initiate one ordered handoff; callbacks may arrive in either order."""
        if self.pending_update_cancel_id is not None or task['completed']:
            raise RuntimeError('Velocity update cancellation is already active or task completed')
        identity=f'update_{self.update_cancel_sequence}'
        self.update_cancel_sequence+=1
        cancellation={'cancel_id':identity,'sequence':task['sequence'],
            'control_epoch':task['control_epoch'],'issued_monotonic_s':time.monotonic(),
            'completed':False,'error':None,'result':None}
        task['update_cancel_id']=identity
        self.update_cancellations[identity]=cancellation
        self.pending_update_cancel_id=identity
        self._log('control_rpcs.jsonl',{'event':'update_cancel_sent',**cancellation})
        future=client.client.call_async('cancelLastTask','SimpleFlight')
        def cancelled(done):
            with self.condition:
                cancellation.update(completed=True,completed_monotonic_s=time.monotonic(),
                    error=None if done.error is None else str(done.error),result=done.result)
                self._log('control_rpcs.jsonl',{'event':'update_cancel_ack',**cancellation})
                if done.error is not None:self._set_fault('Velocity update cancellation: '+str(done.error))
                self._refresh_publisher_inflight_locked()
                self.condition.notify_all()
        future.attach_callback(cancelled)

    def _retire_update_cancel_locked(self):
        identity=self.pending_update_cancel_id
        if identity is None:return
        cancellation=self.update_cancellations[identity]
        task=self.control_tasks[cancellation['sequence']]
        if not cancellation['completed'] or not task['completed']:return
        if cancellation['error'] is None and task.get('disposition')!='error':
            self.previous_update_handoff={
                'previous_update_cancel_id':identity,'previous_control_sequence':task['sequence'],
                'previous_control_completed_monotonic_s':task['completed_monotonic_s'],
                'update_cancel_issued_monotonic_s':cancellation['issued_monotonic_s']}
        self.pending_update_cancel_id=None
        completed=[key for key,row in self.update_cancellations.items() if row['completed']]
        for key in completed[:-8]:self.update_cancellations.pop(key)

    def _send_control(self,client,candidate):
        import airsim
        if (any(not task['completed'] for task in self.control_tasks.values())
                or self.pending_update_cancel_id is not None
                or any(not row['completed'] for row in self.update_cancellations.values())):
            raise RuntimeError('Previous native velocity task/cancellation has not fully completed')
        if (not self.control_active or self.fault is not None
                or candidate['control_epoch']!=self.control_epoch):
            raise RuntimeError('Velocity update was revoked before native task submission')
        evidence=candidate['evidence'];velocity=candidate['velocity_enu_m_s'];rate=candidate['yaw_rate_enu_rad_s']
        vx,vy,vz,yaw_rate=sdk_velocity_arguments(velocity,rate)
        issued=time.monotonic();sequence=self.sequence
        future=client.moveByVelocityAsync(vx,vy,vz,COMMAND_LEASE_S,
            drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom,yaw_mode=airsim.YawMode(True,yaw_rate),vehicle_name='SimpleFlight')
        task={'sequence':sequence,'issued_monotonic_s':issued,'duration_s':COMMAND_LEASE_S,
            'control_epoch':candidate['control_epoch'],
            'completed':False,'return_value':None,'error':None,'stop_cancelled':False,
            'update_cancel_id':None}
        self.control_tasks[sequence]=task
        def complete(done):
            with self.condition:
                value=done.result;error=None if done.error is None else str(done.error)
                disposition=('completed' if error is None and value is True else
                    'cancelled_for_update' if error is None and value is False and task['update_cancel_id'] is not None else
                    'cancelled_for_stop' if error is None and value is False and task['stop_cancelled'] else 'error')
                task.update(completed=True,completed_monotonic_s=time.monotonic(),return_value=value,error=error,disposition=disposition)
                self._log('control_rpcs.jsonl',{'event':'completion',**task})
                # Completed receipts live in JSONL; only a small diagnostic tail stays in memory.
                completed=[key for key,row in self.control_tasks.items() if row['completed']]
                for key in completed[:-8]:self.control_tasks.pop(key)
                if disposition=='error':self._set_fault('Velocity task failed: '+str(error or value))
                self._refresh_publisher_inflight_locked()
                self.condition.notify_all()
        future.attach_callback(complete)
        previous=self.last_control
        previous_task=None if previous is None else self.control_tasks[previous['sequence']]
        handoff=self.previous_update_handoff or {
            'previous_update_cancel_id':None,
            'previous_control_sequence':None if previous is None else previous['sequence'],
            'previous_control_completed_monotonic_s':None if previous_task is None else previous_task['completed_monotonic_s']}
        self.previous_update_handoff=None
        record={'sequence':sequence,'issued_monotonic_s':issued,'duration_s':COMMAND_LEASE_S,
            'native_control_protocol':'serialized_velocity_updates_v1',**handoff,
            'previous_control_completion_to_send_gap_s':None if handoff['previous_control_completed_monotonic_s'] is None
                else issued-handoff['previous_control_completed_monotonic_s'],
            'update_cancel_to_send_gap_s':None if 'update_cancel_issued_monotonic_s' not in handoff
                else issued-handoff['update_cancel_issued_monotonic_s'],
            'control_epoch':candidate['control_epoch'],'publisher_thread_id':threading.get_ident(),
            'period_s':None if previous is None else issued-previous['issued_monotonic_s'],
            'period_jitter_s':None if previous is None else issued-previous['issued_monotonic_s']-CONTROL_DT_S,
            **evidence,'source_state_age_at_issue_s':issued-evidence['source_state_observed_monotonic_s'],
            'sdk_velocity_ned_m_s':[vx,vy,vz],'sdk_yaw_rate_ned_deg_s':yaw_rate}
        self.sequence+=1;self.last_control=record;self.publisher_inflight=True
        self._log('controls.jsonl',record)
        return future

    def _poll_control_tasks(self):
        with self.condition:
            now=time.monotonic()
            if any(not task['completed'] and now-task['issued_monotonic_s']>SDK_TRANSPORT_TIMEOUT_S+1.
                   for task in self.control_tasks.values()):
                self._set_fault('Velocity task completion exceeded bounded transport timeout')
            if any(not row['completed'] and now-row['issued_monotonic_s']>SDK_TRANSPORT_TIMEOUT_S
                   for row in self.update_cancellations.values()):
                self._set_fault('Velocity update cancellation exceeded bounded transport timeout')

    def _execute_tracking(self,client,state):
        with self.lock:
            if not self.control_active or self.fault is not None:return
        if time.monotonic()-state['observed_monotonic_s']>STATE_FRESH_S:return
        self._ready_for_control()
        reference,identity=self._reference(state)
        command=self.tracker.compute(state['position_m'],state['yaw_rad'],reference['position_m'],reference['velocity_m_s'],
            reference['yaw_rad'],reference['yaw_rate_rad_s'],simulation_time_s(state),
            measured_velocity=state.get('velocity_m_s'),acceleration_ref=reference.get('acceleration_m_s2'),
            yaw_acceleration_ref=reference.get('yaw_acceleration_rad_s2',0.))
        self._queue_control(command,{'mode':self.mode,**identity,'state_timestamp_ns':state['timestamp_ns'],
            'reference0':reference,'tracker':command['evidence']},state)
        with self.condition:
            if self.stop_requested and self.control_active:
                stable=np.linalg.norm(state['velocity_m_s'])<.04 and np.linalg.norm(state['body_rates_flu_rad_s'])<math.radians(.2)
                self.stop_stable_ticks=self.stop_stable_ticks+1 if stable else 0
                if self.stop_stable_ticks>=5:
                    self.control_active=False;self.control_pending=False;self.latest_control_candidate=None
                    self.mode='stopped';self.condition.notify_all()


    def stop(self,timeout_s=5.):
        timeout_s=float(timeout_s)
        if not math.isfinite(timeout_s) or timeout_s<=0:raise ValueError('Stop timeout must be finite and positive')
        with self.condition:
            owns=self.ownership is not None and self.ownership.stream is not None
            if not owns and self._publisher_quiescent_locked():
                result=self.status();result['physical_stop_confirmed']=(self.stop_physical_confirmed or
                    self.mode=='stopped' and self.stop_stable_ticks>=5)
                return result
            # One STOP owns one generation, anchor and deadline. Concurrent or
            # repeated cleanup joins that transaction instead of cancelling again.
            if not self.stop_requested:
                self.stop_native_error_start=len(self.native_transport_errors)
                self.stop_requested=True;self.stop_deadline_monotonic_s=time.monotonic()+min(5.,timeout_s)
                if self.fault is None:self.control_epoch+=1
                self.latest_control_candidate=None
                if self.control_active:
                    self.stop_stable_ticks=0
                    self.goal={'goal_id':'controlled_stop','kind':'hold','position_m':list(self.state['position_m']),
                        'yaw_rad':self.state['yaw_rad'],'accepted_monotonic_s':time.monotonic(),'token':0}
                    self.trajectory=None
                    self.yaw_reference=None
                self._cancel_pending_locked('stop_requested')
                if self.control_active:
                    self._log('events.jsonl',{'event':'stop_braking_started',
                        'control_epoch':self.control_epoch,'trigger_pose':dict(self.goal),
                        'velocity_m_s':list(self.state['velocity_m_s']),
                        'reference':'zero_velocity_at_measured_pose'})
            errors_before=(len(self.native_transport_errors) if self.stop_native_error_start is None
                           else self.stop_native_error_start)
            deadline=self.stop_deadline_monotonic_s
            if deadline is None:
                # Revocation may have been initiated by a fault before STOP.
                deadline=time.monotonic()+min(5.,timeout_s);self.stop_deadline_monotonic_s=deadline
            if self.control_active:
                while self.control_active and self.fault is None and time.monotonic()<deadline-1.:
                    self.condition.wait(timeout=.02)
                if self.control_active:self._set_fault('Unified velocity stop did not settle within its deadline')
            physical_stop_confirmed=self.mode=='stopped' and self.stop_stable_ticks>=5
            self.stop_physical_confirmed=self.stop_physical_confirmed or physical_stop_confirmed
            new_errors=self.native_transport_errors[errors_before:]
            if new_errors:
                self._set_fault('Native stop notification failed; local braking/cleanup retained')
                recorded=self.fault.setdefault('native_transport_errors',[])
                recorded.extend(error for error in new_errors if error not in recorded)
            self.stop_requested=True;self.control_active=False;self.control_pending=False;self.latest_control_candidate=None
            self.condition.notify_all()
            self._wait_publisher_quiescence(max(0.,deadline-time.monotonic()))
            # Keep confirmation, ownership release and the returned snapshot
            # atomic with respect to publisher callbacks and fault revocation.
            if self.ownership:self.ownership.release()
            result=self.status();result['physical_stop_confirmed']=self.stop_physical_confirmed
            self._log('events.jsonl',{'event':'publisher_quiesced','control_epoch':self.control_epoch,
                'physical_stop_confirmed':result['physical_stop_confirmed'],
                'control_lease_expired':result['control_lease_expired'],'fault_retained':self.fault is not None})
            return result

    def _cancellation_confirmed_locked(self):
        owns=self.ownership is not None and self.ownership.stream is not None
        required=owns and not self.control_active and (self.stop_requested or self.fault is not None)
        return not required or (self.cancel_epoch==self.control_epoch
            and self.cancel_ack_epoch==self.control_epoch and self.cancel_ack_received)

    def _refresh_publisher_inflight_locked(self):
        self._retire_update_cancel_locked()
        self.publisher_inflight=(any(not row['completed'] for row in self.control_tasks.values())
            or any(not row['completed'] for row in self.cancel_tasks.values())
            or any(not row['completed'] for row in self.update_cancellations.values())
            or not self._cancellation_confirmed_locked())

    def _publisher_quiescent_locked(self):
        self._refresh_publisher_inflight_locked()
        return (not self.control_active and not self.control_pending
            and self.latest_control_candidate is None and not self.publisher_inflight)


    def _wait_publisher_quiescence(self,timeout_s=5.):
        deadline=time.monotonic()+timeout_s
        with self.condition:
            while not self._publisher_quiescent_locked():
                remaining=deadline-time.monotonic()
                if remaining<=0:raise TimeoutError('Velocity publisher cancellation/drain did not complete within5s')
                self.condition.wait(timeout=min(.02,remaining))

    def status(self):
        with self.lock:
            now=time.monotonic(); state=dict(self.state) if self.state else None
            goal=dict(self.goal) if self.goal else None
            error=None; progress=None
            if state and goal:
                yaw_token=getattr(self.yaw_reference,"goal_token",None)
                yaw_end=None if self.yaw_reference is None else self.yaw_reference.start_s+self.yaw_reference.duration_s
                error={"position_m":float(np.linalg.norm(np.asarray(state["position_m"])-goal["position_m"])),
                    "yaw_rad":abs(wrap_radians(state["yaw_rad"]-goal["yaw_rad"]))}
                progress={"elapsed_s":now-goal["accepted_monotonic_s"],"trajectory_id":goal.get("trajectory_id"),
                    "trajectory_goal_token":None if self.trajectory is None else self.trajectory.goal_token,
                    "trajectory_remaining_sim_s":None if self.trajectory is None else
                        max(0.,self.trajectory.start_s+self.trajectory.duration_s-simulation_time_s(state)),
                    "replan_forward_dt_s":goal.get('reference_binding',{}).get('replan_forward_dt_s'),
                    "yaw_reference_goal_token":yaw_token,"yaw_reference_end_s":yaw_end,
                    "yaw_reference_complete":bool(goal["kind"]=="yaw" and type(yaw_token) is int
                        and yaw_token==goal["token"] and simulation_time_s(state)>=yaw_end),
                    "trajectory_age_s":None if self.trajectory is None else simulation_time_s(state)-self.trajectory.start_s}
            return {"protocol":PROTOCOL,"mode":self.mode,"control_active":self.control_active,
                "control_pending":self.control_pending,"state":state,
                "control_publisher_quiesced":self._publisher_quiescent_locked(),
                "state_age_s":None if state is None else now-state["observed_monotonic_s"],
                "goal":goal,"error":error,"progress":progress,"fault":self.fault,
                "pending_goal":None if self.pending_goal is None else {
                    key:value for key,value in self.pending_goal.items() if key!='trajectory'},
                "last_goal_transaction":self.last_goal_transaction,
                "native_transport_errors":list(self.native_transport_errors),
                "state_phase":self.mode,"remaining":error,
                "last_control":self.last_control,
                "control_protocol":"serialized_velocity_updates_v1",
                "control_publisher":{"ready":self.publisher_ready,"thread_id":self.publisher_thread_id,
                    "control_epoch":self.control_epoch,"pending_task_count":sum(not t["completed"] for t in self.control_tasks.values()),
                    "cancel_issued_epoch":self.cancel_epoch,"cancel_ack_epoch":self.cancel_ack_epoch,
                    "inflight":self.publisher_inflight,"candidate_capacity":1,
                    "pending_update_cancel_id":self.pending_update_cancel_id,
                    "pending_update_cancel_count":sum(not row['completed'] for row in self.update_cancellations.values()),
                    "latest_compute_sequence":None if self.latest_control_candidate is None else
                        self.latest_control_candidate["evidence"]["source_compute_sequence"]},
                "control_lease_expired":all(t["completed"] for t in self.control_tasks.values()),
                "ownership_held":self.ownership is not None and self.ownership.stream is not None}

    def shutdown(self):
        if self.control_active:
            try:self.stop()
            except Exception as exc:self._log('events.jsonl',{'event':'shutdown_stop_error','error':repr(exc)})
        with self.condition:
            self.control_active=False;self.control_pending=False;self.latest_control_candidate=None
            self.condition.notify_all()
        try:self._wait_publisher_quiescence()
        except TimeoutError as exc:self._log('events.jsonl',{'event':'shutdown_unconfirmed_control','error':str(exc)})
        self.quit.set()
        with self.condition:self.condition.notify_all()
        for thread in self.threads:thread.join(timeout=4.)
        alive=[t.name for t in self.threads if t.is_alive()]
        if self.ownership:self.ownership.release()
        self.mode='shutdown'
        result={'passed':not alive,'worker_threads_alive':alive,'api_control_changed':False,'armed':False,'landed':False,
            'control_messages':self.sequence,'last_state':self.state,'last_fault':self.fault,'owned_bridge_pid':os.getpid(),
            'control_rpcs_confirmed':(all(t['completed'] for t in self.control_tasks.values())
                and all(t['completed'] for t in self.update_cancellations.values())
                and all(t['completed'] for t in self.cancel_tasks.values()))}
        result['passed']=bool(result['passed'] and result['control_rpcs_confirmed'])
        self._log('shutdown.jsonl',result);return result


def serve(stream_in=sys.stdin,stream_out=sys.stdout,bridge=None):
    bridge=bridge or Bridge(); stopped=False
    try:
        for line in stream_in:
            if not line.strip(): continue
            request={}
            try:
                request=json.loads(line)
                if not isinstance(request,dict): raise ValueError("Expected JSON object")
                op=request.get("op")
                if op=="configure": result=bridge.configure(request.get("config",{k:v for k,v in request.items() if k not in ("op","id")}))
                elif op=="status": result=bridge.status()
                elif op=="start_tracking": result=bridge.start_tracking()
                elif op=="goal": result=bridge.set_goal(request)
                elif op=="commit_goal": result=bridge.commit_goal(request)
                elif op=="cancel_goal": result=bridge.cancel_goal(request)
                elif op=="stop": result=bridge.stop(request.get("timeout_s",5.))
                elif op=="shutdown": result=bridge.shutdown(); stopped=True
                else: raise ValueError("Unknown bridge operation")
                response={"ok":True,"op":op,"id":request.get("id"),"result":result}
            except BaseException as exc:
                response={"ok":False,"op":request.get("op"),"id":request.get("id"),"error":f"{type(exc).__name__}: {exc}"}
            stream_out.write(json.dumps(response,allow_nan=False)+"\n"); stream_out.flush()
            if stopped: break
    finally:
        if not stopped: bridge.shutdown()


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.split('\n\n')[0]).parse_args(argv)
    serve(bridge=Bridge())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

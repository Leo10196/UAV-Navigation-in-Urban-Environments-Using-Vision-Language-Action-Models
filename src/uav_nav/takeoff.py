"""Take-off, the climb to the task height, and the hover that ends a flight. No pose or physics overrides.

The climb flies velocity commands only, above the measured landed body origin.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import time

import numpy as np

from .camera import _vector, capture_moving_frame, validated_camera_extrinsics
from .sim import append_json, dump_json


BODY_CONTACT_RADIUS_M = .65


class LongActionClient:
    """Own a separately pumped RPC client for bounded takeoff/landing commands.

    AirSim's async futures need their client's Tornado loop to run. Each request
    therefore creates, uses and closes its transport in one worker thread;
    short telemetry and cancellation requests remain on the caller's client.
    """
    def __init__(self, telemetry_client, airsim):
        address = telemetry_client.client.address
        self.host, self.port = address.host, address.port
        if not isinstance(self.host, str) or not isinstance(self.port, int):
            raise ValueError('Long-action client requires the telemetry RPC endpoint')
        self.airsim = airsim
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='flight-long-rpc')

    def _submit(self, method, kwargs):
        server_timeout = float(kwargs['timeout_sec'])
        if not math.isfinite(server_timeout) or not 0 < server_timeout <= 215:
            raise ValueError('Long action must have a bounded server timeout <=215s')
        rpc_timeout = server_timeout+10.

        def complete():
            command_client = self.airsim.MultirotorClient(
                ip=self.host, port=self.port, timeout_value=rpc_timeout)
            try:
                return getattr(command_client, method)(**kwargs).get()
            finally:
                command_client.client.close()

        pending = self.executor.submit(complete)
        deadline = time.monotonic()+rpc_timeout+5.

        class Result:
            def get(self):
                return pending.result(timeout=max(.01, deadline-time.monotonic()))

        return Result()

    def takeoffAsync(self, **kwargs):
        return self._submit('takeoffAsync', kwargs)

    def landAsync(self, **kwargs):
        return self._submit('landAsync', kwargs)

    def close(self):
        # The owned RPC worker has a finite transport deadline for every request.
        self.executor.shutdown(wait=True)


def moving_capture_connection(endpoint):
    """Explicit frozen local endpoint, never a shared client's private address."""
    if (not isinstance(endpoint,dict) or set(endpoint)!={'host','port','timeout_s'}
            or endpoint['host']!='127.0.0.1' or type(endpoint['port']) is not int
            or not 1<=endpoint['port']<=65535 or type(endpoint['timeout_s']) not in (int,float)
            or endpoint['timeout_s']!=2.):
        raise ValueError('Handoff moving capture requires a bounded explicit local endpoint')
    return {'ip':endpoint['host'],'port':endpoint['port'],'timeout_value':2.}


def capture_handoff_frame(airsim,folder,sampling,endpoint,*,camera_extrinsics=None):
    """Create/use/close this read-only image client in its calling worker thread."""
    verified_extrinsics=validated_camera_extrinsics({'camera_extrinsics':camera_extrinsics})
    client=airsim.MultirotorClient(**moving_capture_connection(endpoint))
    try:
        return capture_moving_frame(client,airsim,folder,sampling,camera_extrinsics=verified_extrinsics)
    finally:
        try:client.client.close()
        finally:
            loop=getattr(client.client,'_loop',None)
            if loop is not None:
                loop.dettach_periodic_callback()
                loop._ioloop.close(all_fds=True)


def check_envelope(position, velocity, origin, collision, baseline_timestamp, phase, *, horizontal_limit=1.5, speed_limit=3., upward_limit=4.):
    delta = position - origin
    if not np.isfinite(np.r_[delta, velocity]).all():
        raise ValueError('Nonfinite telemetry')
    if np.linalg.norm(delta[:2]) > horizontal_limit or not -upward_limit <= delta[2] <= 0.3:
        raise RuntimeError(f'Flight exceeded {horizontal_limit}m horizontal / {upward_limit}m upward envelope')
    if np.linalg.norm(velocity) > speed_limit:
        raise RuntimeError(f'Flight exceeded {speed_limit}m/s speed limit')
    if phase != 'landing' and -delta[2] > .3 and collision.has_collided and collision.time_stamp > baseline_timestamp:
        raise RuntimeError('New airborne collision')


def check_position_agreement(estimated_position, actual_position):
    """Required during recovery too: simulator ground clamping can split these."""
    estimated = np.asarray(estimated_position, dtype=float)
    actual = np.asarray(actual_position, dtype=float)
    if estimated.shape != (3,) or actual.shape != (3,) or not np.isfinite(np.r_[estimated,actual]).all():
        raise ValueError('Nonfinite or invalid actual/estimated position')
    if np.linalg.norm(estimated-actual) > .15:
        raise RuntimeError('Estimated position and actual pose disagree')


class _VelocityLeases:
    """Observe RPC completion without blocking the streaming control loop.

    Telemetry RPCs pump the same client's event loop. The msgpack callback runs
    before Future marks itself ready, so it must never call get()/join().
    """
    confirmation_timeout_s = 2.

    def __init__(self, call, monitor, path, decision_index):
        self.call, self.monitor, self.path = call, monitor, path
        self.decision_index = decision_index
        self.active, self.pending = None, []
        self.next_id = 0

    def replace(self, future):
        now = time.monotonic()
        if self.active is not None:
            self.active.update(event='lease_replaced', replaced_monotonic_s=now)
            self.pending.append(self.active)
        lease = {'lease_index':self.next_id, 'issued_monotonic_s':now, 'done':False,
                 'decision_index':self.decision_index}
        self.next_id += 1
        self.active = lease
        def completed(value):
            lease.update(done=True, return_value=value.result, error=value.error,
                         completed_monotonic_s=time.monotonic())
        future.attach_callback(completed)
        # attach_callback does not replay a result which arrived before attachment.
        if future.result is not None or future.error is not None:
            completed(future)

    def poll(self):
        if self.active is not None and self.active['done']:
            lease = self.active
            if lease['error'] is not None or type(lease['return_value']) is not bool:
                append_json(self.path, {'event':'active_lease_error', 'decision_index':self.decision_index,
                    'lease_index':lease['lease_index'], 'issued_monotonic_s':lease['issued_monotonic_s'],
                    'completed_monotonic_s':lease['completed_monotonic_s'],
                    'return_value':lease['return_value'], 'error':repr(lease['error']), 'confirmed':False})
                if isinstance(lease['error'],BaseException):raise lease['error']
                raise RuntimeError('Active velocity lease RPC failed or returned a non-boolean acknowledgment')
        for lease in list(self.pending):
            row = {key:value for key,value in lease.items() if key not in ('done','error')}
            row.setdefault('decision_index',self.decision_index)
            if lease['done']:
                self.pending.remove(lease)
                if lease['completed_monotonic_s']-lease['replaced_monotonic_s'] > self.confirmation_timeout_s:
                    row.update(event='lease_confirmation_timeout', confirmed=False,
                               timeout_s=self.confirmation_timeout_s, monotonic_s=time.monotonic())
                    append_json(self.path,row)
                    raise TimeoutError('Velocity lease acknowledgment arrived after the 2s confirmation deadline')
                error = lease['error']
                if error is not None:
                    row.update(error=repr(error), confirmed=False)
                else:
                    row['confirmed'] = type(lease['return_value']) is bool
                append_json(self.path, row)
                if error is not None:
                    if isinstance(error, BaseException):raise error
                    raise RuntimeError('Velocity lease RPC error: '+str(error))
                if not row['confirmed']:
                    raise RuntimeError('Velocity lease returned a non-boolean acknowledgment')
            elif time.monotonic()-lease['replaced_monotonic_s'] > self.confirmation_timeout_s:
                row.update(event='lease_confirmation_timeout', confirmed=False,
                           timeout_s=self.confirmation_timeout_s, monotonic_s=time.monotonic())
                append_json(self.path, row)
                raise TimeoutError('Velocity lease acknowledgment exceeded 2s after replacement/cancellation')

    def cancel_and_drain(self, original_error):
        if self.active is None:
            return
        try:
            self.call('cancelLastTask')
            self.active.update(event='lease_cancelled', replaced_monotonic_s=time.monotonic())
            self.pending.append(self.active); self.active = None
            while self.pending:
                self.poll()
                if self.pending:
                    self.monitor()  # Keep telemetry/failure checks and pump RPC completions.
                    time.sleep(.05)
        except BaseException as exc:
            append_json(self.path, {'event':'lease_cleanup_error', 'decision_index':self.decision_index,
                'error':repr(exc), 'original_error':repr(original_error) if original_error else None,
                'pending_lease_indices':[lease['lease_index'] for lease in self.pending],
                'active_lease_index':self.active['lease_index'] if self.active is not None else None,
                'monotonic_s':time.monotonic()})
            if original_error is None:
                raise


def fresh_observation(read_checked, previous_timestamp, *, timeout_s=1.0):
    """Wait for a new simulator tick; never treat a duplicate as a fresh state."""
    deadline = time.monotonic() + timeout_s
    while True:
        observation = read_checked()
        stamp = observation[0].timestamp
        if type(stamp) is not int or stamp <= 0:
            raise RuntimeError('Invalid physical navigation timestamp')
        if previous_timestamp is not None and stamp < previous_timestamp:
            raise RuntimeError('Physical navigation timestamp regressed')
        if time.monotonic() > deadline:
            raise TimeoutError('Stale physical navigation telemetry: no fresh state within 1s')
        if previous_timestamp is None or stamp > previous_timestamp:
            return observation
        time.sleep(.01)


def terminal_hover(*, call, observe, airsim, out):
    """Brake, display the terminal view for 3 stationary seconds, then exit in air.

    No path, destination, descent or airborne disarm. The owning runner must
    terminate its simulator; the API remains controlled until that shutdown.
    """
    started = time.monotonic()
    record = {'protocol':'hover_then_exit_v1', 'passed':False, 'errors':[],
              'started_monotonic_s':started, 'stable_duration_s':3.,
              'model_used':False, 'landing_performed':False, 'return_performed':False}
    previous = None
    def monitor():
        nonlocal previous
        if previous is not None:
            # Lease cancellation may pump telemetry again within the same
            # physics tick. Wait boundedly for a new tick before observe()
            # records the next stable sample; duplicate RPC replies are not
            # accepted as fresh telemetry or counted toward the three seconds.
            fresh_observation(lambda: (call('getMultirotorState'), None, None), previous)
        state, position, velocity = observe(enforce=False)
        if previous is not None and state.timestamp <= previous:
            raise RuntimeError('Stale telemetry during terminal hover')
        previous = state.timestamp
        return state, position, velocity
    leases = _VelocityLeases(call, monitor, out/'terminal_hold_rpc.jsonl', None)
    failure = None
    try:
        call('cancelLastTask')
        # Establish an owned brake before the first observation can fail.
        leases.replace(call('moveByVelocityAsync', vx=0., vy=0., vz=0., duration=1.,
                            yaw_mode=airsim.YawMode(True, 0)))
        stable_since = None
        anchor = None
        while time.monotonic()-started < 10.:
            state, position, velocity = monitor()
            leases.poll()
            angular = _vector(state.kinematics_estimated.angular_velocity)
            now = time.monotonic()
            if anchor is None:
                anchor = position.copy()
                record['initial_position_ned_m'] = position.tolist()
            if (np.linalg.norm(velocity) <= .1 and np.linalg.norm(angular) <= .08
                    and np.linalg.norm(position-anchor) <= .15):
                if stable_since is None:
                    stable_since = now
                if now-stable_since >= 3.:
                    record.update(passed=True, stable_since_monotonic_s=stable_since,
                                  final_position_ned_m=position.tolist())
                    break
            else:
                stable_since = None
                anchor = position.copy()
            leases.replace(call('moveByVelocityAsync', vx=0., vy=0., vz=0., duration=1.,
                                yaw_mode=airsim.YawMode(True, 0)))
            time.sleep(.2)
        else:
            raise TimeoutError('Terminal hover did not settle within 10s')
    except BaseException as exc:
        failure = exc
        record['passed'] = False
        record['errors'].append(repr(exc))
    finally:
        try:
            leases.cancel_and_drain(failure)
        except BaseException as exc:
            record['passed'] = False
            record['errors'].append(repr(exc))
        record['ended_monotonic_s'] = time.monotonic()
        dump_json(out/'terminal_hold.json', record)
    return record


def nearby_surface_contact_result(position, velocity, angular_velocity, origin, collision,
                                  landing_contact_timestamp, *, horizontal_limit):
    """Explain fresh upward-facing contact on a nearby surface, in NED metres.

    Limited to 30 cm elevation change; does not support rooftops or slopes.
    The caller additionally requires ten consecutive fresh stationary samples.
    """
    try:
        normal = _vector(collision.normal)
        impact = _vector(collision.impact_point)
        contact = _vector(collision.position)
        values = np.r_[position, velocity, angular_velocity, origin, normal, impact, contact]
        checks={'finite_geometry':bool(np.isfinite(values).all())}
        if checks['finite_geometry']:
            checks.update({key:bool(value) for key,value in {
                'valid_horizontal_limit':math.isfinite(horizontal_limit) and horizontal_limit > 0,
                'within_horizontal_limit':np.linalg.norm(position[:2]-origin[:2]) <= horizontal_limit,
                'within_origin_height_limit':abs(position[2]-origin[2]) <= .30,
                'linear_speed_low':np.linalg.norm(velocity) < .05,
                'angular_speed_low':np.linalg.norm(angular_velocity) < .08,
                'new_contact':collision.time_stamp > landing_contact_timestamp,
                'named_contact':bool(collision.object_name),
                'unit_normal':.95 <= np.linalg.norm(normal) <= 1.05,
                'upward_normal':normal[2] <= -.95,
                'contact_tracks_body':np.linalg.norm(contact-position) < .05,
                'impact_height':.10 <= impact[2]-position[2] <= .35,
                'impact_within_body_radius':np.linalg.norm(impact[:2]-position[:2]) <= BODY_CONTACT_RADIUS_M,
            }.items()})
        return {'passed':all(checks.values()),'checks':checks,
                'failed_checks':[key for key,value in checks.items() if not value]}
    except (AttributeError, TypeError, ValueError) as exc:
        return {'passed':False,'checks':{'valid_contact_data':False},
                'failed_checks':['valid_contact_data'],'error':type(exc).__name__+': '+str(exc)}


def climb_to_height(call, observe, airsim, out, origin, height_m, *, tolerance_m=.05, max_height_m=6., speed_m_s=.3):
    """Reach a fixed height above the measured landed body, using velocity only."""
    if max_height_m not in (6., 10., 42., 62.):
        raise ValueError('Unsupported initial climb height limit')
    if not np.isfinite(height_m) or not .5 <= height_m <= max_height_m:
        raise ValueError(f'Initial climb height must be within 0.5–{max_height_m:g}m')
    if not np.isfinite(tolerance_m) or not .005 <= tolerance_m <= .05:
        raise ValueError('Invalid initial climb tolerance')
    if not .1 <= speed_m_s <= 1.:
        raise ValueError('Initial climb speed must be within 0.1-1.0 m/s')
    target_z=float(origin[2])-height_m
    # The high-building setup retains 0.3m/s bounded vertical velocity. Allow
    # sufficient time for the 40m climb rather than changing the flight dynamics.
    timeout_s=180. if max_height_m == 42. else (60. if max_height_m == 10. else 45.)
    if speed_m_s != .3 or max_height_m == 62.:
        timeout_s=45.+1.5*height_m/speed_m_s
    deadline=time.monotonic()+timeout_s
    previous=None;stamp=None;stable=0;previous_vz=0.
    try:
        while True:
            state,position,velocity=observe()
            if stamp is not None and state.timestamp<=stamp:raise RuntimeError('Stale initial climb telemetry')
            stamp=state.timestamp
            if time.monotonic()>deadline:raise TimeoutError(f'Initial climb exceeded {timeout_s:g}s')
            if np.linalg.norm(position[:2]-origin[:2])>.25:raise RuntimeError('Initial climb horizontal drift exceeded 0.25m')
            error=target_z-position[2]
            stable=stable+1 if abs(error)<=tolerance_m and np.linalg.norm(velocity)<.03 else 0
            if stable>=3:return dict(target_height_m=height_m,actual_height_m=float(origin[2]-position[2]),
                tolerance_m=tolerance_m,reference='measured landed body origin; positive upward',
                physical_velocity_climb=True)
            desired=float(np.clip(.8*error-.8*velocity[2],-speed_m_s,speed_m_s))
            vz=float(np.clip(desired,previous_vz-.04,previous_vz+.04));previous_vz=vz
            current=call('moveByVelocityAsync',vx=0.,vy=0.,vz=vz,duration=1.,yaw_mode=airsim.YawMode(True,0))
            if previous is not None:
                append_json(out/'initial_climb.jsonl',dict(event='lease_replaced',result=previous.get()))
            previous=current
            append_json(out/'initial_climb.jsonl',dict(event='command',target_z=target_z,position=position.tolist(),velocity=velocity.tolist(),vz=vz))
            time.sleep(.2)
    finally:
        call('cancelLastTask')
        if previous is not None:append_json(out/'initial_climb.jsonl',dict(event='lease_cancelled',result=previous.get()))

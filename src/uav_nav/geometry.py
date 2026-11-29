"""Frames, angles and the bounded references the bridge flies.

AirSim reports NED positions and FRD bodies; the references are built in a local ENU
frame with FLU bodies, starting at the landed body origin. A line is a level forward
action or a vertical climb or descent; a turn is a bounded yaw rotation.
"""
import math

import numpy as np


NED_TO_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
FRD_TO_FLU = np.diag([1., -1., -1.])


def finite_vector(value, size=3, name="vector"):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must have {size} finite elements")
    return result


def ned_to_enu_vector(value):
    return NED_TO_ENU @ finite_vector(value)


def enu_to_ned_vector(value):
    return NED_TO_ENU.T @ finite_vector(value)


def quaternion_to_matrix(value):
    w, x, y, z = finite_vector(value, 4, "quaternion")
    norm = w*w+x*x+y*y+z*z
    if abs(norm-1.) > .01:
        raise ValueError("Quaternion is not unit length")
    w, x, y, z = np.array([w, x, y, z])/math.sqrt(norm)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def matrix_to_quaternion(value):
    r = np.asarray(value, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all()
            or np.linalg.norm(r.T @ r-np.eye(3)) > 1e-5
            or abs(np.linalg.det(r)-1.) > 1e-5):
        raise ValueError("Rotation matrix must be right handed and orthonormal")
    # Largest-component method remains stable around rotations of pi.
    candidates = np.array([1+np.trace(r), 1+r[0,0]-r[1,1]-r[2,2],
                           1-r[0,0]+r[1,1]-r[2,2], 1-r[0,0]-r[1,1]+r[2,2]])
    i = int(np.argmax(candidates)); s = 2*math.sqrt(max(0., candidates[i]))
    if i == 0: q = [s/4, (r[2,1]-r[1,2])/s, (r[0,2]-r[2,0])/s, (r[1,0]-r[0,1])/s]
    elif i == 1: q = [(r[2,1]-r[1,2])/s, s/4, (r[0,1]+r[1,0])/s, (r[0,2]+r[2,0])/s]
    elif i == 2: q = [(r[0,2]-r[2,0])/s, (r[0,1]+r[1,0])/s, s/4, (r[1,2]+r[2,1])/s]
    else: q = [(r[1,0]-r[0,1])/s, (r[0,2]+r[2,0])/s, (r[1,2]+r[2,1])/s, s/4]
    q = np.asarray(q); q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def ned_frd_to_enu_flu_quaternion(value):
    return matrix_to_quaternion(NED_TO_ENU @ quaternion_to_matrix(value) @ FRD_TO_FLU)


def yaw_from_quaternion(value):
    r = quaternion_to_matrix(value)
    return math.atan2(r[1, 0], r[0, 0])


def wrap_radians(value):
    if not math.isfinite(value): raise ValueError("Nonfinite angle")
    return (value+math.pi) % (2*math.pi)-math.pi


class BoundedProfile:
    """Accelerate, cruise and brake one scalar from a moving state to rest on a target.

    Constant-acceleration pieces. A start that moves away from the target, cannot
    stop before it, or exceeds the rate limit is handled by the same pieces: the
    start state is kept and braked, never clipped, and an excessive start rate is
    reported as ``initial_rate_exceeded``.
    """
    def __init__(self, start_s, value, rate, target, max_rate, max_acceleration):
        try:
            values = [float(v) for v in (start_s, value, rate, target, max_rate, max_acceleration)]
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid motion profile") from None
        if not all(math.isfinite(v) for v in values) or values[4] <= 0. or values[5] <= 0.:
            raise ValueError("Invalid motion profile")
        (self.start_s, self.initial, self.initial_rate, self.target,
         self.max_rate, self.max_acceleration) = values
        self.initial_rate_exceeded = abs(self.initial_rate) > self.max_rate
        self._segments = []
        position = self.initial; rate = self.initial_rate; elapsed = 0.
        acceleration = self.max_acceleration; maximum = self.max_rate; target = self.target

        def append(acceleration_value, duration):
            nonlocal position, rate, elapsed
            if not math.isfinite(duration) or duration < 0.:
                raise ValueError("Nonfinite motion profile duration")
            if duration == 0.:
                return
            self._segments.append((elapsed, duration, position, rate, acceleration_value))
            position += rate*duration+.5*acceleration_value*duration*duration
            rate += acceleration_value*duration
            elapsed += duration
            if not all(math.isfinite(v) for v in (position, rate, elapsed)):
                raise ValueError("Motion profile calculation overflowed")

        if self.initial_rate_exceeded:
            sign = math.copysign(1., rate)
            append(-sign*acceleration, (abs(rate)-maximum)/acceleration)
            # The finite recovery piece ends exactly at the rate limit.
            rate = sign*maximum

        # Choose the first acceleration from where the start state would come to
        # rest, not from the bearing of the target. A start moving away from the
        # target, or too fast to stop before it, then brakes and returns within
        # this one profile.
        stopping_position = position+rate*abs(rate)/(2.*acceleration)
        direction = 1. if target >= stopping_position else -1.
        distance = direction*(target-position)
        initial_rate = direction*rate
        peak_squared = acceleration*distance+.5*initial_rate*initial_rate
        if not math.isfinite(peak_squared):
            raise ValueError("Motion profile calculation overflowed")
        peak = math.sqrt(max(0., peak_squared))
        bounded_peak = min(maximum, peak)
        append(direction*acceleration, max(0., (bounded_peak-initial_rate)/acceleration))
        if peak > maximum:
            cruise_distance = distance-(2.*maximum*maximum-initial_rate*initial_rate)/(2.*acceleration)
            append(0., max(0., cruise_distance/maximum))
        append(-direction*acceleration, bounded_peak/acceleration)
        self.duration_s = elapsed
        self.peak_rate = max(abs(self.initial_rate), bounded_peak)

    def sample(self, time_s):
        """Value, rate and acceleration; the start state before, rest on the target after."""
        try:
            elapsed = float(time_s)-self.start_s
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid motion profile query time") from None
        if not math.isfinite(elapsed):
            raise ValueError("Invalid motion profile query time")
        if elapsed <= 0.:
            return self.initial, self.initial_rate, 0.
        for start, duration, position, rate, acceleration in self._segments:
            if elapsed < start+duration:
                local = elapsed-start
                return (position+rate*local+.5*acceleration*local*local,
                        rate+acceleration*local, acceleration)
        return self.target, 0., 0.


class BoundedYawReference:
    """A BoundedProfile over the shortest rotation from a measured yaw state.

    The yaw is continuous (unwrapped) from the measured start.
    """
    def __init__(self, start_s, yaw_rad, yaw_rate_rad_s, target_yaw_rad,
                 max_yaw_rate_rad_s=math.radians(2.),
                 max_yaw_acceleration_rad_s2=math.radians(2.)):
        try:
            initial, target = float(yaw_rad), float(target_yaw_rad)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Invalid yaw reference") from None
        if not math.isfinite(initial) or not math.isfinite(target):
            raise ValueError("Invalid yaw reference")
        self.delta = wrap_radians(target-initial)
        self.profile = BoundedProfile(start_s, initial, yaw_rate_rad_s, initial+self.delta,
                                      max_yaw_rate_rad_s, max_yaw_acceleration_rad_s2)
        self._segments = self.profile._segments
        self.start_s, self.duration_s = self.profile.start_s, self.profile.duration_s
        self.initial, self.initial_rate_rad_s = initial, self.profile.initial_rate
        self.max_yaw_rate_rad_s = self.profile.max_rate
        self.max_yaw_acceleration_rad_s2 = self.profile.max_acceleration
        self.initial_rate_exceeded = self.profile.initial_rate_exceeded
        self.maximum_reference_rate_rad_s = self.profile.peak_rate

    def sample(self, time_s):
        return self.profile.sample(time_s)[:2]

    def acceleration(self, time_s):
        return self.profile.sample(time_s)[2]


class LineReference:
    """Straight flight to rest on a target: accelerate, cruise, brake.

    The reference starts at ``start_m`` moving at ``speed_m_s`` along the line and
    never leaves the segment from there to ``target_m``. Sampling has the shape
    of ``PolynomialTrajectory.sample``. The direct bridge flies forward actions
    as level lines and climbs or descents as vertical ones.
    """
    trajectory_id = None

    def __init__(self, start_s, start_m, speed_m_s, target_m, max_speed_m_s,
                 max_acceleration_m_s2, goal_token=None):
        self.start_m = finite_vector(start_m, name="line start").copy()
        self.target_m = finite_vector(target_m, name="line target").copy()
        delta = self.target_m-self.start_m
        length = float(np.linalg.norm(delta))
        if isinstance(speed_m_s, (bool, np.bool_)) or not math.isfinite(speed_m_s) or speed_m_s < 0.:
            raise ValueError("A line reference starts at rest or moving towards its target")
        if length < 1e-6 and speed_m_s:
            raise ValueError("A moving line reference needs a direction")
        self.direction = delta/length if length >= 1e-6 else np.zeros(3)
        self.profile = BoundedProfile(start_s, 0., speed_m_s, length, max_speed_m_s, max_acceleration_m_s2)
        self.start_s, self.duration_s = self.profile.start_s, self.profile.duration_s
        self.goal_token = goal_token

    def sample(self, time_s):
        distance, speed, acceleration = self.profile.sample(time_s)
        return (self.start_m+distance*self.direction, speed*self.direction,
                acceleration*self.direction, np.zeros(3))


def angle_difference(a,b):
    return abs((a-b+180)%360-180)


def origin_from_pair(carla_position,ned_position):
    c=np.asarray(carla_position,dtype=float);n=np.asarray(ned_position,dtype=float)
    if c.shape!=(3,) or n.shape!=(3,) or not np.isfinite(np.r_[c,n]).all():
        raise ValueError('Invalid coordinate anchor')
    return c-n*np.array([1.,1.,-1.])


def yaw_deg(q):
    return math.degrees(math.atan2(2*(q.w_val*q.z_val+q.x_val*q.y_val),1-2*(q.y_val*q.y_val+q.z_val*q.z_val)))

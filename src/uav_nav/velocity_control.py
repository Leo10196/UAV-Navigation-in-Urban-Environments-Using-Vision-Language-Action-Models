"""Velocity commands that track a reference: position and heading feedback on top of the reference rates, then limits.

v_cmd = v_ref + 0.5 x (p_ref - p_measured); yaw_rate_cmd = yaw_rate_ref + 0.8 x wrap(yaw_ref - yaw_measured),
followed by speed, acceleration, yaw-rate and yaw-acceleration limits.
"""
import math

import numpy as np

from .geometry import enu_to_ned_vector, finite_vector, wrap_radians


def _finite_scalar(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be finite")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive_scalar(value, name):
    result = _finite_scalar(value, name)
    if result <= 0.:
        raise ValueError(f"{name} must be positive")
    return result


DIRECT_SPEED_CEILING_M_S = 1.5   # Straight references of the direct bridge.


def execution_speed_limits(cruise_speed_m_s, max_speed_m_s, ceiling_m_s=DIRECT_SPEED_CEILING_M_S):
    """Validate the cruise target and its independent command safety cap."""
    if any(type(value) not in (int, float) or not math.isfinite(value)
           for value in (cruise_speed_m_s, max_speed_m_s)):
        raise ValueError("Execution speeds must be finite numbers")
    if not 0 < cruise_speed_m_s <= max_speed_m_s <= ceiling_m_s:
        raise ValueError(f"Execution speeds must satisfy 0 < cruise <= max_speed <= {ceiling_m_s}")
    return float(cruise_speed_m_s), float(max_speed_m_s)


def _limit_norm(vector, maximum):
    norm = math.hypot(*vector)
    if not math.isfinite(norm):
        raise ValueError("Velocity calculation overflowed")
    return vector if norm <= maximum else vector * (maximum / norm)


class VelocityTracker:
    """Track timed references with position and optional measured-velocity feedback.

    ``reset`` seeds the slew limiter from measured motion.  If that motion
    already exceeds a configured command cap, its seed is projected onto the
    command limit and the projection is reported; both a strict speed cap and
    an instantaneous slew bound from an over-limit measurement cannot hold.

    The vehicle follows a velocity command with a lag. The two lead times add
    ``lead * reference acceleration`` to the command so that a reference which
    accelerates or brakes is followed without that lag; zero leaves it out.
    """

    def __init__(self, *, position_gain_s=.5, velocity_gain=0., yaw_gain_s=.8,
                 max_speed_m_s=.6, max_yaw_rate_rad_s=math.radians(2.),
                 max_acceleration_m_s2=.5,
                 max_yaw_acceleration_rad_s2=math.radians(2.),
                 acceleration_lead_s=0., yaw_acceleration_lead_s=0.):
        self.position_gain_s = _positive_scalar(position_gain_s, "position gain")
        self.velocity_gain = _finite_scalar(velocity_gain, "velocity gain")
        # Supported tuning range, not a guarantee of closed-loop stability.
        if not 0. <= self.velocity_gain <= 1.:
            raise ValueError("velocity gain must be between 0 and 1")
        self.yaw_gain_s = _positive_scalar(yaw_gain_s, "yaw gain")
        self.max_speed_m_s = _positive_scalar(max_speed_m_s, "speed limit")
        self.max_yaw_rate_rad_s = _positive_scalar(max_yaw_rate_rad_s, "yaw rate limit")
        self.max_acceleration_m_s2 = _positive_scalar(max_acceleration_m_s2, "acceleration limit")
        self.max_yaw_acceleration_rad_s2 = _positive_scalar(
            max_yaw_acceleration_rad_s2, "yaw acceleration limit")
        self.acceleration_lead_s = _finite_scalar(acceleration_lead_s, "acceleration lead")
        self.yaw_acceleration_lead_s = _finite_scalar(yaw_acceleration_lead_s, "yaw acceleration lead")
        if not 0. <= self.acceleration_lead_s <= 2. or not 0. <= self.yaw_acceleration_lead_s <= 2.:
            raise ValueError("acceleration leads must be between 0 and 2 seconds")
        self._timestamp = None
        self._velocity = None
        self._yaw_rate = None
        self._seed_clipped = None

    def reset(self, measured_velocity, yaw_rate, timestamp):
        velocity = finite_vector(measured_velocity, name="measured ENU velocity").copy()
        rate = _finite_scalar(yaw_rate, "measured ENU yaw rate")
        stamp = _finite_scalar(timestamp, "simulation timestamp")
        bounded_velocity = _limit_norm(velocity, self.max_speed_m_s).copy()
        bounded_rate = min(self.max_yaw_rate_rad_s, max(-self.max_yaw_rate_rad_s, rate))
        self._velocity = bounded_velocity
        self._yaw_rate = bounded_rate
        self._timestamp = stamp
        self._seed_clipped = {
            "velocity": bool(np.any(bounded_velocity != velocity)),
            "yaw_rate": bounded_rate != rate,
        }

    def compute(self, position, yaw, p_ref, v_ref, yaw_ref, yaw_rate_ref,
                simulation_time, *, measured_velocity=None, acceleration_ref=None,
                yaw_acceleration_ref=0.):
        if self._timestamp is None:
            raise RuntimeError("VelocityTracker.reset must precede compute")
        position = finite_vector(position, name="measured ENU position")
        reference_position = finite_vector(p_ref, name="reference ENU position")
        reference_velocity = finite_vector(v_ref, name="reference ENU velocity")
        measured_yaw = _finite_scalar(yaw, "measured ENU yaw")
        reference_yaw = _finite_scalar(yaw_ref, "reference ENU yaw")
        reference_rate = _finite_scalar(yaw_rate_ref, "reference ENU yaw rate")
        velocity_lead = (np.zeros(3) if acceleration_ref is None or not self.acceleration_lead_s else
            self.acceleration_lead_s*finite_vector(acceleration_ref, name="reference ENU acceleration"))
        rate_lead = self.yaw_acceleration_lead_s*_finite_scalar(
            yaw_acceleration_ref, "reference ENU yaw acceleration")
        stamp = _finite_scalar(simulation_time, "simulation timestamp")
        dt = stamp - self._timestamp
        if dt < 0.:
            raise ValueError("Simulation timestamp moved backwards")
        if not math.isfinite(dt):
            raise ValueError("Simulation time interval overflowed")
        if self.velocity_gain and measured_velocity is None:
            raise ValueError("Measured ENU velocity is required with velocity feedback")
        measured_velocity = (None if measured_velocity is None else
                             finite_vector(measured_velocity, name="measured ENU velocity"))

        with np.errstate(over="ignore", invalid="ignore"):
            position_error = reference_position - position
            unconstrained_velocity = reference_velocity + self.position_gain_s * position_error
            velocity_error = (None if measured_velocity is None else
                              reference_velocity - measured_velocity)
            velocity_feedback = (np.zeros(3) if not self.velocity_gain else
                                 self.velocity_gain * velocity_error)
            # Avoid even an extra addition on the original zero-gain path.
            if self.velocity_gain:
                unconstrained_velocity = unconstrained_velocity + velocity_feedback
            if velocity_lead.any():
                unconstrained_velocity = unconstrained_velocity + velocity_lead
        if velocity_error is not None and not np.isfinite(velocity_error).all():
            raise ValueError("Velocity feedback calculation overflowed")
        if not np.isfinite(unconstrained_velocity).all():
            raise ValueError("Position feedback calculation overflowed")
        yaw_error = wrap_radians(reference_yaw - measured_yaw)
        unconstrained_rate = reference_rate + self.yaw_gain_s * yaw_error
        if rate_lead:
            unconstrained_rate = unconstrained_rate + rate_lead
        if not math.isfinite(unconstrained_rate):
            raise ValueError("Yaw feedback calculation overflowed")

        desired_velocity = _limit_norm(unconstrained_velocity, self.max_speed_m_s)
        desired_rate = min(self.max_yaw_rate_rad_s,
                           max(-self.max_yaw_rate_rad_s, unconstrained_rate))
        velocity_delta = desired_velocity - self._velocity
        maximum_delta = self.max_acceleration_m_s2 * dt
        yaw_delta = desired_rate - self._yaw_rate
        maximum_yaw_delta = self.max_yaw_acceleration_rad_s2 * dt
        bounded_delta = _limit_norm(velocity_delta, maximum_delta)
        bounded_yaw_delta = min(maximum_yaw_delta, max(-maximum_yaw_delta, yaw_delta))
        velocity = self._velocity + bounded_delta
        rate = self._yaw_rate + bounded_yaw_delta

        evidence = {
            "simulation_time_s": stamp,
            "dt_s": dt,
            "position_error_enu_m": position_error.tolist(),
            "yaw_error_rad": yaw_error,
            "reference_velocity_enu_m_s": reference_velocity.tolist(),
            "measured_velocity_enu_m_s": None if measured_velocity is None else measured_velocity.tolist(),
            "velocity_error_enu_m_s": None if velocity_error is None else velocity_error.tolist(),
            "velocity_feedback_enu_m_s": velocity_feedback.tolist(),
            "velocity_gain": self.velocity_gain,
            "velocity_lead_enu_m_s": velocity_lead.tolist(),
            "yaw_rate_lead_enu_rad_s": rate_lead,
            "reference_yaw_rate_enu_rad_s": reference_rate,
            "unconstrained_velocity_enu_m_s": unconstrained_velocity.tolist(),
            "unconstrained_yaw_rate_enu_rad_s": unconstrained_rate,
            "speed_saturated": bool(np.any(desired_velocity != unconstrained_velocity)),
            "yaw_rate_saturated": desired_rate != unconstrained_rate,
            "acceleration_limited": bool(np.any(bounded_delta != velocity_delta)),
            "yaw_acceleration_limited": bounded_yaw_delta != yaw_delta,
            "reset_seed_clipped": dict(self._seed_clipped),
        }
        # Commit only after every input and calculation has been validated.
        self._velocity = velocity.copy()
        self._yaw_rate = rate
        self._timestamp = stamp
        return {"velocity_enu_m_s": velocity.tolist(),
                "yaw_rate_enu_rad_s": rate, "evidence": evidence}


def sdk_velocity_arguments(velocity_enu_m_s, yaw_rate_enu_rad_s):
    """Return NED vx/vy/vz and clockwise yaw rate in SDK degrees/second."""
    velocity_ned = enu_to_ned_vector(velocity_enu_m_s)
    yaw_rate = -math.degrees(_finite_scalar(yaw_rate_enu_rad_s, "ENU yaw rate"))
    return (*velocity_ned.tolist(), yaw_rate)

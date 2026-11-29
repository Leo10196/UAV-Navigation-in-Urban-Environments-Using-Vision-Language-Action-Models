"""The onboard camera: frames and the vehicle pose bound to each one.

A frame comes from one AirSim image request; the body pose at exposure is recovered
from the pose the image response carries and the fixed camera extrinsics, never from a
later pose RPC. Every RPC goes through an audited read-only allowlist.
``expected_camera_rotation_deg`` is [pitch, roll, yaw], as in AirSim settings.
"""
from __future__ import annotations
import datetime as dt
import json
import math
from pathlib import Path
import time

import numpy as np

from .geometry import matrix_to_quaternion


READ_ONLY_METHODS = frozenset({
    "getMultirotorState", "simGetVehiclePose", "simGetCameraInfo", "simGetImages",
    "simGetCollisionInfo", "isApiControlEnabled",
})
IMAGE_PAYLOAD_FIELDS = frozenset({"image_data_uint8", "image_data_float"})


def _stamp():
    return {"monotonic_ns": time.monotonic_ns(),
            "wall_utc": dt.datetime.now(dt.timezone.utc).isoformat()}


def _json_value(value):
    """Serialize AirSim types, retaining metadata but never image payloads/NaN."""
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"binary_payload_omitted": True, "byte_count": len(value)}
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()
                if str(k) not in IMAGE_PAYLOAD_FIELDS}
    if hasattr(value, "__dict__"):
        # AirSim types put defaults on the class and RPC data on the instance.
        fields = {}
        for cls in reversed(type(value).__mro__):
            fields.update({k: v for k, v in vars(cls).items()
                           if not k.startswith("_") and not callable(v)
                           and not isinstance(v, (staticmethod, classmethod, property))})
        fields.update(vars(value))
        return _json_value(fields)
    raise TypeError(f"Unsupported log value: {type(value).__name__}")


def _write_line(stream, data):
    stream.write(json.dumps(_json_value(data), ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


class AuditedReadOnlyRPC:
    def __init__(self, client, stream, vehicle_name, scope="sampling"):
        self.client = client
        self.stream = stream
        self.vehicle_name = vehicle_name
        self.scope = scope
        self.sequence = 0

    def call(self, method, *args, **kwargs):
        if method not in READ_ONLY_METHODS:
            raise ValueError(f"RPC is not permitted: {method}")
        if kwargs.get("vehicle_name") != self.vehicle_name:
            raise ValueError("Every vehicle RPC must explicitly bind the configured vehicle")
        if method in {"simGetCameraInfo", "simGetImages"} and kwargs.get("external") is not False:
            raise ValueError("Camera RPCs must explicitly set external=False")
        self.sequence += 1
        started = _stamp()
        base = {"scope": self.scope, "rpc_id": self.sequence, "method": method, "args": args,
                "kwargs": kwargs, "started": started}
        _write_line(self.stream, {**base, "event": "attempt"})
        try:
            result = getattr(self.client, method)(*args, **kwargs)
        except BaseException as exc:
            ended = _stamp()
            _write_line(self.stream, {**base, "event": "exception", "ended": ended,
                                     "duration_s": (ended["monotonic_ns"] - started["monotonic_ns"]) / 1e9,
                                     "error": {"type": type(exc).__name__, "message": str(exc)}})
            raise
        ended = _stamp()
        _write_line(self.stream, {**base, "event": "complete", "ended": ended,
                                 "duration_s": (ended["monotonic_ns"] - started["monotonic_ns"]) / 1e9,
                                 "result": result})
        return result


def _vector(value):
    result = np.array([value.x_val, value.y_val, value.z_val], dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite position or vector")
    return result


def _rotation(q):
    values = np.array([q.x_val, q.y_val, q.z_val, q.w_val], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite quaternion")
    norm = float(np.linalg.norm(values))
    if abs(norm - 1.0) > 0.01:
        raise ValueError(f"Invalid quaternion norm: {norm}")
    x, y, z, w = values / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _rotation_error_deg(first, second):
    cosine = (np.trace(first.T @ second) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(cosine, -1, 1))))


def _settings_rotation(pitch_roll_yaw):
    pitch, roll, yaw = np.radians(np.array(pitch_roll_yaw, dtype=float))
    if not np.isfinite([pitch, roll, yaw]).all():
        raise ValueError("Non-finite configured camera rotation")
    cp, sp, cr, sr, cy, sy = math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll), math.cos(yaw), math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
                     [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
                     [-sp, cp*sr, cp*cr]])


def _pose_arrays(pose):
    return _vector(pose.position), _rotation(pose.orientation)


def validated_camera_extrinsics(sample):
    """Return explicit fixed extrinsics backed by a successful static check.

    There is deliberately no pose-after/default-camera compatibility fallback
    for a new navigation request. Old logs remain available for offline review.
    """
    if not isinstance(sample, dict):
        raise ValueError('Image body pose requires a sample with explicit camera extrinsics')
    record = sample.get('camera_extrinsics')
    if not isinstance(record, dict) or record.get('protocol') != 'verified_static_camera_extrinsics_v1':
        raise ValueError('Image body pose requires verified fixed camera extrinsics')
    binding = record.get('static_camera_binding', {})
    if (not isinstance(binding, dict) or binding.get('passed') is not True
            or binding.get('status') != 'verified_static_consistency'
            or type(record.get('source_image_timestamp_ns')) is not int
            or record['source_image_timestamp_ns'] <= 0):
        raise ValueError('Camera extrinsics lack successful static-binding evidence')
    for key in ('offset_body_m', 'rotation_pitch_roll_yaw_deg'):
        value = np.asarray(record.get(key), dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('Camera extrinsics require three finite values: '+key)
    for key in ('vehicle_name', 'camera_name'):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError('Camera extrinsics require explicit '+key)
        if key in sample and str(sample[key]) != record[key]:
            raise ValueError('Camera extrinsics differ from sampled '+key)
    return _json_value(record)


def image_body_pose(sample):
    """Recover the NED/FRD body pose at the returned image's camera pose.

    R_WC = R_WB R_BC and p_WC = p_WB + R_WB t_BC. Sequential
    vehicle-pose RPCs do not supply the image-time body pose. This operation
    relates image metadata through verified rigid extrinsics; it does not
    synchronize those RPCs or assign a precise host time to the image.
    """
    extrinsics = validated_camera_extrinsics(sample)
    if ('image_response' in sample) == ('image_responses' in sample):
        raise ValueError('Expected one unambiguous image response')
    if 'image_responses' in sample:
        responses = sample['image_responses']
        if not isinstance(responses, (list, tuple)) or len(responses) != 1:
            raise ValueError('Expected exactly one static image response')
        response = _json_value(responses[0])
    else:
        response = _json_value(sample['image_response'])
    if not isinstance(response, dict):
        raise ValueError('Invalid image response metadata')
    if response.get('camera_name') is not None and str(response['camera_name']) != extrinsics['camera_name']:
        raise ValueError('Image response differs from verified camera identity')
    stamp = response.get('time_stamp')
    if type(stamp) is not int or stamp <= 0:
        raise ValueError('Invalid image response timestamp for body pose')
    checked_stamp = sample.get('checks', {}).get('image_timestamp_increasing', {}).get('timestamp')
    if checked_stamp is not None and checked_stamp != stamp:
        raise ValueError('Image response timestamp differs from sampled image history')
    position = response.get('camera_position', {})
    orientation = response.get('camera_orientation', {})
    try:
        p_camera = np.asarray([position[k] for k in ('x_val', 'y_val', 'z_val')], dtype=float)
        # Reuse the same quaternion validation and settings convention as the
        # static camera-binding check, including nonzero pitch/roll/yaw.
        from types import SimpleNamespace
        r_camera = _rotation(SimpleNamespace(**orientation))
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Incomplete image response camera pose') from exc
    if not np.isfinite(p_camera).all():
        raise ValueError('Non-finite image response camera position')
    r_body = r_camera @ _settings_rotation(extrinsics['rotation_pitch_roll_yaw_deg']).T
    p_body = p_camera-r_body @ np.asarray(extrinsics['offset_body_m'], dtype=float)
    q_body = matrix_to_quaternion(r_body)
    return {'protocol': 'image_response_fixed_extrinsics_v1',
            'position': dict(zip(('x_val', 'y_val', 'z_val'), p_body.tolist())),
            'orientation': dict(zip(('w_val', 'x_val', 'y_val', 'z_val'), q_body.tolist())),
            'image_timestamp_ns': stamp,
            'extrinsics_source_image_timestamp_ns': extrinsics['source_image_timestamp_ns']}


def _check(sample, name, passed, **details):
    sample["checks"][name] = {"passed": bool(passed), **details}


def _check_geometry(sample, before, after, camera, response, config):
    p0, r0 = _pose_arrays(before)
    p1, r1 = _pose_arrays(after)
    pc, rc = _pose_arrays(camera.pose)
    pi, ri = _vector(response.camera_position), _rotation(response.camera_orientation)
    translation = float(np.linalg.norm(p1 - p0))
    rotation = _rotation_error_deg(r0, r1)
    stationary = translation <= config["stationary_translation_m"] and rotation <= config["stationary_rotation_deg"]
    _check(sample, "stationary_during_image_rpc", stationary,
           translation_m=translation, rotation_deg=rotation,
           caveat="Sequential pose RPCs bracket image capture; no atomic synchronization is claimed.")
    expected_offset = np.array(config["expected_camera_offset_m"], dtype=float)
    expected_rotation = _settings_rotation(config["expected_camera_rotation_deg"])
    bindings = []
    for label, body_position, body_rotation in [("before", p0, r0), ("after", p1, r1)]:
        offset = body_rotation.T @ (pi - body_position)
        position_error = float(np.linalg.norm(offset - expected_offset))
        rotation_error = _rotation_error_deg(expected_rotation, body_rotation.T @ ri)
        bindings.append({"body_pose": label, "camera_offset_body_m": offset.tolist(),
                         "position_error_m": position_error, "rotation_error_deg": rotation_error})
    geometry_ok = all(b["position_error_m"] <= config["translation_tolerance_m"]
                      and b["rotation_error_deg"] <= config["rotation_tolerance_deg"] for b in bindings)
    _check(sample, "static_camera_binding", stationary and geometry_ok,
           status="verified_static_consistency" if stationary and geometry_ok else
                  "incomplete_body_unstable" if not stationary else "geometry_mismatch",
           comparisons=bindings,
           caveat="Static configuration consistency only; camera motion binding is checked per frame.")
    metadata_position_error = float(np.linalg.norm(pc - pi))
    metadata_rotation_error = _rotation_error_deg(rc, ri)
    _check(sample, "camera_metadata_consistency",
           metadata_position_error <= config["translation_tolerance_m"] and
           metadata_rotation_error <= config["rotation_tolerance_deg"],
           position_error_m=metadata_position_error, rotation_error_deg=metadata_rotation_error)


def _validate_state(sample, state, camera, collision, api_control):
    estimated = state.kinematics_estimated
    _vector(estimated.position)
    _rotation(estimated.orientation)
    for field in ("linear_velocity", "angular_velocity", "linear_acceleration", "angular_acceleration"):
        _vector(getattr(estimated, field))
    timestamp = int(state.timestamp)
    fov = float(camera.fov)
    # Collision is recorded, not treated as a motion/action failure for a landed probe.
    _vector(collision.normal)
    _vector(collision.impact_point)
    _vector(collision.position)
    _check(sample, "state_and_camera_valid", timestamp > 0 and math.isfinite(fov) and
           0 < fov < 180 and isinstance(api_control, (bool, np.bool_)),
           state_timestamp=timestamp, camera_fov_deg=fov)


def collect_samples(client, airsim_module, run_dir: Path, config: dict, *, on_sample=None) -> dict:
    """Collect all requested samples or stop at the first failure; never retry.

    run_dir must already exist. Log/image outputs are exclusively created and
    cannot overwrite an earlier run. Exceptions become failed results;
    KeyboardInterrupt is logged and re-raised for the launcher's cleanup path.
    """
    # Image decoding belongs to the simulator environment. The shared rigid
    # camera geometry is also imported by the isolated model worker.
    import cv2
    run_dir = Path(run_dir)
    count = config["sample_count"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("sample_count must be a positive integer")
    interval = float(config["sample_interval_s"])
    if not math.isfinite(interval) or interval < 0.5:
        raise ValueError("sample_interval_s must be finite and at least 0.5 seconds")
    vehicle = config["vehicle_name"]
    camera_name = str(config["camera_name"])
    if not vehicle or not camera_name:
        raise ValueError("Explicit vehicle_name and camera_name are required")
    for name in ("frames", "samples.jsonl", "sampling_summary.json"):
        if (run_dir / name).exists():
            raise FileExistsError(f"Refusing to overwrite sampling output: {run_dir / name}")
    frames = run_dir / "frames"
    frames.mkdir()
    summary = {"passed": False, "requested_samples": count, "attempted_samples": 0,
               "passed_samples": 0, "checks": [], "control_commands_sent": 0,
               "evidence_scope": "Read-only RPCs and static camera geometry; motion binding untested."}
    previous_image_timestamp = None
    previous_end = None
    interrupted = None
    with (run_dir / "samples.jsonl").open("x", encoding="utf-8") as samples_log, \
            (run_dir / "rpc_calls.jsonl").open("a", encoding="utf-8") as rpc_log:
        rpc = AuditedReadOnlyRPC(client, rpc_log, vehicle)
        for index in range(count):
            sample = {"sample_index": index, "started": _stamp(), "checks": {}, "passed": False,
                      "vehicle_name": vehicle, "camera_name": camera_name}
            summary["attempted_samples"] += 1
            try:
                if previous_end is not None:
                    sample["phase"] = "waiting_for_sample_interval"
                    time.sleep(max(0.0, previous_end + interval - time.monotonic()))
                sample["started"] = _stamp()
                sample["phase"] = "collecting"
                before = rpc.call("simGetVehiclePose", vehicle_name=vehicle)
                sample["pose_before"] = before
                state = rpc.call("getMultirotorState", vehicle_name=vehicle)
                sample["state"] = state
                camera = rpc.call("simGetCameraInfo", camera_name, vehicle_name=vehicle, external=False)
                sample["camera_info"] = camera
                request = airsim_module.ImageRequest(camera_name, airsim_module.ImageType.Scene,
                                                    pixels_as_float=False, compress=True)
                sample["image_request"] = request
                image_rpc_started = _stamp()
                responses = rpc.call("simGetImages", [request], vehicle_name=vehicle, external=False)
                sample['image_rpc_host_interval'] = {'started': image_rpc_started, 'ended': _stamp(),
                    'scope': 'Host RPC bracket only; not a synchronized image/vehicle-state snapshot.'}
                sample["image_responses"] = responses
                after = rpc.call("simGetVehiclePose", vehicle_name=vehicle)
                sample["pose_after"] = after
                collision = rpc.call("simGetCollisionInfo", vehicle_name=vehicle)
                sample["collision_info"] = collision
                api_control = rpc.call("isApiControlEnabled", vehicle_name=vehicle)
                sample["api_control_enabled"] = api_control
                if len(responses) != 1:
                    raise ValueError(f"Expected one image response, received {len(responses)}")
                response = responses[0]
                data = bytes(response.image_data_uint8)
                sample["image_byte_count"] = len(data)
                _check(sample, "nonempty_image", bool(data))
                frame_path = frames / f"{index:03d}.png"
                # Preserve the exact response even if corrupt or not actually PNG.
                with frame_path.open("xb") as frame:
                    frame.write(data)
                sample["image_file"] = str(frame_path.relative_to(run_dir))
                png_signature = data.startswith(b"\x89PNG\r\n\x1a\n")
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None
                decodable = image is not None
                _check(sample, "png_decodable", png_signature and decodable,
                       png_signature=png_signature, decoded=decodable)
                expected_shape = (config["image_height"], config["image_width"])
                dimensions_ok = (response.width == expected_shape[1] and response.height == expected_shape[0]
                                 and decodable and tuple(image.shape[:2]) == expected_shape
                                 and image.ndim == 3 and image.shape[2] in (3, 4))
                _check(sample, "image_dimensions", dimensions_ok, expected=list(expected_shape),
                       response=[response.height, response.width],
                       decoded_shape=list(image.shape) if decodable else None)
                returned_camera_name = getattr(response, "camera_name", None)
                _check(sample, "image_request_identity", response.image_type == airsim_module.ImageType.Scene
                       and response.compress is True and not response.pixels_as_float
                       and (returned_camera_name is None or str(returned_camera_name) == camera_name),
                       requested_camera_name=camera_name, returned_camera_name=returned_camera_name,
                       name_verification="server_returned_name" if returned_camera_name is not None
                       else "request_binding_only_server_does_not_return_name")
                timestamp = int(response.time_stamp)
                _check(sample, "image_timestamp_increasing", timestamp > 0 and
                       (previous_image_timestamp is None or timestamp > previous_image_timestamp),
                       timestamp=timestamp, previous_timestamp=previous_image_timestamp)
                _validate_state(sample, state, camera, collision, api_control)
                _check_geometry(sample, before, after, camera, response, config)
                if sample['checks']['static_camera_binding']['passed']:
                    sample['camera_extrinsics'] = {'protocol': 'verified_static_camera_extrinsics_v1',
                        'vehicle_name': vehicle, 'camera_name': camera_name,
                        'offset_body_m': list(config['expected_camera_offset_m']),
                        'rotation_pitch_roll_yaw_deg': list(config['expected_camera_rotation_deg']),
                        'source_image_timestamp_ns': timestamp,
                        'static_camera_binding': _json_value(sample['checks']['static_camera_binding'])}
                    sample['image_body_pose'] = image_body_pose(sample)
                sample["passed"] = all(check["passed"] for check in sample["checks"].values())
                if sample["passed"] and on_sample is not None:
                    # Image and state are validated before a model can see them.
                    # The callback returns evidence only, never an execution RPC.
                    sample["phase"] = "inference"
                    sample["inference"] = on_sample(_json_value(sample), run_dir / sample["image_file"])
                previous_image_timestamp = timestamp
                sample["phase"] = "completed"
            except (Exception, KeyboardInterrupt) as exc:
                sample["passed"] = False
                sample["error"] = {"type": type(exc).__name__, "message": str(exc)}
                _check(sample, "sampling_completed", False, reason=sample["error"])
                if isinstance(exc, KeyboardInterrupt):
                    interrupted = exc
            finally:
                sample["ended"] = _stamp()
                sample["duration_s"] = (sample["ended"]["monotonic_ns"] - sample["started"]["monotonic_ns"]) / 1e9
                _write_line(samples_log, sample)
            summary["checks"].append({"sample_index": index, "passed": sample["passed"],
                                      "failed_checks": {k: v for k, v in sample["checks"].items() if not v["passed"]}})
            if not sample["passed"]:
                break
            summary["passed_samples"] += 1
            previous_end = time.monotonic()
        summary["rpc_attempt_count"] = rpc.sequence
    summary["passed"] = summary["passed_samples"] == count
    with (run_dir / "sampling_summary.json").open("x", encoding="utf-8") as stream:
        json.dump(_json_value(summary), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    if interrupted is not None:
        raise interrupted
    return summary


def capture_moving_frame(client, airsim_module, run_dir, config, *, camera_extrinsics=None):
    """One onboard image without a hold command. No static-binding claim in motion."""
    import cv2
    run_dir = Path(run_dir)
    frames = run_dir/'frames'
    frames.mkdir(parents=True, exist_ok=False)
    sample = {'passed': False, 'checks': {}, 'started': _stamp(),
              'vehicle_name': config['vehicle_name'], 'camera_name': str(config['camera_name']),
              'evidence_scope': 'Moving onboard image; sequential poses, not static extrinsic validation'}
    with (run_dir/'rpc_calls.jsonl').open('x') as log:
        rpc = AuditedReadOnlyRPC(client, log, config['vehicle_name'], scope='moving_capture')
        kw = {'vehicle_name': config['vehicle_name']}
        try:
            sample['camera_extrinsics'] = validated_camera_extrinsics(
                {**sample, 'camera_extrinsics': camera_extrinsics})
            if (sample['camera_extrinsics']['offset_body_m'] != list(config['expected_camera_offset_m'])
                    or sample['camera_extrinsics']['rotation_pitch_roll_yaw_deg'] != list(config['expected_camera_rotation_deg'])):
                raise ValueError('Verified camera extrinsics differ from current sampling configuration')
            sample['pose_before'] = rpc.call('simGetVehiclePose', **kw)
            request = airsim_module.ImageRequest(str(config['camera_name']), airsim_module.ImageType.Scene,
                                                 pixels_as_float=False, compress=True)
            image_rpc_started = _stamp()
            replies = rpc.call('simGetImages', [request], external=False, **kw)
            sample['image_rpc_host_interval'] = {'started': image_rpc_started, 'ended': _stamp(),
                'scope': 'Host RPC bracket only; not a synchronized image/vehicle-state snapshot.'}
            sample['pose_after'] = rpc.call('simGetVehiclePose', **kw)
            if len(replies) != 1:
                raise ValueError('Expected one moving image')
            response = replies[0]
            sample['image_response'] = response
            data = bytes(response.image_data_uint8)
            (frames/'000.png').write_bytes(data)
            image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None
            if not data.startswith(b'\x89PNG\r\n\x1a\n') or image is None:
                raise ValueError('Moving image cannot be decoded as PNG')
            if (image.shape[:2] != (config['image_height'], config['image_width']) or
                image.ndim != 3 or image.shape[2] not in (3,4) or
                response.width != config['image_width'] or response.height != config['image_height']):
                raise ValueError('Moving image dimensions mismatch')
            if (response.image_type != airsim_module.ImageType.Scene or response.compress is not True or
                response.pixels_as_float or (getattr(response,'camera_name',None) is not None and str(response.camera_name) != str(config['camera_name']))):
                raise ValueError('Moving camera identity mismatch')
            for pose in (sample['pose_before'],sample['pose_after']): _pose_arrays(pose)
            _vector(response.camera_position); _rotation(response.camera_orientation)
            stamp = int(response.time_stamp)
            if stamp <= 0: raise ValueError('Invalid moving image timestamp')
            _check(sample,'image_timestamp_increasing',True,timestamp=stamp)
            sample['image_body_pose'] = image_body_pose(sample)
            sample['passed'] = True
            return _json_value(sample)
        except BaseException as exc:
            sample['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            sample['ended'] = _stamp()
            with (run_dir/'samples.jsonl').open('x') as stream: _write_line(stream,sample)

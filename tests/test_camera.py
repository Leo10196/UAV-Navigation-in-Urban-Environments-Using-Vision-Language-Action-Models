"""Offline fixtures only: these tests never construct a simulator connection."""

import copy
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uav_nav.camera import AuditedReadOnlyRPC, READ_ONLY_METHODS, collect_samples, image_body_pose, _settings_rotation, _rotation, _rotation_error_deg
from uav_nav.geometry import matrix_to_quaternion


CONFIG = {
    "vehicle_name": "SimpleFlight", "camera_name": "0", "sample_count": 5,
    "sample_interval_s": 0.5, "image_width": 1280, "image_height": 960,
    "expected_camera_offset_m": [0.5, 0, 0.1], "expected_camera_rotation_deg": [0, 0, 0],
    "translation_tolerance_m": 0.05, "rotation_tolerance_deg": 2,
    "stationary_translation_m": 0.02, "stationary_rotation_deg": 1,
}


def verified_extrinsics(**changes):
    """Explicit synthetic static calibration; not a simulator result."""
    value = dict(protocol='verified_static_camera_extrinsics_v1',
        vehicle_name='SimpleFlight',camera_name='0',offset_body_m=[.5,0.,.1],
        rotation_pitch_roll_yaw_deg=[0.,0.,0.],source_image_timestamp_ns=1,
        static_camera_binding={'passed':True,'status':'verified_static_consistency'})
    value.update(changes)
    return value


def vec(x=0, y=0, z=0):
    return NS(x_val=x, y_val=y, z_val=z)


def yaw_quaternion(degrees=0):
    half = math.radians(degrees) / 2
    return NS(x_val=0, y_val=0, z_val=math.sin(half), w_val=math.cos(half))


def pose(position=None, orientation=None):
    return NS(position=position or vec(), orientation=orientation or yaw_quaternion())


class ImageRequest:
    def __init__(self, camera_name, image_type, pixels_as_float, compress):
        self.camera_name = camera_name
        self.image_type = image_type
        self.pixels_as_float = pixels_as_float
        self.compress = compress


AIRSIM = NS(ImageType=NS(Scene=0), ImageRequest=ImageRequest)
PNG = cv2.imencode(".png", np.full((960, 1280, 3), (30, 80, 100), np.uint8))[1].tobytes()


class FakeClient:
    def __init__(self):
        self.calls = []
        self.images_count = 0
        self.pose_count = 0
        self.body_pose = pose()
        self.camera_pose = pose(vec(0.5, 0, 0.1))
        self.after_pose = None
        self.payload = PNG
        self.width, self.height = 1280, 960
        self.timestamps = [100, 200, 300, 400, 500]
        self.fail_method = None
        self.failure = TimeoutError("fixture RPC timeout")
        self.image_type = 0
        self.returned_camera_name = None
        self.state_timestamp = 123
        self.camera_fov = 90.0
        self.metadata_pose = None

    def _record(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        if name == self.fail_method:
            raise self.failure

    def simGetVehiclePose(self, **kwargs):
        self._record("simGetVehiclePose", (), kwargs)
        self.pose_count += 1
        return self.after_pose if self.pose_count % 2 == 0 and self.after_pose else self.body_pose

    def getMultirotorState(self, **kwargs):
        self._record("getMultirotorState", (), kwargs)
        return NS(timestamp=self.state_timestamp, kinematics_estimated=NS(
            position=self.body_pose.position, orientation=self.body_pose.orientation,
            linear_velocity=vec(), angular_velocity=vec(), linear_acceleration=vec(), angular_acceleration=vec()),
            landed_state=0)

    def simGetCameraInfo(self, camera_name, **kwargs):
        self._record("simGetCameraInfo", (camera_name,), kwargs)
        return NS(pose=self.metadata_pose or self.camera_pose, fov=self.camera_fov)

    def simGetImages(self, requests, **kwargs):
        self._record("simGetImages", (requests,), kwargs)
        response = NS(image_data_uint8=self.payload, image_data_float=[],
                      camera_position=self.camera_pose.position, camera_orientation=self.camera_pose.orientation,
                      time_stamp=np.uint64(self.timestamps[self.images_count]), message="", pixels_as_float=False,
                      compress=True, width=self.width, height=self.height, image_type=self.image_type)
        if self.returned_camera_name is not None:
            response.camera_name = self.returned_camera_name
        self.images_count += 1
        return [response]

    def simGetCollisionInfo(self, **kwargs):
        self._record("simGetCollisionInfo", (), kwargs)
        return NS(has_collided=False, normal=vec(), impact_point=vec(), position=vec(), penetration_depth=0)

    def isApiControlEnabled(self, **kwargs):
        self._record("isApiControlEnabled", (), kwargs)
        return False


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name)
        self.client = FakeClient()
        self.config = copy.deepcopy(CONFIG)
        # Avoid real waiting in fixture tests, while checking requested delays below.
        self.sleep = patch("uav_nav.camera.time.sleep").start()
        self.addCleanup(patch.stopall)

    def collect(self):
        return collect_samples(self.client, AIRSIM, self.run_dir, self.config)

    def samples(self):
        return [json.loads(line) for line in (self.run_dir / "samples.jsonl").read_text().splitlines()]

    def events(self):
        return [json.loads(line) for line in (self.run_dir / "rpc_calls.jsonl").read_text().splitlines()]

    def test_five_successful_samples_use_only_bound_read_only_rpcs(self):
        summary = self.collect()
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["passed_samples"], 5)
        self.assertEqual(len(list((self.run_dir / "frames").glob("*.png"))), 5)
        self.assertEqual(summary["rpc_attempt_count"], 35)
        self.assertEqual(len(self.events()), 70)
        for name, args, kwargs in self.client.calls:
            self.assertIn(name, READ_ONLY_METHODS)
            self.assertEqual(kwargs["vehicle_name"], "SimpleFlight")
            if name in {"simGetImages", "simGetCameraInfo"}:
                self.assertIs(kwargs["external"], False)
            if name == "simGetImages":
                request = args[0][0]
                self.assertEqual(request.camera_name, "0")
                self.assertEqual(request.image_type, 0)
                self.assertFalse(request.pixels_as_float)
                self.assertTrue(request.compress)
        self.assertEqual(self.sleep.call_count, 4)
        for event in self.events():
            self.assertIn("started", event)
            if event["event"] != "attempt":
                self.assertIn("ended", event)
                self.assertGreaterEqual(event["duration_s"], 0)
        raw_logs = (self.run_dir / "rpc_calls.jsonl").read_text()
        self.assertNotIn("image_data_uint8", raw_logs)
        self.assertNotIn("image_data_float", raw_logs)
        self.assertEqual(self.samples()[0]["checks"]["image_request_identity"]["name_verification"],
                         "request_binding_only_server_does_not_return_name")

    def test_empty_image_is_saved_failed_and_not_retried(self):
        self.client.payload = b""
        result = self.collect()
        self.assertFalse(result["passed"])
        self.assertEqual(result["attempted_samples"], 1)
        self.assertFalse(self.samples()[0]["checks"]["nonempty_image"]["passed"])
        self.assertEqual((self.run_dir / "frames/000.png").read_bytes(), b"")

    def test_corrupt_png_is_saved_failed_and_not_retried(self):
        self.client.payload = b"\x89PNG\r\n\x1a\ncorrupt"
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["png_decodable"]["passed"])
        self.assertEqual((self.run_dir / "frames/000.png").read_bytes(), self.client.payload)

    def test_non_png_decodable_image_fails_format(self):
        self.client.payload = cv2.imencode(".jpg", np.zeros((960, 1280, 3), np.uint8))[1].tobytes()
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["png_decodable"]["passed"])

    def test_response_or_decoded_wrong_dimensions_fail(self):
        self.client.width = 640
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["image_dimensions"]["passed"])

    def test_duplicate_image_timestamp_stops_without_replacement(self):
        self.client.timestamps[1] = self.client.timestamps[0]
        result = self.collect()
        self.assertFalse(result["passed"])
        self.assertEqual(result["attempted_samples"], 2)
        self.assertEqual(result["passed_samples"], 1)
        self.assertFalse(self.samples()[1]["checks"]["image_timestamp_increasing"]["passed"])

    def test_rpc_exception_logs_attempt_end_and_partial_sample(self):
        self.client.fail_method = "simGetImages"
        result = self.collect()
        self.assertFalse(result["passed"])
        self.assertEqual(result["attempted_samples"], 1)
        sample = self.samples()[0]
        self.assertIn("pose_before", sample)
        self.assertEqual(sample["error"]["type"], "TimeoutError")
        event = self.events()[-1]
        self.assertEqual(event["event"], "exception")
        self.assertEqual(event["method"], "simGetImages")
        self.assertIn("ended", event)

    def test_keyboard_interrupt_logs_partial_sample_and_propagates(self):
        self.client.fail_method = "simGetImages"
        self.client.failure = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.collect()
        self.assertEqual(self.samples()[0]["error"]["type"], "KeyboardInterrupt")
        self.assertFalse(json.loads((self.run_dir / "sampling_summary.json").read_text())["passed"])

    def test_unstable_body_marks_static_binding_incomplete(self):
        self.client.after_pose = pose(vec(0.03, 0, 0))
        self.assertFalse(self.collect()["passed"])
        binding = self.samples()[0]["checks"]["static_camera_binding"]
        self.assertEqual(binding["status"], "incomplete_body_unstable")

    def test_rotating_body_marks_static_binding_incomplete(self):
        self.client.after_pose = pose(orientation=yaw_quaternion(1.5))
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["stationary_during_image_rpc"]["passed"])

    def test_world_to_body_geometry_nonidentity_and_quaternion_sign(self):
        self.client.body_pose = pose(vec(10, 20, -3), yaw_quaternion(90))
        camera_q = yaw_quaternion(100)
        camera_q.z_val *= -1
        camera_q.w_val *= -1
        self.client.camera_pose = pose(vec(10, 20.5, -2.9), camera_q)
        self.config["expected_camera_rotation_deg"] = [0, 0, 10]
        self.assertTrue(self.collect()["passed"])
        comparisons = self.samples()[0]["checks"]["static_camera_binding"]["comparisons"]
        self.assertLess(comparisons[0]["position_error_m"], 1e-10)
        self.assertLess(comparisons[0]["rotation_error_deg"], 1e-5)

    def test_geometry_offset_and_orientation_mismatch_fail(self):
        self.client.camera_pose = pose(vec(0.6, 0, 0.1), yaw_quaternion(3))
        self.assertFalse(self.collect()["passed"])
        self.assertEqual(self.samples()[0]["checks"]["static_camera_binding"]["status"], "geometry_mismatch")

    def test_camera_info_and_image_metadata_mismatch_fails(self):
        self.client.metadata_pose = pose(vec(0.9, 0, 0.1))
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["camera_metadata_consistency"]["passed"])

    def test_nan_state_is_logged_as_null_and_fails(self):
        self.client.body_pose.position.x_val = float("nan")
        self.assertFalse(self.collect()["passed"])
        sample = self.samples()[0]
        self.assertIsNone(sample["state"]["kinematics_estimated"]["position"]["x_val"])
        self.assertEqual(sample["error"]["type"], "ValueError")

    def test_wrong_server_image_type_fails(self):
        self.client.image_type = 2
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["image_request_identity"]["passed"])

    def test_wrong_server_camera_name_when_present_fails(self):
        self.client.returned_camera_name = "other"
        self.assertFalse(self.collect()["passed"])
        self.assertFalse(self.samples()[0]["checks"]["image_request_identity"]["passed"])

    def test_existing_handshake_rpc_log_is_preserved(self):
        (self.run_dir / "rpc_calls.jsonl").write_text('{"scope":"handshake"}\n')
        self.assertTrue(self.collect()["passed"])
        self.assertEqual(self.events()[0], {"scope": "handshake"})

    def test_existing_output_is_never_overwritten(self):
        (self.run_dir / "samples.jsonl").write_text("keep this")
        with self.assertRaises(FileExistsError):
            self.collect()
        self.assertEqual((self.run_dir / "samples.jsonl").read_text(), "keep this")
        self.assertEqual(self.client.calls, [])

    def test_allowlist_rejects_control_and_unbound_calls_before_client_access(self):
        log = io.StringIO()
        wrapper = AuditedReadOnlyRPC(self.client, log, "SimpleFlight")
        with self.assertRaises(ValueError):
            wrapper.call("armDisarm", True, vehicle_name="SimpleFlight")
        with self.assertRaises(ValueError):
            wrapper.call("simGetVehiclePose")
        with self.assertRaises(ValueError):
            wrapper.call("simGetCameraInfo", "0", vehicle_name="SimpleFlight", external=True)
        self.assertEqual(self.client.calls, [])


class ImageBodyPoseTests(unittest.TestCase):

    def sample(self, body_position, body_rotation, extrinsics=None, *, static=False):
        ext = verified_extrinsics() if extrinsics is None else extrinsics
        camera_rotation = body_rotation @ _settings_rotation(ext['rotation_pitch_roll_yaw_deg'])
        camera_position = np.asarray(body_position)+body_rotation @ np.asarray(ext['offset_body_m'])
        response = {'camera_position':dict(zip(('x_val','y_val','z_val'),camera_position)),
            'camera_orientation':dict(zip(('w_val','x_val','y_val','z_val'),matrix_to_quaternion(camera_rotation))),
            'camera_name':'0','time_stamp':123}
        return {'camera_extrinsics':ext,
            ('image_responses' if static else 'image_response'):([response] if static else response),
            'pose_after':{'position':{'x_val':99.,'y_val':99.,'z_val':99.},
                'orientation':{'w_val':1.,'x_val':0.,'y_val':0.,'z_val':0.}}}

    def test_image_pose_uses_full_inverse_extrinsics_for_static_and_moving(self):
        body_position=np.array([10.,-20.,-6.])
        body_rotation=_settings_rotation([15.,-10.,130.])
        ext=verified_extrinsics(offset_body_m=[.5,.2,-.1],rotation_pitch_roll_yaw_deg=[20.,-7.,25.])
        for static in (False,True):
            with self.subTest(static=static):
                sample=self.sample(body_position,body_rotation,ext,static=static)
                actual=image_body_pose(sample)
                np.testing.assert_allclose(list(actual['position'].values()),body_position,atol=1e-10)
                actual_rotation=_rotation(NS(**actual['orientation']))
                self.assertLess(_rotation_error_deg(body_rotation,actual_rotation),2e-6)
                self.assertEqual(actual['image_timestamp_ns'],123)
                self.assertEqual(sample['pose_after']['position']['x_val'],99.)

    def test_quaternion_sign_and_wrap_near_half_turn(self):
        for yaw in (179.9,-179.9,180.):
            sample=self.sample([1.,2.,-3.],_settings_rotation([0.,0.,yaw]))
            for key in sample['image_response']['camera_orientation']:
                sample['image_response']['camera_orientation'][key]*=-1.
            recovered=image_body_pose(sample)
            np.testing.assert_allclose(list(recovered['position'].values()),[1.,2.,-3.],atol=1e-10)
            self.assertLess(_rotation_error_deg(_settings_rotation([0.,0.,yaw]),
                _rotation(NS(**recovered['orientation']))),2e-6)

    def test_missing_unverified_or_wrong_camera_calibration_is_rejected(self):
        sample=self.sample([0.,0.,0.],np.eye(3))
        for record in (None,{},verified_extrinsics(static_camera_binding={'passed':False}),
                       verified_extrinsics(offset_body_m=[float('nan'),0.,0.])):
            with self.subTest(record=record):
                with self.assertRaises(ValueError):image_body_pose({**sample,'camera_extrinsics':record})
        sample['image_response']['camera_name']='1'
        with self.assertRaisesRegex(ValueError,'camera identity'):image_body_pose(sample)

    def test_later_vehicle_pose_cannot_shift_image_time_position(self):
        sample=self.sample([0.,0.,-6.],np.eye(3))
        sample['pose_after']['position']={'x_val':.08,'y_val':0.,'z_val':-6.}
        self.assertAlmostEqual(image_body_pose(sample)['position']['x_val'],0.)
        self.assertGreater(abs(sample['pose_after']['position']['x_val']-
            image_body_pose(sample)['position']['x_val']),.06)


if __name__ == "__main__":
    unittest.main()

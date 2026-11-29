"""Synthetic pixel fixtures, not model accuracy or simulator evidence."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image
from uav_nav.image_inputs import load_model_frames

class ImageInputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'fixture.png'
        self.rgb=np.array([[[17,85,210],[255,0,0],[0,255,0]],
                           [[0,0,255],[52,63,74],[0,0,0]]],dtype=np.uint8)
        Image.fromarray(self.rgb).save(self.path)
        self.original=self.path.read_bytes()
    def test_default_is_true_rgb_and_source_file_unchanged(self):
        frames,records=load_model_frames([self.path])
        np.testing.assert_array_equal(np.asarray(frames[0]),self.rgb)
        self.assertEqual(records[0]['channel_order'],'rgb')
        self.assertEqual(self.path.read_bytes(),self.original)
        self.assertEqual(records[0]['file_sha256'],hashlib.sha256(self.original).hexdigest())
    def test_bgr_as_rgb_matches_opencv_without_spatial_change(self):
        frames,records=load_model_frames([self.path],'bgr_as_rgb')
        np.testing.assert_array_equal(np.asarray(frames[0]),cv2.imread(str(self.path),cv2.IMREAD_COLOR))
        self.assertEqual(np.asarray(frames[0])[0,0].tolist(),[210,85,17])
        self.assertEqual(frames[0].mode,'RGB')
        self.assertEqual(records[0]['shape'],[2,3,3])
        self.assertEqual(self.path.read_bytes(),self.original)
    def test_fingerprints_distinguish_channel_policy_but_not_source(self):
        _,rgb=load_model_frames([self.path],'rgb')
        _,bgr=load_model_frames([self.path],'bgr_as_rgb')
        self.assertEqual(rgb[0]['file_sha256'],bgr[0]['file_sha256'])
        self.assertNotEqual(rgb[0]['input_uint8_sha256'],bgr[0]['input_uint8_sha256'])
    def test_invalid_channel_policy_rejected_before_reading(self):
        with self.assertRaises(ValueError):load_model_frames(['/not/a/file'],'auto')
    def test_history_frame_order_is_preserved(self):
        other=Path(self.temp.name)/'other.png'
        Image.fromarray(self.rgb[::-1].copy()).save(other)
        _,records=load_model_frames([self.path,self.path,other],'bgr_as_rgb')
        self.assertEqual([x['path'] for x in records],[str(self.path),str(self.path),str(other)])
        self.assertEqual(records[0]['input_uint8_sha256'],records[1]['input_uint8_sha256'])
        self.assertNotEqual(records[1]['input_uint8_sha256'],records[2]['input_uint8_sha256'])

if __name__=='__main__':unittest.main()

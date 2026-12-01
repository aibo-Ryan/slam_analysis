"""Geometry, point-cloud layout and invalid-input checks for the validation tab."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from surround_validation import Calibration, cloud_points, matrix4


class ValidationGeometryTests(unittest.TestCase):
    def config(self, directory, model='rational_polynomial'):
        frames = {'label_flu': {'T_frame_from_label': np.eye(4).tolist()}}
        cameras = {}
        for i in range(4):
            T = np.eye(4)
            T[0, 3] = -.1*i
            frames['cam%d' % i] = {'T_frame_from_label': T.tolist()}
            cameras['cam%d' % i] = dict(K=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                D=([-.08, .01, -.002, .001] if model == 'equidistant' else [-.1, .01, 0, 0, 0, .01, 0, 0]),
                distortion_model=model, image_size=[640, 480])
        path = Path(directory)/'calibration.json'
        path.write_text(json.dumps(dict(cameras=cameras, frames=frames)))
        return path

    def test_transform_direction_and_behind_camera_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            c = Calibration(self.config(directory))
            p = np.array([[0, 0, 2.], [0, 0, -2.]])
            uv, valid = c.project(p, 'cam0', 'cam1')
            self.assertLess(uv[0, 0], 320)
            self.assertTrue(valid[0])
            self.assertFalse(valid[1])
            self.assertTrue(np.isnan(uv[1]).all())
            np.testing.assert_allclose(c.transform('cam0', 'cam1')@c.transform('cam1', 'cam0'), np.eye(4))

    def test_pnp_with_both_camera_models_preserves_input_calibration(self):
        for model in ['rational_polynomial', 'equidistant']:
            with tempfile.TemporaryDirectory() as directory:
                path = self.config(directory, model)
                before = path.read_bytes()
                c = Calibration(path)
                obj = np.c_[np.indices((6, 5))[::-1].reshape(2, -1).T*.1, np.zeros(30)]
                R = cv2.Rodrigues(np.array([.1, -.15, .03]))[0]
                t = np.array([-.2, -.25, 1.6])
                uv = c.project_camera(obj@R.T+t, 'cam3')[0]
                estimated, rms = c.pnp(obj, uv, 'cam3')
                self.assertLess(rms, 1e-5)
                np.testing.assert_allclose(estimated[:3, 3], t, atol=1e-6)
                self.assertEqual(before, path.read_bytes())

    def test_reflection_and_inconsistent_inverse_are_rejected(self):
        T = np.eye(4)
        T[0, 0] = -1
        with self.assertRaises(ValueError):
            matrix4(T)
        with tempfile.TemporaryDirectory() as directory:
            path = self.config(directory)
            data = json.loads(path.read_text())
            data['frames']['cam1']['T_label_from_frame'] = np.eye(4).tolist()
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                Calibration(path)

    def test_compact_base_link_schema_is_equivalent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.config(directory)
            original = Calibration(path)
            data = json.loads(path.read_text())
            for entry in data['frames'].values():
                entry['T_frame_from_base_link'] = entry.pop('T_frame_from_label')
                entry['T_base_link_from_frame'] = np.linalg.inv(np.array(entry['T_frame_from_base_link'])).tolist()
            path.write_text(json.dumps(data))
            compact = Calibration(path)
            for a in original.frames:
                for b in original.frames:
                    np.testing.assert_allclose(compact.transform(a,b),original.transform(a,b))

    def test_organized_big_endian_cloud_row_padding(self):
        dt = np.dtype({'names':['x','y','z'], 'formats':['>f4']*3,
                       'offsets':[0,4,8], 'itemsize':16})
        raw = bytearray(80)
        values = np.ndarray((2,2),dtype=dt,buffer=raw,strides=(40,16))
        expected = np.arange(12,dtype=float).reshape(4,3)
        for i,k in enumerate(['x','y','z']):
            values[k] = expected[:,i].reshape(2,2)
        msg = SimpleNamespace(fields=[SimpleNamespace(name=k,datatype=7,offset=i*4) for i,k in enumerate(['x','y','z'])],
            is_bigendian=True,height=2,width=2,row_step=40,point_step=16,data=raw)
        np.testing.assert_allclose(cloud_points(msg),expected)


if __name__ == '__main__':
    unittest.main()

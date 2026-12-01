"""Frame direction, dataset leakage, model applicability and export regression tests."""
import json
import os
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from scipy.spatial.transform import Rotation

from multi_sensor.core import (CONVENTION, new_project, load_project, write, read,
    matrix, resolve_graph, audit, add_edge, import_calibration, import_ring,
    register_data, export_bundle, super_lio_config, digest)


def pose(angles, translation):
    T = np.eye(4); T[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix(); T[:3, 3] = translation
    return T


class MultiSensorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.path = new_project(self.directory/'dog', 'dog_test')

    def tearDown(self):
        self.temp.cleanup()

    def complete(self):
        p = load_project(self.path)
        p['base'].update(definition='measured rigid chassis datum', reference_posture='normal standing')
        p['imu_calibration'].update(method='li_init', translation_source='unrestricted motion estimate')
        for i, (n, s) in enumerate(p['sensors'].items()):
            s['serial'] = 'test-'+n
            if s['kind'] == 'camera':
                s.update(K=[[400., 0, 320], [0, 401., 240], [0, 0, 1]], D=[0.]*4,
                         camera_model='equidistant', image_size=[640, 480])
            T = pose([.02*i, -.03*i, .1*i], [.07*i, -.04*i, .01*i])
            p['edges'].append({'id': 'base:'+n, 'target': 'base', 'source': n, 'units': 'm',
                               'T_target_source': T.tolist(), 'method': 'synthetic'})
        write(self.path, p)
        return p

    def test_new_robot_has_no_old_extrinsics_or_intrinsics(self):
        p = load_project(self.path)
        self.assertEqual(len(p['sensors']), 9)
        self.assertEqual(p['edges'], [])
        self.assertIsNone(p['sensors']['cam0']['K'])
        self.assertFalse(audit(self.path)['ready_for_release'])
        with self.assertRaises(ValueError):
            new_project(self.path.parent, 'another_dog')

    def test_chain_composes_and_inverts_nontrivial_rotations(self):
        p = load_project(self.path)
        A = pose([.2, -.3, .5], [.4, -.2, .1]); B = pose([-.1, .2, .4], [-.3, .1, .2])
        p['edges'] = [dict(id='a', target='base', source='front_lidar', T_target_source=A.tolist()),
                      dict(id='b', target='cam0', source='front_lidar', T_target_source=B.tolist())]
        poses, _ = resolve_graph(p)
        np.testing.assert_allclose(poses['cam0'], A@np.linalg.inv(B), atol=1e-12)

    def test_scaling_reflection_and_millimeters_are_rejected(self):
        T = np.eye(4); T[0, 0] = -1
        with self.assertRaises(ValueError): matrix(T)
        T[0, 0] = 1.01
        with self.assertRaises(ValueError): matrix(T)
        p = self.complete(); p['edges'][0]['units'] = 'mm'; write(self.path, p)
        self.assertTrue(any('单位' in e for e in audit(self.path)['errors']))

    def test_conflicting_loop_is_not_silently_selected(self):
        p = self.complete()
        p['edges'].append(dict(id='wrong', target='front_lidar', source='cam0',
                               T_target_source=np.eye(4).tolist()))
        write(self.path, p)
        self.assertTrue(any('闭环' in e for e in audit(self.path)['errors']))

    def test_static_height_cannot_be_used_for_walking_without_applicability(self):
        p = self.complete()
        p['imu_calibration'].update(method='gril_fixed_height', height_prior={
            'value_m': .565, 'independent_measurement': True, 'applicable_to_motion': False})
        write(self.path, p)
        self.assertTrue(any('恒高' in e for e in audit(self.path)['errors']))

    def test_renaming_bag_cannot_leak_calibration_into_validation(self):
        a, b = self.directory/'a.bag', self.directory/'renamed.bag'
        a.write_bytes(b'same recording'); shutil.copy2(a, b)
        register_data(self.path, a, 'calibration')
        with self.assertRaisesRegex(ValueError, '同一内容'):
            register_data(self.path, b, 'validation')

    def test_robot_id_and_base_equivalence_are_explicit(self):
        p = self.complete()
        out = self.directory/'bundle'
        export_bundle(self.path, out)
        other = new_project(self.directory/'other', 'another_dog')
        with self.assertRaisesRegex(ValueError, '设备ID'):
            import_calibration(other, out/'calibration.yaml', 'another_dog', True)
        c = read(out/'calibration.yaml'); c['base_frame'] = 'different_base'
        source = self.directory/'source.yaml'; write(source, c)
        with self.assertRaisesRegex(ValueError, '基座名称'):
            import_calibration(self.path, source, 'dog_test')

    def test_fused_and_raw_superlio_extrinsics_follow_actual_input_coordinates(self):
        p = self.complete(); poses, _ = resolve_graph(p)
        for mode in ['fused_base', 'front_lidar', 'rear_lidar']:
            c = super_lio_config(p, poses, mode)['lio']
            e = c['extrinsic']['lidar_imu']; T = np.eye(4)
            T[:3, :3] = np.asarray(e[3:]).reshape(3, 3, order='F'); T[:3, 3] = e[:3]
            expected = np.linalg.inv(poses['imu'])@(np.eye(4) if mode == 'fused_base' else poses[mode])
            np.testing.assert_allclose(T, expected, atol=1e-12)
            q = c['extrinsic']['odom_robo']; R = Rotation.from_euler('xyz', q[3:], degrees=True).as_matrix().T
            np.testing.assert_allclose(R, poses['imu'][:3, :3].T, atol=1e-12)
            np.testing.assert_allclose(-R@q[:3], np.linalg.inv(poses['imu'])[:3, 3], atol=1e-12)

    def test_export_all_81_pairs_and_9_tf_matrices(self):
        p = self.complete(); out = self.directory/'export'
        result = export_bundle(self.path, out)
        self.assertEqual(result['pairs'], 81); self.assertFalse(result['ready_for_release'])
        c = read(out/'calibration.yaml'); pairs = read(out/'all_pairwise_extrinsics.json')
        poses = {n: np.asarray(s['T_base_sensor']) for n, s in c['sensors'].items()}
        for a, A in poses.items():
            for b, B in poses.items():
                np.testing.assert_allclose(pairs[a+'<-'+b], np.linalg.inv(A)@B, atol=1e-12)
        nodes = ET.parse(out/'sensor_static_tf.launch').getroot().findall('node')
        self.assertEqual(len(nodes), 9)
        by_frame = {s['frame_id']: np.asarray(s['T_base_sensor']) for s in c['sensors'].values()}
        for node in nodes:
            args = node.attrib['args'].split(); v = np.array([float(x) for x in args[:7]])
            T = np.eye(4); T[:3, :3] = Rotation.from_quat(v[3:]).as_matrix(); T[:3, 3] = v[:3]
            np.testing.assert_allclose(T, by_frame[args[-1]], atol=1e-12)
            self.assertEqual(args[-2], 'wuba_base')
        with self.assertRaises(ValueError): export_bundle(self.path, out)

    def test_incomplete_export_never_leaves_a_partial_delivery(self):
        out = self.directory/'failed'
        with self.assertRaises(ValueError): export_bundle(self.path, out)
        self.assertFalse(out.exists())
        self.complete()
        with patch('multi_sensor.core.os.rename', side_effect=OSError('simulated failure')):
            with self.assertRaises(OSError): export_bundle(self.path, out)
        self.assertFalse(out.exists())
        self.assertFalse(list(self.directory.glob('.calib-*')))

    def test_only_documented_heldout_validation_can_pass_release_checks(self):
        p = self.complete()
        for role in ['calibration', 'validation']:
            f = self.directory/(role+'.bag'); f.write_text(role); register_data(self.path, f, role)
        report = self.directory/'validation.json'; report.write_text('{"heldout": true}')
        p = load_project(self.path)
        p['validation'].update(status='passed', report=str(report), report_sha256=digest(report),
            rotation_repeatability_deg=.2, translation_repeatability_m=.005)
        write(self.path, p)
        self.assertFalse(audit(self.path, False)['ready_for_release'])
        self.assertTrue(audit(self.path, True)['ready_for_release'])
        report.write_text('changed')
        self.assertFalse(audit(self.path, True)['ready_for_release'])

    def test_ring_import_does_not_invent_a_base_anchor(self):
        c = {'label_frame': {'name': 'cam0'}, 'frames': {}, 'cameras': {}}
        for i in range(4):
            name = 'cam%d'%i; T = pose([0, 0, .5*i], [.1*i, 0, 0])
            c['frames'][name] = {'T_label_from_frame': T.tolist(), 'T_frame_from_label': np.linalg.inv(T).tolist()}
            c['cameras'][name] = dict(K=np.eye(3).tolist(), D=[0.]*4,
                distortion_model='equidistant', image_width=640, image_height=480)
        f = self.directory/'ring.yaml'; write(f, c)
        import_ring(self.path, f, 'dog_test')
        p = load_project(self.path); poses, _ = resolve_graph(p)
        self.assertEqual(len(p['edges']), 3)
        self.assertEqual(set(poses), {'base'})

    def test_export_opens_in_existing_tf_and_independent_camera_validator(self):
        self.complete(); out = self.directory/'export'; export_bundle(self.path, out)
        c = read(out/'calibration.yaml')
        from sensor_tf_viewer import load_sensor_calibration
        from surround_validation import Calibration
        tf = load_sensor_calibration(out/'calibration.yaml')
        self.assertEqual(tf['label'], 'wuba_base'); self.assertEqual(len(tf['frames']), 10)
        v = Calibration(out/'calibration.yaml')
        self.assertEqual(len(v.cameras), 6)
        np.testing.assert_allclose(v.transform('cam0', 'cam3'),
            v.transform(c['sensors']['cam0']['frame_id'], c['sensors']['cam3']['frame_id']), atol=1e-12)

    def test_tf_viewer_also_reads_compact_sensors_schema(self):
        self.complete(); out = self.directory/'export'; export_bundle(self.path, out)
        c = read(out/'calibration.yaml'); c.pop('frames'); c.pop('cameras'); c.pop('label_frame')
        compact = self.directory/'compact.yaml'; write(compact, c)
        from sensor_tf_viewer import load_sensor_calibration
        tf = load_sensor_calibration(compact)
        self.assertEqual(len(tf['frames']), 10)
        self.assertEqual(tf['label'], 'wuba_base')

    def test_fused_point_time_backwards_is_reported(self):
        try:
            import rosbag
            import rospy
            from sensor_msgs.msg import PointCloud2, PointField
            from std_msgs.msg import Header
        except ImportError:
            self.skipTest('ROS1 unavailable; core geometry tests do not require ROS')
        from multi_sensor.bag_audit import inspect_bag
        dtype = np.dtype({'names':['x','y','z','timestamp'], 'formats':['<f4','<f4','<f4','<f8'],
                          'offsets':[0,4,8,12], 'itemsize':20})
        d = np.zeros(3, dtype=dtype); d['timestamp'] = [10.1,10.0,10.05]
        msg = PointCloud2(header=Header(stamp=rospy.Time.from_sec(10), frame_id='wuba_base'),
            height=1, width=3, is_bigendian=False, point_step=20, row_step=60, data=d.tobytes(),
            fields=[PointField('x',0,7,1),PointField('y',4,7,1),PointField('z',8,7,1),PointField('timestamp',12,8,1)])
        bag = self.directory/'fused.bag'
        with rosbag.Bag(str(bag), 'w') as b: b.write('/robot/lidar',msg,rospy.Time.from_sec(10.2))
        report = self.directory/'bag_report.json'
        inspect_bag(self.path,bag,report,samples=2)
        result = read(report)
        self.assertTrue(any('乱序' in w for w in result['warnings']))
        sample = result['topics']['/robot/lidar']['samples'][0]
        self.assertEqual(sample['point_times_backwards'],1)
        self.assertAlmostEqual(sample['last_point_before_max_s'],.05)


if __name__ == '__main__':
    unittest.main()

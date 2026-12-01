"""Numerical and failure-path checks for the ring calibration workflow."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import tempfile
import unittest
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from intrinsic_calib.camera_intrinsics import BoardSpec
from ring_calibration import (
    CalibrationCancelled, PAIRS, RingCalibration, RingCalibrationConfig,
    atomic_write, consensus, match_timestamps, pose_matrix, project_points,
    read_intrinsics, solve_board, transform_error,
)


class TimestampTests(unittest.TestCase):
    def test_dropped_frames_are_not_paired_by_index(self):
        result = match_timestamps([100, 200, 300, 400, 500], [102, 298, 401, 900], 5)
        self.assertEqual(result, [(0, 0, 2), (2, 1, 2), (3, 2, 1)])

    def test_one_to_one_uses_nearest_candidate(self):
        self.assertEqual(match_timestamps([100, 104], [103], 5), [(1, 0, 1)])
        for source in ([0, 100], [100, 100], [200, 100], []):
            with self.assertRaises(ValueError):
                match_timestamps(source, [100, 200], 5)


class AtomicOutputTests(unittest.TestCase):
    def test_cancel_and_io_failure_preserve_previous_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'extrinsics.yaml'
            path.write_text('previous calibration')
            def cancel():
                raise CalibrationCancelled()
            with self.assertRaises(CalibrationCancelled):
                atomic_write(path, 'partial calibration', cancel)
            self.assertEqual(path.read_text(), 'previous calibration')
            with patch('ring_calibration.os.replace', side_effect=OSError('disk failure')):
                with self.assertRaises(OSError):
                    atomic_write(path, 'new calibration')
            self.assertEqual(path.read_text(), 'previous calibration')
            self.assertEqual(list(Path(directory).iterdir()), [path])
            atomic_write(path, 'complete calibration')
            self.assertEqual(path.read_text(), 'complete calibration')


class GeometryTests(unittest.TestCase):
    @staticmethod
    def camera(model='rational_polynomial'):
        return dict(K=np.array([[510., 0, 320], [0, 505., 240], [0, 0, 1]]),
                    D=(np.array([-.08, .015, .001, -.002]) if model == 'equidistant' else
                       np.array([-.12, .03, .001, -.001, -.005, .01, -.003, .001])),
                    distortion_model=model, image_width=640, image_height=480)

    def test_model_specific_pnp_recovers_known_pose(self):
        obj = BoardSpec(cols=6, rows=5, square_mm=40).object_points().astype(float)
        expected = pose_matrix([.1, -.2, .03, -.1, -.08, 1.1])
        for model in ('rational_polynomial', 'equidistant'):
            camera = self.camera(model)
            actual, rms = solve_board(obj, project_points(obj, expected, camera), camera)
            translation, angle = transform_error(actual, expected)
            self.assertLess(translation, 1e-6)
            self.assertLess(angle, 1e-4)
            self.assertLess(rms, 1e-5)

    def test_consensus_counts_frames_and_resolves_reversed_corners(self):
        good = pose_matrix([.02, .03, -.01, .2, .01, .03])
        frames = []
        for i in range(24):
            bad = pose_matrix([.8, -.5, .7, 1 + .3 * i, 1, .5])
            other = good if i < 20 else pose_matrix([.9, .3, .7, -1 - .3 * i, 1, .5])
            frames.append(dict(relative_candidates=[other, bad] if i % 2 else [bad, other],
                               raw_target_uv=np.array([[i, 0.], [i, 1.]]), stamp_ns=i + 1))
        expected, retained = consensus(frames)
        self.assertEqual(len(retained), 20)
        self.assertEqual(len({ob['stamp_ns'] for ob in retained}), 20)
        self.assertTrue(all('orientation_reversed' in ob for ob in retained))
        self.assertLess(transform_error(expected, good)[0], 1e-8)

    def test_joint_optimization_recovers_mixed_model_ring_and_holdout_error(self):
        rng = np.random.RandomState(31)
        config = RingCalibrationConfig([], '', '', '', board=BoardSpec(cols=6, rows=5, square_mm=40))
        pipeline = RingCalibration(config)
        pipeline.obj = config.board.object_points().astype(float)
        pipeline.cameras = {i: self.camera('equidistant' if i % 2 else 'rational_polynomial') for i in range(4)}
        truth = [np.eye(4), pose_matrix([.03, .08, .02, -.2, 0, .02]),
                 pose_matrix([.02, -.03, .08, -.2, -.15, .01]),
                 pose_matrix([-.04, .04, -.02, 0, -.15, .01])]
        groups = []
        for a, b in PAIRS:
            observations = []
            for j in range(20):
                board = pose_matrix([.12 * np.sin(j), .18 * np.cos(j), .02 * j,
                                     -.1 + .01 * np.sin(j), -.08 + .02 * np.cos(j), 1.1 + .02 * j])
                source = project_points(pipeline.obj, truth[a] @ board, pipeline.cameras[a])
                target = project_points(pipeline.obj, truth[b] @ board, pipeline.cameras[b])
                source += rng.normal(0, .05, source.shape)
                target += rng.normal(0, .05, target.shape)
                if j % 2:
                    target = target[::-1].copy()
                observations.append(dict(source_uv=source, target_uv=target, stamp_ns=j + 1))
            group = pipeline.prepare_pair(dict(source=a, target=b, bag='synthetic'), observations,
                                          dict(synchronized_pairs=20))
            train_ids = {ob['observation_id'] for ob in group['training']}
            validation_ids = {ob['observation_id'] for ob in group['validation']}
            self.assertFalse(train_ids & validation_ids)
            self.assertGreaterEqual(len(validation_ids), 3)
            groups.append(group)
        initial = [np.eye(4)] + [pose_matrix(np.r_[rng.normal(0, .005, 3), rng.normal(0, .005, 3)]) @ T for T in truth[1:]]
        training = [ob for group in groups for ob in group['training']]
        C, _, rms, _ = pipeline.optimize(initial, training)
        self.assertLess(float(np.max(rms)), .1)
        for i in range(1, 4):
            translation, angle = transform_error(C[i], truth[i])
            self.assertLess(translation, .003)
            self.assertLess(angle, .15)
        for group in groups:
            metrics, _ = pipeline.validate_pair(group, C)
            self.assertLess(metrics['rmse_px'], .2)
        # Validation corners are scored, never jointly fitted with the rig.
        heldout = groups[0]['validation'][0]
        heldout['raw_target_uv'] = heldout['raw_target_uv'] + [20, 0]
        metrics, _ = pipeline.validate_pair(groups[0], C)
        self.assertGreater(metrics['rmse_px'], 5)

    def test_intrinsics_without_image_dimensions_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cam0.yaml'
            path.write_text('fx: 500\nfy: 500\ncx: 320\ncy: 240\n')
            with self.assertRaisesRegex(ValueError, '图像尺寸'):
                read_intrinsics(path)


class InputAndCacheTests(unittest.TestCase):
    def setUp(self):
        import yaml
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        cameras = self.root / 'intrinsics'
        cameras.mkdir()
        for i in range(4):
            camera = GeometryTests.camera()
            data = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in camera.items()}
            (cameras / ('cam%d.yaml' % i)).write_text(yaml.safe_dump(data))
        captures = []
        for i, (a, b) in enumerate(PAIRS):
            bag = self.root / ('arbitrary_capture_%d.bag' % i)
            bag.write_bytes(b'fixture')
            captures.append(dict(source=a, target=b, bag=str(bag)))
        self.config = RingCalibrationConfig(captures, str(cameras), str(self.root / 'cache'), str(self.root / 'output.yaml'))

    def test_cache_key_changes_with_board_intrinsics_and_bag(self):
        first = RingCalibration(self.config)
        first.validate()
        same = RingCalibration(self.config)
        same.validate()
        self.assertEqual(first.cache, same.cache)
        self.config.board.cols += 1
        changed_board = RingCalibration(self.config)
        changed_board.validate()
        self.assertNotEqual(first.cache, changed_board.cache)
        self.config.board.cols -= 1
        p = Path(self.config.intrinsics_dir) / 'cam0.yaml'
        p.write_text(p.read_text() + '\ncalibration_revision: 2\n')
        changed_camera = RingCalibration(self.config)
        changed_camera.validate()
        self.assertNotEqual(first.cache, changed_camera.cache)
        Path(self.config.captures[0]['bag']).write_bytes(b'different recording')
        changed_bag = RingCalibration(self.config)
        changed_bag.validate()
        self.assertNotEqual(changed_camera.cache, changed_bag.cache)

    def test_missing_capture_fails_without_overwriting_output(self):
        output = Path(self.config.output_path)
        output.write_text('previous')
        Path(self.config.captures[1]['bag']).unlink()
        with self.assertRaisesRegex(ValueError, 'cam1→cam2'):
            RingCalibration(self.config).run()
        self.assertEqual(output.read_text(), 'previous')

    def test_mismatched_image_dimensions_fail_before_corner_detection(self):
        pipeline = RingCalibration(self.config)
        pipeline.validate()
        topics = self.config.topics[:2]
        messages = []
        for index in range(16):
            msg = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda index=index: 1000000000 + index * 2000000000)))
            messages.extend((topic, msg, None) for topic in topics)
        class FakeBag:
            def __init__(self, path):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def get_type_and_topic_info(self):
                return SimpleNamespace(topics=dict.fromkeys(topics))
            def read_messages(self, topics):
                return iter(messages)
        with patch.dict(sys.modules, {'rosbag': SimpleNamespace(Bag=FakeBag)}):
            with patch('ring_calibration.decode_image', return_value=np.zeros((10, 20, 3), np.uint8)):
                with patch('ring_calibration.detect_corners_ex') as detector:
                    with self.assertRaisesRegex(ValueError, '内参为 640×480'):
                        pipeline.extract_pair(self.config.captures[0], 0)
                    detector.assert_not_called()
        self.assertFalse(Path(self.config.output_path).exists())

    def test_wrong_board_detections_cannot_produce_a_calibration(self):
        pipeline = RingCalibration(self.config)
        pipeline.validate()
        observations = [dict(source_uv=None, target_uv=None) for _ in range(20)]
        with self.assertRaisesRegex(ValueError, '棋盘规格'):
            pipeline.prepare_pair(self.config.captures[0], observations, dict(synchronized_pairs=20))


class UiBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtCore import QSettings
        from PyQt5.QtWidgets import QApplication
        cls.settings_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.settings_dir.cleanup)
        QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, cls.settings_dir.name)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, cls.settings_dir.name)
        cls.app = QApplication.instance() or QApplication([])

    def test_partial_new_dataset_does_not_keep_previous_pair_bindings(self):
        from surround_camera_calib import RIG_CAPTURE_PAIRS, SurroundCameraPanel
        panel = SurroundCameraPanel()
        self.addCleanup(panel.close)
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / 'first'
            second = Path(directory) / 'second'
            first.mkdir()
            second.mkdir()
            for stem, _, _ in RIG_CAPTURE_PAIRS:
                (first / (stem + '.bag')).touch()
            selected = RIG_CAPTURE_PAIRS[0][0] + '.bag'
            panel._set_bags([str(first / selected)])
            self.assertTrue(all(edit.text() for edit in panel.bag_edits))
            (second / selected).touch()
            panel._set_bags([str(second / selected)])
            self.assertEqual(panel.bag_edits[0].text(), str(second / selected))
            self.assertTrue(all(not edit.text() for edit in panel.bag_edits[1:]))
            for i, edit in enumerate(panel.bag_edits):
                edit.setText(str(second / ('renamed_%d.bag' % i)))
            panel.ed_output.setText(directory)
            config = panel._make_config()
            self.assertEqual([(c['source'], c['target']) for c in config.captures], list(PAIRS))
            self.assertTrue(all(Path(c['bag']).stem.startswith('renamed_') for c in config.captures))


class WorkerTests(unittest.TestCase):
    def test_cancel_never_emits_success(self):
        from PyQt5.QtCore import QCoreApplication
        from surround_camera_calib import RingCalibrationWorker
        app = QCoreApplication.instance() or QCoreApplication([])
        worker = RingCalibrationWorker(RingCalibrationConfig([], '', '', ''))
        results, cancellations = [], []
        worker.sig_done.connect(results.append)
        worker.sig_cancelled.connect(lambda: cancellations.append(True))
        worker.cancel()
        worker.run()
        self.assertEqual(results, [])
        self.assertEqual(cancellations, [True])


if __name__ == '__main__':
    unittest.main()

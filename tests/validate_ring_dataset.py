#!/usr/bin/env python3
"""Exercise the real one-click UI worker, cache reuse, TF overlay and cancellation.

python3 tests/validate_ring_dataset.py --bag-dir DIR --intrinsics-dir DIR \
    --output-dir DIR [--fixed-tf calibration.yaml]
"""
import argparse
import copy
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import yaml
from PyQt5.QtCore import QEventLoop, QSettings, QTimer
from PyQt5.QtWidgets import QApplication

from ring_calibration import RingCalibration
from sensor_tf_viewer import SensorTfPanel, load_sensor_calibration, relative_transform
from surround_camera_calib import RIG_CAPTURE_PAIRS, SurroundCameraPanel


def wait_for_worker(app, panel):
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if panel.worker is None else None)
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(loop.quit)
    poll.start(25)
    timeout.start(1200000)
    loop.exec_()
    if panel.worker is not None:
        panel.shutdown()
        raise AssertionError('calibration timed out')
    app.processEvents()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag-dir', required=True, type=Path)
    parser.add_argument('--intrinsics-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--fixed-tf', type=Path)
    args = parser.parse_args()
    bags = [args.bag_dir / (stem + '.bag') for stem, _, _ in RIG_CAPTURE_PAIRS]
    if not all(p.is_file() for p in bags):
        parser.error('bag directory must contain the four ring calibration captures')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir.resolve() / 'surround_extrinsics.yaml'
    with tempfile.TemporaryDirectory() as settings_dir:
        QSettings.setDefaultFormat(QSettings.IniFormat)
        QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, settings_dir)
        # QSettings(organization, application) still uses NativeFormat even
        # after setDefaultFormat on Qt5; redirect both formats for isolation.
        QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, settings_dir)
        settings = QSettings('wuba', 'analysis_ui')
        assert Path(settings.fileName()).parent.parent == Path(settings_dir)
        settings.setValue('surround/bags', [str(bags[-1])])
        settings.setValue('surround/intrinsics_dir', str(args.intrinsics_dir.resolve()))
        settings.setValue('surround/output', str(args.output_dir.resolve()))
        settings.setValue('surround/result_path', str(output))
        settings.setValue('surround/interval', 2)
        app = QApplication.instance() or QApplication([])
        panel, viewer = SurroundCameraPanel(), SensorTfPanel()
        try:
            assert all(Path(edit.text()).resolve() == bag.resolve() for edit, bag in zip(panel.bag_edits, bags))
            completed = []
            panel.sig_calibration_saved.connect(viewer.load_ring_extrinsics)
            panel.sig_calibration_saved.connect(completed.append)
            panel._start()
            assert not panel.inputs.isEnabled() and panel.btn_cancel.isEnabled()
            panel.worker.sig_log.connect(print)
            wait_for_worker(app, panel)
            assert completed == [str(output)], panel.console.toPlainText()
            assert panel.rig_table.rowCount() == 4 and panel.btn_preview.isEnabled()
            assert panel.inputs.isEnabled() and panel.btn_start.isEnabled()
            assert '等待固定 TF' in viewer.lbl_status.text()
            data = yaml.safe_load(output.read_text())
            ring = load_sensor_calibration(output)
            if args.fixed_tf:
                viewer.load_file(str(args.fixed_tf), show_error=False)
                base = load_sensor_calibration(args.fixed_tf)
                assert viewer.calibration['label'] == base['label']
                for name, transform in ring['frames'].items():
                    np.testing.assert_allclose(viewer.calibration['frames'][name], base['frames']['cam0'] @ transform)
                for source in ring['frames']:
                    for target in ring['frames']:
                        np.testing.assert_allclose(relative_transform(viewer.calibration['frames'], target, source),
                                                   relative_transform(ring['frames'], target, source), atol=1e-10)
            # Explicit pair bindings work even when the original bag names change.
            renamed = copy.deepcopy(panel._make_config())
            for index, capture in enumerate(renamed.captures):
                alias = Path(settings_dir) / ('custom_capture_%d.bag' % index)
                alias.symlink_to(Path(capture['bag']).resolve())
                capture['bag'] = str(alias)
            probe = RingCalibration(renamed)
            probe.validate()
            for index, capture in enumerate(renamed.captures):
                observations, _ = probe.extract_pair(capture, index)
                assert len(observations) >= 15
            assert probe.cache_hits == 4
            panel.resize(1280, 900)
            panel.show()
            app.processEvents()
            panel.grab().save(str(args.output_dir / 'tab9.png'))
            # Cancel a live second run; neither the YAML nor success signal changes.
            previous = output.read_bytes()
            panel._start()
            panel._cancel()
            wait_for_worker(app, panel)
            assert output.read_bytes() == previous
            assert completed == [str(output)]
            assert panel.status.text() == '已取消'
            assert panel.inputs.isEnabled() and panel.btn_start.isEnabled()
            for key, pair in data['ring_camera_extrinsics']['estimated_pairs'].items():
                print(key, 'training', pair['training_frames'], 'validation', pair['validation'])
            print('PASS: one-click worker, four-group restore, renamed bags/cache hits, previews, deferred TF overlay, directed transforms and cancellation')
        finally:
            panel.shutdown()
            panel.close()
            viewer.close()


if __name__ == '__main__':
    main()

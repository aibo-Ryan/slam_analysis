"""Real Qt interactions and CLI subprocesses; no fabricated successful solver."""
import copy
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')

import yaml
from PyQt5.QtCore import QProcess, QSettings, Qt, QTimer
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QApplication, QComboBox, QDialogButtonBox, QFileDialog, QPushButton

from multi_sensor.workflow import schema
from multi_sensor.workflow.common import write
from multi_sensor.workflow.export import write_config
from multi_sensor_workflow_inputs import BodyRoiDialog
from multi_sensor_workflow_panel import WorkflowPanel


class WorkflowUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.path = self.directory/'project.yaml'
        self.panel = WorkflowPanel(autoload=False)
        self.panel.settings = QSettings(str(self.directory/'settings.ini'), QSettings.IniFormat)
        self.panel.resize(1250,850)
        self.panel.show()
        QTest.qWait(5)

    def tearDown(self):
        self.panel.shutdown()
        self.panel.close()
        self.panel.deleteLater()
        self.app.processEvents()
        self.temp.cleanup()

    def profile(self):
        """A real one-lidar ROS bag, sufficient for input metadata preflight."""
        import rosbag
        import rospy
        from sensor_msgs.msg import PointCloud2, PointField
        bag_path = self.directory/'tiny.bag'
        cloud = PointCloud2()
        cloud.header.frame_id = 'native_cloud'
        cloud.height,cloud.width = 1,1
        cloud.fields = [PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(['x','y','z'])]
        cloud.point_step=cloud.row_step=12
        cloud.data=struct.pack('<fff',1.,0.,-.1)
        cloud.is_dense=True
        with rosbag.Bag(str(bag_path),'w') as bag:
            for i in range(3):
                cloud.header.stamp=rospy.Time.from_sec(100.+i*.1)
                bag.write('/test/cloud',cloud,t=cloud.header.stamp)
        p=schema.new_project('ui_test_rig')
        p['output_dir']=str(self.directory/'runs')
        p['sensors']={'cloud':{'enabled':True,'kind':'lidar','topic':'/test/cloud',
            'frame_id':'test_cloud','input_coordinates':'native','native_origin_in_input_m':[0.,0.,0.]}}
        p['base']['reference_sensor']='cloud'
        p['base']['ground'].update(bag=str(bag_path),lidar='cloud',fraction=.5)
        p['base']['origin'].update(mode='explicit',explicit_translation_m=[0.,0.,0.])
        return p

    def load(self, profile):
        schema.save_project(self.path,profile)
        self.assertTrue(self.panel.load_project_file(self.path))

    def wait_finished(self, timeout=15):
        end=time.monotonic()+timeout
        while self.panel.process is not None and time.monotonic()<end:
            QTest.qWait(20)
        self.assertIsNone(self.panel.process,self.panel.log.toPlainText())

    def test_workbench_saves_form_changes_and_preserves_loaded_algorithm_settings(self):
        p=self.profile()
        p['sensors']['side_cam']={'enabled':False,'kind':'camera','topic':'/side/image',
            'frame_id':'side_optical','input_coordinates':'','K':[[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]],
            'D':[0.,0.,0.,0.,0.],'image_size':[100,100],'camera_model':'plumb_bob'}
        p['data']['targets']=[{'id':'target_1','bag':'unused.bag','lidar':'cloud','camera':'side_cam',
            'fractions':[.25,.75],'roi':{'min':[1.,2.,3.],'max':[4.,5.,6.]},
            'rotation_hint_camera_lidar':[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
            'camera_origin_hint_input_m':[.1,.2,.3]}]
        p['options']['spatial']['workers']=2
        p['options']['dynamic']['motion_sensors']=['side_cam']
        p['verification']['translation_tolerance_m']=.00123456789
        p['robot_id']='file_rig'
        self.load(p)
        original=copy.deepcopy(self.panel._model)
        self.assertEqual(self.panel.robot_id.text(),'file_rig')
        self.assertEqual([self.panel.navigation.item(i).text() for i in range(self.panel.navigation.count())],
                         ['设备与输出','传感器','采集数据','标定板','IMU与机械中心'])
        self.assertEqual(self.panel.pages.count(),self.panel.navigation.count())
        self.panel.robot_id.selectAll()
        QTest.keyClicks(self.panel.robot_id,'form_rig')
        QTest.mouseClick(self.panel.save_button,Qt.LeftButton)
        saved=schema.load_project(self.path)
        self.assertEqual(saved['robot_id'],'form_rig')
        for key in ['data','sensors','options','verification']:
            self.assertEqual(saved[key],original[key])

    def test_inventory_is_editable_and_new_project_has_no_old_rig(self):
        self.panel.new_project_file(self.path,'fresh_rig')
        self.assertEqual(self.panel.sensor_table.rowCount(),0)
        self.assertEqual(self.panel.data_table.rowCount(),0)
        QTest.mouseClick(self.panel.findChild(type(self.panel.save_button),'workflow_add_sensor'),Qt.LeftButton)
        self.assertEqual(self.panel.sensor_table.rowCount(),1)
        self.panel.sensor_table.item(0,1).setText('custom_imu')
        self.panel.sensor_table.item(0,2).setText('imu')
        self.panel.sensor_table.item(0,3).setText('/custom/imu')
        self.panel.sensor_table.item(0,4).setText('custom_imu_frame')
        self.panel.sensor_table.item(0,0).setCheckState(Qt.Unchecked)
        self.assertTrue(self.panel.save_project_file())
        saved=schema.load_project(self.path)
        self.assertEqual(set(saved['sensors']),{'custom_imu'})
        self.assertFalse(saved['sensors']['custom_imu']['enabled'])
        self.assertNotIn('T_base_sensor',saved['sensors']['custom_imu'])
        self.panel.remove_sensor()
        self.assertEqual(self.panel.sensor_table.rowCount(),0)

    def test_body_roi_prefill_maps_the_selected_side_to_input_axes(self):
        dialog = BodyRoiDialog(self.panel, 'lidar')
        dialog.origin.setText('0.1, 0.2, -0.3')
        dialog.forward.setCurrentText('+Z')
        dialog.up.setCurrentText('−Z')
        dialog.accept()
        self.assertIn('不同轴', dialog.error.text())
        dialog.up.setCurrentText('−Y')
        dialog.accept()
        self.assertEqual(dialog.result(), dialog.Accepted)
        actual = [[round(value, 3) for value in corner] for corner in dialog.bounds]
        self.assertEqual(actual, [[-1.9, -1.8, -0.3], [2.1, 1.2, 2.7]])
        dialog.side.setCurrentIndex(1)
        dialog.accept()
        actual = [[round(value, 3) for value in corner] for corner in dialog.bounds]
        self.assertEqual(actual, [[-1.9, -1.8, -3.3], [2.1, 1.2, -0.3]])

    def test_target_form_checks_bounds_and_preserves_other_record_fields(self):
        profile = self.profile()
        profile['data']['targets'] = [dict(id='board', bag='tiny.bag', lidar='cloud', camera='cam',
                                          fractions=[.2,.5,.8], operator_note='stationary board')]
        self.load(profile)
        self.panel.navigation.setCurrentRow(2)
        errors = []

        def edit():
            dialog = self.app.activeModalWidget()
            dialog.fractions.setText('[0.15, 0.55]')
            apply = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
            QTest.mouseClick(apply, Qt.LeftButton)
            errors.append(dialog.error.text())
            dialog.minimum.setText('2, -1, 2')
            dialog.maximum.setText('1, 1, 4')
            QTest.mouseClick(apply, Qt.LeftButton)
            errors.append(dialog.error.text())
            dialog.minimum.setText('-1 -1 2')
            QTest.mouseClick(apply, Qt.LeftButton)

        QTimer.singleShot(0, edit)
        QTest.mouseClick(self.panel.target_options_button, Qt.LeftButton)
        self.assertIn('ROI 下界', errors[0])
        self.assertIn('每个轴', errors[1])
        self.assertTrue(self.panel.save_project_file())
        record = schema.load_project(self.path)['data']['targets'][0]
        self.assertEqual(record['fractions'], [.15,.55])
        self.assertEqual(record['roi'], {'min':[-1.,-1.,2.], 'max':[1.,1.,4.]})
        self.assertNotIn('camera_origin_hint_input_m', record)
        self.assertNotIn('rotation_hint_camera_lidar', record)
        self.assertEqual(record['operator_note'], 'stationary board')

    def test_reuse_target_parameters_only_within_the_same_sensor_pair(self):
        profile = self.profile()
        original = {'min':[-1.,-1.,2.], 'max':[1.,1.,4.]}
        different = {'min':[1.,1.,2.], 'max':[3.,3.,4.]}
        base = dict(bag='tiny.bag', lidar='cloud', camera='cam', fractions=[.2,.5,.8])
        other_fields = {'rotation_hint_camera_lidar': [[1,0,0],[0,1,0],[0,0,1]],
                        'operator_note':'keep this observation'}
        profile['data']['targets'] = [
            dict(base, id='reference', roi=original, fractions=[.25,.75]),
            dict(base, id='empty', **other_fields),
            dict(base, id='adjusted', roi=different),
            dict(base, id='another_camera', camera='side', roi=different),
            dict(base, id='another_lidar', lidar='rear'),
        ]
        self.load(profile)
        self.panel.navigation.setCurrentRow(2)

        def run_dialog(scope, action):
            def choose():
                dialog = self.app.activeModalWidget()
                dialog.apply_scope.setCurrentIndex(dialog.apply_scope.findData(scope))
                QTest.mouseClick(dialog.findChild(QDialogButtonBox).button(action), Qt.LeftButton)
            QTimer.singleShot(0, choose)
            QTest.mouseClick(self.panel.target_options_button, Qt.LeftButton)
            self.assertTrue(self.panel.save_project_file())
            return {row['id']:row for row in schema.load_project(self.path)['data']['targets']}

        self.assertNotIn('roi', run_dialog('group', QDialogButtonBox.Cancel)['empty'])
        records = run_dialog('missing', QDialogButtonBox.Ok)
        self.assertEqual(records['empty']['roi'], original)
        self.assertEqual(records['empty']['fractions'], [.25,.75])
        self.assertEqual(records['adjusted']['roi'], different)
        for field, value in other_fields.items():
            self.assertEqual(records['empty'][field], value)
        records = run_dialog('group', QDialogButtonBox.Ok)
        self.assertEqual(records['adjusted']['roi'], original)
        self.assertEqual(records['another_camera']['roi'], different)
        self.assertNotIn('roi', records['another_lidar'])

    def test_front_lidar_picker_uses_enabled_inventory_and_replaces_ground_page(self):
        p = self.profile()
        for name, kind, enabled in [('front_cam','camera',True), ('off_cam','camera',False),
                                    ('imu','imu',True), ('rear','lidar',True)]:
            p['sensors'][name] = dict(enabled=enabled, kind=kind, topic='/'+name, frame_id=name+'_frame')
        self.load(p)
        self.panel.navigation.setCurrentRow(1)
        names = [self.panel.navigation.item(i).text() for i in range(self.panel.navigation.count())]
        self.assertNotIn('基座与地面', names)
        self.assertNotIn('base.ground.roi.min', self.panel.form_widgets)
        ground = self.panel.form_widgets['base.ground.lidar'][0]
        self.assertTrue(ground.isVisible())
        self.assertEqual(ground.currentText(), 'cloud')
        self.assertEqual([ground.itemText(i) for i in range(ground.count())], ['', 'cloud', 'rear'])
        ground.setCurrentText('rear')
        self.assertTrue(self.panel.save_project_file())
        self.assertTrue(self.panel.load_project_file(self.path))
        saved = schema.load_project(self.path)
        self.assertEqual(saved['base']['reference_sensor'], 'rear')
        self.assertTrue(saved['base']['ground']['auto'])
        self.assertNotIn('bag', saved['base']['ground'])
        self.assertEqual(ground.currentText(), 'rear')
        sensors = self.panel.sensor_table
        row = next(i for i in range(sensors.rowCount()) if sensors.item(i,1).text()=='rear')
        sensors.item(row,0).setCheckState(Qt.Unchecked)
        self.assertFalse(ground.model().item(ground.currentIndex()).isEnabled())
        ground.setCurrentIndex(0)
        self.assertEqual(ground.findText('rear'), -1)
        self.assertTrue(self.panel.save_project_file())
        self.assertEqual(schema.load_project(self.path)['base']['reference_sensor'], 'cloud')

    def test_workbench_defaults_to_midpoint_and_closes_legacy_imu_base_alignment(self):
        self.panel.new_project_file(self.path)
        self.assertEqual(self.panel._model['base']['origin']['mode'], 'lidar_x_midpoint')
        self.assertTrue(self.panel._model['base']['ground']['auto'])
        self.assertNotIn('base.origin.mode', self.panel.form_widgets)
        self.assertNotIn('base.align_to_imu', self.panel.form_widgets)
        p = self.profile()
        p['base']['align_to_imu'] = True
        self.load(p)
        self.assertTrue(self.panel._inputs_dirty)
        self.assertTrue(self.panel.save_project_file())
        self.assertFalse(schema.load_project(self.path)['base']['align_to_imu'])
        self.assertEqual(schema.load_project(self.path)['base']['origin']['mode'], 'explicit')

    def test_two_lidar_project_uses_fixed_midpoint_and_selects_both_lidars(self):
        p = self.profile()
        p['sensors']['rear'] = dict(p['sensors']['cloud'], topic='/test/rear', frame_id='rear')
        self.load(p)
        self.assertTrue(self.panel._inputs_dirty)
        self.assertNotIn('base.origin.midpoint_lidars', self.panel.form_widgets)
        self.assertTrue(self.panel.save_project_file())
        origin = schema.load_project(self.path)['base']['origin']
        self.assertEqual(origin['mode'], 'lidar_x_midpoint')
        self.assertEqual(origin['midpoint_lidars'], ['cloud','rear'])

    def test_extra_rig_bindings_are_picked_from_inventory_and_registered_captures(self):
        p = self.profile()
        for name, topic in [('cloud','/front/points'),('main_back','/back/points'),('side','/side/points')]:
            p['sensors'][name] = dict(p['sensors']['cloud'],topic=topic,frame_id=name)
        for name in ['camera_a','camera_b','camera_c']:
            p['sensors'][name] = dict(kind='camera',topic='/'+name,frame_id=name)
        p['data']['targets'] = [dict(id=name,bag=name+'.bag',lidar='cloud',camera=name)
                                for name in ['camera_a','camera_b']]
        self.load(p)
        self.panel.navigation.setCurrentRow(1)
        rear = self.panel.form_widgets['base.origin.rear_lidar'][0]
        front_camera = self.panel.form_widgets['base.ground.front_camera'][0]
        self.assertTrue(rear.isVisible())
        self.assertTrue(front_camera.isVisible())
        self.assertEqual([rear.itemText(i) for i in range(rear.count())],['','main_back','side'])
        self.assertEqual([front_camera.itemText(i) for i in range(front_camera.count())],['','camera_a','camera_b'])
        self.assertEqual(self.panel._model['base']['origin']['midpoint_lidars'],['cloud','main_back'])
        rear.setCurrentText('side')
        front_camera.setCurrentText('camera_b')
        self.assertTrue(self.panel.save_project_file())
        saved=schema.load_project(self.path)
        self.assertEqual(saved['base']['origin']['midpoint_lidars'],['cloud','side'])
        self.assertEqual(schema.automatic_ground_camera(saved),'camera_b')
        rear.setCurrentIndex(0)
        self.assertEqual(self.panel._model['base']['origin']['midpoint_lidars'],['cloud','main_back'])

    def test_batch_paths_share_directory_and_binding_choices(self):
        source = self.directory/'recordings'
        source.mkdir()
        p = self.profile()
        for name in ['cam', 'cam_off']:
            p['sensors'][name] = dict(enabled=name=='cam', kind='camera',
                                      topic=f'/{name}/image', frame_id=f'{name}_frame')
        self.load(p)
        first = source/'board.bag'
        second = source/'board-2.bag'
        for bag in (first, second):
            bag.write_bytes((self.directory/'tiny.bag').read_bytes())
        table = self.panel.data_table
        self.panel.navigation.setCurrentRow(2)

        def bind():
            dialog = self.app.activeModalWidget()
            dialog.a.setCurrentText('cloud')
            dialog.b.setCurrentText('cam')
            QTest.mouseClick(dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok), Qt.LeftButton)

        QTimer.singleShot(0, bind)
        with patch.object(QFileDialog, 'getOpenFileNames', return_value=([str(first),str(second)], '')) as picker:
            QTest.mouseClick(self.panel.findChild(QPushButton, 'workflow_add_bags'), Qt.LeftButton)
        self.assertEqual(picker.call_args.args[2], str(self.directory))
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual(table.item(0,3).text(), 'cloud')
        self.assertEqual(table.item(1,4).text(), 'cam')
        self.assertEqual(self.panel.settings.value('workflow/bag_dir'), str(source))
        self.panel._add_capture_paths([str(first)], 'target', 'cloud', 'cam')
        self.assertEqual(table.rowCount(), 2)

        table.setCurrentCell(0, 4)
        table.editItem(table.item(0, 4))
        QTest.qWait(5)
        editor = next(combo for combo in table.findChildren(QComboBox) if combo.isVisible())
        self.assertEqual([editor.itemText(i) for i in range(editor.count())], ['', 'cam'])
        editor.setCurrentIndex(0)
        editor.activated.emit(0)
        self.assertEqual(table.item(0,4).text(), '')

    def test_topic_import_samples_ros_frames_and_keeps_unique_outputs(self):
        import rosbag
        import rospy
        from sensor_msgs.msg import CompressedImage, PointCloud2, Imu
        from std_msgs.msg import String

        path = self.directory/'topics.bag'
        camera, cloud, inertial = CompressedImage(), PointCloud2(), Imu()
        camera.header.frame_id = 'observed_optical'
        cloud.header.frame_id = 'shared_cloud'
        with rosbag.Bag(str(path), 'w') as bag:
            values = [('/test/camera/image', camera), ('/test/lidar/front', cloud),
                      ('/test/lidar/rear', cloud), ('/test/imu', inertial), ('/ignored', String('status'))]
            for index, (topic, message) in enumerate(values):
                bag.write(topic, message, t=rospy.Time.from_sec(100.+index))
        panel = self.panel
        panel.new_project_file(self.path)
        panel.navigation.setCurrentRow(1)
        panel.add_sensor()
        panel.sensor_table.item(0,4).setText('manual_optical')
        read = panel.findChild(QPushButton, 'workflow_sensor_from_bag')
        observations = []

        def import_topics(fill):
            timer = QTimer()
            deadline = time.monotonic()+10
            def select():
                dialog = self.app.activeModalWidget()
                if dialog is None:
                    return
                if dialog.reader.state() != QProcess.NotRunning and time.monotonic() < deadline:
                    return
                timer.stop()
                if not dialog.records:
                    observations.append(dialog.status.text())
                    dialog.reject()
                    return
                observations.append({record['topic']: record['frame_ids'] for record in dialog.records})
                if fill:
                    row = next(i for i, record in enumerate(dialog.records) if record['kind']=='camera')
                    dialog.table.selectRow(row)
                else:
                    dialog.table.selectAll()
                QTest.mouseClick(dialog.fill_button if fill else dialog.add_button, Qt.LeftButton)
            timer.timeout.connect(select)
            timer.start(10)
            with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(path), '')):
                QTest.mouseClick(read, Qt.LeftButton)
            timer.stop()

        import_topics(True)
        import_topics(False)
        self.assertEqual(observations[0], {'/test/camera/image':['observed_optical'], '/test/imu':[''],
                                          '/test/lidar/front':['shared_cloud'], '/test/lidar/rear':['shared_cloud']})
        self.assertTrue(panel.save_project_file())
        configs = {record['topic']:record for record in schema.load_project(self.path)['sensors'].values()}
        self.assertEqual(len(configs), 4)
        self.assertEqual(configs['/test/camera/image']['frame_id'], 'manual_optical')
        frames = {record['frame_id'] for record in configs.values()}
        self.assertEqual(len(frames), 4)
        self.assertNotIn('shared_cloud', frames)
        self.assertEqual(configs['/test/lidar/front'].get('input_coordinates',''), '')
        self.assertEqual(configs['/test/lidar/rear']['kind'], 'lidar')

    def test_real_preflight_reads_tiny_rosbag_and_reports_bad_topic(self):
        self.load(self.profile())
        signals=QSignalSpy(self.panel.sig_bundle)
        QTest.mouseClick(self.panel.check_button,Qt.LeftButton)
        self.assertFalse(self.panel.input_page.isEnabled())
        self.assertFalse(self.panel.save_button.isEnabled())
        self.wait_finished()
        self.assertEqual(self.panel.last_task_status,'completed',self.panel.log.toPlainText())
        self.assertEqual(self.panel.last_exit_code,0)
        self.assertIn('tiny.bag',self.panel.log.toPlainText())
        self.assertIn('输入检查通过（1 个 bag，1 个传感器，0 项错误）', self.panel.status.text())
        self.assertEqual(self.panel.stage_tree.topLevelItem(0).text(1), '通过')
        self.assertNotIn('"event": "input_check"', self.panel.log.toPlainText())
        self.assertEqual(len(signals),0)
        self.assertTrue(self.panel.input_page.isEnabled())
        self.panel.sensor_table.item(0,3).setText('/missing/cloud')
        QTest.mouseClick(self.panel.check_button,Qt.LeftButton)
        self.wait_finished()
        self.assertEqual(self.panel.last_task_status,'failed')
        self.assertNotEqual(self.panel.last_exit_code,0)
        self.assertIn('/missing/cloud',self.panel.log.toPlainText())
        self.assertIn('输入检查未通过（1 项错误）', self.panel.status.text())
        self.assertEqual(self.panel.stage_tree.topLevelItem(0).text(1), '未通过')
        self.assertIn('错误：tiny.bag 缺少 cloud 的话题 /missing/cloud', self.panel.log.toPlainText())
        self.assertEqual(len(signals),0)

    def test_actual_run_can_be_cancelled_without_publishing_success(self):
        self.load(self.profile())
        signals=QSignalSpy(self.panel.sig_bundle)
        QTest.mouseClick(self.panel.run_button,Qt.LeftButton)
        end=time.monotonic()+5
        while self.panel.process is not None and not self.panel.process.processId() and time.monotonic()<end:
            QTest.qWait(5)
        self.assertIsNotNone(self.panel.process,self.panel.log.toPlainText())
        QTest.mouseClick(self.panel.cancel_button,Qt.LeftButton)
        self.wait_finished()
        self.assertEqual(self.panel.last_task_status,'cancelled')
        self.assertEqual(len(signals),0)
        self.assertTrue(self.panel.save_button.isEnabled())

    def test_incomplete_run_with_valid_config_is_not_a_successful_delivery(self):
        """A spatial artifact cannot substitute for pending verification/export."""
        import numpy as np
        p=self.profile();self.load(p)
        run=self.directory/'runs/partial'
        spatial={'reference_sensor':'cloud','T_reference_sensor':{'cloud':np.eye(4).tolist()},
                 'ground':{'normal_reference':[0.,0.,1.]}}
        write_config(p,run,spatial)
        state={'status':'completed','stages':{'inputs':{'status':'completed'},
            'spatial':{'status':'completed'},'verify':{'status':'pending'},'export':{'status':'pending'}}}
        write(run/'workflow_state.json',state)
        write(self.directory/'runs/latest_run.json',{'run_dir':str(run),'project':str(self.path)})
        signals=QSignalSpy(self.panel.sig_bundle)
        self.panel.refresh_state()
        self.assertEqual(self.panel.result_table.rowCount(),1)
        self.assertFalse(self.panel.tf_button.isEnabled())
        self.panel.publish_bundle()
        self.assertEqual(len(signals),0)


if __name__=='__main__':
    unittest.main()

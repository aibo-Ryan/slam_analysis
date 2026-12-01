import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QFileDialog, QPushButton
from multi_sensor import factory as f
from multi_sensor.workflow.common import read, write
from factory_station import Station
from factory_model_manager import Manager
from multi_sensor_workflow_inputs import BagTopicsDialog


class FactoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.model=f.new_model()
        self.model.update(code='A', name='机型 A', library=str(self.root/'库'))
        self.library=Path(self.model['library'])
        self.library.mkdir()
        for slot,mount in self.model['mounts'].items():
            mount.update(topic='/'+slot,frame=slot+'_frame',xyz_mm=[1,2,3])
        self.model=f.publish(self.root,self.model)
        self.rows=[]
        for i,slot in enumerate(f.CAMERAS):
            sn='00'+str(i)
            write(self.library/('厂家__'+sn+'.yaml'),dict(K=[[200,0,100],[0,200,100],[0,0,1]],
                    D=[0]*5,image_size=[200,200],camera_model='plumb_bob'))
            self.rows.append(['0009','A',f.LABELS[slot],'厂家',sn])
        self.csv=self.root/'装配.csv'
        self.assembly(self.rows)

    def assembly(self,rows):
        with self.csv.open('w',encoding='utf-8-sig',newline='') as file:
            writer=csv.writer(file)
            writer.writerow(f.HEADERS)
            writer.writerows(rows)
        return f.import_assembly(self.root,self.csv)

    def test_version_isolation_and_replacement(self):
        job=f.Job(self.root,self.model,'0009')
        folder=job.folder
        try:
            with self.assertRaisesRegex(ValueError,'正在操作'):
                f.Job(self.root,self.model,'0009')
            self.assertEqual(job.project['imu']['measurement_center_reference_m'],[.001,.002,.003])
            self.assertEqual(job.project['base']['origin']['anchor_mean_m'],[.001,.002,.003])
            self.assertEqual(job.project['sensors']['front_camera']['serial'],'000')
            self.assertEqual(len(f.steps(job.model)),11)
            self.assertEqual(job.state['captures'],{})
        finally:
            job.close()
        model=f.publish(self.root,self.model)
        job=f.Job(self.root,model,'0009')
        self.assertEqual(job.folder,folder)
        self.assertEqual(job.model['version'],1)
        job.close()
        new=list(self.rows[0])
        new[-1]='020'
        (self.library/'厂家__020.yaml').write_bytes((self.library/'厂家__000.yaml').read_bytes())
        self.assembly([new])
        with self.assertRaisesRegex(ValueError,'装配清单已变更'):
            f.Job(self.root,model,'0009')
        job=f.Job(self.root,model,'0009',fresh=True)
        self.assertNotEqual(folder,job.folder)
        self.assertEqual(job.model['version'],2)
        self.assertEqual(job.project['sensors']['front_camera']['serial'],'020')
        job.close()

    def test_registry_validation_and_directory_collision(self):
        before=read(self.root/'装配/清单.json')
        with self.assertRaisesRegex(ValueError,'重复'):
            self.assembly(self.rows+[self.rows[0]])
        with self.assertRaisesRegex(ValueError,'内参库'):
            self.assembly([self.rows[0][:-1]+['123']])
        self.assertEqual(read(self.root/'装配/清单.json'),before)
        with self.assertRaisesRegex(ValueError,'铭牌'):
            f.Job(self.root,dict(self.model,code='B'),'0009')
        folders=[self.root/'第一台',self.root/'第二台']
        for d in folders:
            d.mkdir()
            (d/'front_lidar_left.bag').touch()
        with self.assertRaisesRegex(ValueError,'多个'):
            f.find_recordings(self.root,f.steps(self.model))

    def test_next_unit_starts_empty_with_own_camera_files(self):
        second=[]
        for unit,code,slot,brand,serial in self.rows:
            other='B'+serial
            (self.library/(brand+'__'+other+'.yaml')).write_bytes((self.library/(brand+'__'+serial+'.yaml')).read_bytes())
            second.append(['0010',code,slot,brand,other])
        self.assembly(second)
        first=f.Job(self.root,self.model,'0009')
        first.state['captures']['board_front_center']='/first-machine.bag'
        first.save()
        second=f.Job(self.root,self.model,'0010')
        try:
            self.assertEqual(second.state['captures'],{})
            self.assertEqual(second.project['sensors']['front_camera']['serial'],'B000')
            self.assertNotEqual(first.folder,second.folder)
            self.assertTrue(Path(second.project['sensors']['front_camera']['intrinsics_path']).is_file())
        finally:
            first.close()
            second.close()

    def test_mount_fields_follow_selected_inputs(self):
        manager=Manager(self.root)
        self.addCleanup(manager.close)
        manager.load()
        rows=list(f.LABELS)
        def editable(slot,col):
            flags=manager.table.item(rows.index(slot),col).flags()
            self.assertEqual(bool(flags & Qt.ItemIsEnabled),bool(flags & Qt.ItemIsEditable))
            return bool(flags & Qt.ItemIsEditable)

        for slot in rows:
            for col in (3,4,5):
                self.assertEqual(editable(slot,col),slot in ('imu','left_camera','right_camera'))
        self.assertFalse(manager.mean.isEnabled())
        manager.anchor_boxes['front_camera'].click()
        self.assertTrue(editable('front_camera',3))
        manager.table.item(rows.index('front_camera'),3).setText('未填完')
        manager.use_mean.click()
        self.assertFalse(editable('front_camera',3))
        self.assertTrue(manager.mean.isEnabled())
        with self.assertRaisesRegex(ValueError,'平均坐标'):
            manager.publish()
        manager.mean.setText('10,20,30')
        lidar=rows.index('front_lidar')
        modes=manager.table.cellWidget(lidar,6)
        self.assertFalse(editable('front_lidar',7))
        modes.setCurrentIndex(modes.findData('driver_transformed'))
        self.assertTrue(editable('front_lidar',7))
        manager.table.item(lidar,7).setText('4,5,6')
        modes.setCurrentIndex(modes.findData('native'))
        self.assertFalse(editable('front_lidar',7))
        self.assertEqual(manager.table.item(lidar,7).text(),'0, 0, 0')
        modes.setCurrentIndex(modes.findData('driver_transformed'))
        self.assertEqual(manager.table.item(lidar,7).text(),'4,5,6')
        manager.publish()
        model=f.models(self.root)['A']
        self.assertEqual(model['mounts']['front_camera']['xyz_mm'],[1,2,3])
        self.assertEqual(model['anchor_mean_mm'],[10,20,30])
        self.assertEqual(model['mounts']['front_lidar']['native_origin_mm'],[4,5,6])
        manager.load()
        self.assertTrue(manager.mean.isEnabled())
        self.assertFalse(editable('right_camera',4))
        self.assertTrue(editable('front_lidar',7))
        manager.mean.setText('未填完')
        manager.use_mean.click()
        manager.table.cellWidget(lidar,6).setCurrentIndex(0)
        manager.publish()
        model=f.models(self.root)['A']
        self.assertIsNone(model['anchor_mean_mm'])
        self.assertEqual(model['mounts']['front_lidar']['native_origin_mm'],[0,0,0])

    def test_manager_and_worker_entry_and_resume(self):
        old_version=self.root/'型号/A/v000001.json'
        write(old_version, dict(self.model, datum='安装板中心'))
        manager=Manager(self.root)
        manager.load()
        self.assertEqual(manager.code.text(),'A')
        manager.publish()
        self.assertNotIn('datum',f.models(self.root)['A'])
        self.assertEqual(read(old_version)['datum'],'安装板中心')
        manager.duplicate()
        self.assertEqual(manager.code.text(),'')
        manager.close()
        station=Station(root=self.root)
        station.unit.setText('0009')
        station.begin_button.click()
        self.assertEqual(station.index,0)
        self.assertEqual(station.job.state['captures'],{})
        station.list.setCurrentRow(11)
        self.assertIn('IMU',station.rows[10]['label'])
        station.list.setCurrentRow(12)
        self.assertFalse(station.solve_btn.isEnabled())
        station.home_btn.click()
        self.assertIsNone(station.job)
        self.assertEqual(station.unit.text(),'')
        station.shutdown()

    def test_assembly_editor_saves_csv_and_registers_table_rows(self):
        manager=Manager(self.root)
        self.addCleanup(manager.close)
        manager.tabs.setCurrentIndex(manager.tabs.count()-1)
        manager.assembly_unit.setText('0009')
        add=next(button for button in manager.findChildren(QPushButton) if button.text()=='添加本机')
        add.click()
        self.assertEqual(manager.assembly_table.rowCount(),4)
        self.assertEqual([row[:3] for row in manager.assembly_rows()], [tuple(row[:3]) for row in self.rows])

        old=self.library/'厂家__000.yaml'
        (self.library/'厂家__0008.yaml').write_bytes(old.read_bytes())
        for index, (_, _, _, brand, serial) in enumerate(self.rows):
            manager.assembly_table.item(index,3).setText(brand)
            manager.assembly_table.item(index,4).setText(serial if index else '0008')
        path=self.root/'saved.csv'
        with patch.object(QFileDialog,'getSaveFileName',return_value=('', '')):
            manager.save_assembly_csv()
        self.assertFalse(path.exists())
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(path),'CSV')):
            manager.save_assembly_csv()
        self.assertEqual(f.read_assembly_csv(path),manager.assembly_rows())
        self.assertEqual(f.read_assembly_csv(path)[0],('0009','A','前相机','厂家','0008'))
        self.assertEqual(read(self.root/'装配/清单.json')['0009']['cameras']['front_camera'][1],'000')
        manager.register_assembly()
        self.assertEqual(read(self.root/'装配/清单.json')['0009']['cameras']['front_camera'][1],'0008')

        f.save_assembly_csv(path,[('0009','尚未发布','前相机','厂家','0008')])
        with patch.object(QFileDialog,'getOpenFileName', return_value=(str(path),'CSV')):
            manager.open_assembly_csv()
        self.assertEqual(manager.assembly_rows()[0][1],'尚未发布')
        with self.assertRaisesRegex(ValueError,'尚未发布'):
            manager.register_assembly()
        combo=manager.assembly_table.cellWidget(0,1)
        combo.setCurrentIndex(combo.findData('A'))
        manager.register_assembly()
        self.assertEqual(len(read(self.root/'装配/清单.json')['0009']['cameras']),4)

    def test_results_open_only_calibration_file_on_resume(self):
        station = Station(root=self.root)
        self.addCleanup(station.shutdown)
        station.unit.setText('0009')
        station.enter()
        folder = station.job.folder
        for relative in ('legacy/delivery/config/calibration.yaml', 'new/delivery/calibration.yaml'):
            result = folder/relative
            write(result, {'test':True})
            delivery = result.parent.parent if result.parent.name=='config' else result.parent
            station.job.save(dict(station.job.state, delivery=str(delivery)))
            station.home()
            station.unit.setText('0009')
            station.enter()
            self.assertEqual(station.index, len(station.rows)+1)
            buttons = {button.text():button for button in station.panel.findChildren(QPushButton)}
            self.assertEqual(set(buttons), {'开始标定', '打开 calibration.yaml'})
            with patch.object(station,'open_path') as opened:
                buttons['打开 calibration.yaml'].click()
                opened.assert_called_once_with(result)

    def test_topic_binding_sets_read_only_frames_from_ros_messages(self):
        import rosbag
        import rospy
        from sensor_msgs.msg import CompressedImage, Imu, PointCloud2

        bag_path = self.root/'frames.bag'
        examples = [
            ('/camera/front/image', CompressedImage(), 'front_optical'),
            ('/camera/rear/image', CompressedImage(), 'base_link'),
            ('/front/points', PointCloud2(), 'wuba_base'),
            ('/rear/points', PointCloud2(), 'wuba_base'),
            ('/imu/data', Imu(), ''),
        ]
        with rosbag.Bag(str(bag_path), 'w') as bag:
            for index, (topic, message, frame) in enumerate(examples):
                message.header.frame_id = frame
                bag.write(topic, message, t=rospy.Time.from_sec(100.+index))

        manager = Manager(self.root)
        self.addCleanup(manager.close)
        manager.load()
        rows = {slot:row for row,slot in enumerate(f.LABELS)}

        def bind(slot, topic=None):
            manager.table.setCurrentCell(rows[slot], 1)
            handled = []
            deadline = time.monotonic()+5
            timer = QTimer()

            def select():
                dialog = self.app.activeModalWidget()
                if not isinstance(dialog, BagTopicsDialog):
                    return
                if topic is None or time.monotonic()>=deadline:
                    handled.append(topic is None)
                    dialog.reject()
                else:
                    for row, record in enumerate(dialog.records):
                        if record['topic']==topic:
                            dialog.table.selectRow(row)
                            handled.append(dialog.add_button.isHidden())
                            QTest.mouseClick(dialog.fill_button, Qt.LeftButton)
                            break

            timer.timeout.connect(select)
            timer.start(10)
            try:
                with patch.object(QFileDialog, 'getOpenFileName', return_value=(str(bag_path), '')):
                    manager.bind_topic()
            finally:
                timer.stop()
            self.assertEqual(handled, [True])

        expected = {
            'front_camera':'front_optical', 'rear_camera':'camera_rear_image_frame',
            'front_lidar':'front_points_frame', 'rear_lidar':'rear_points_frame', 'imu':'imu_data_frame',
        }
        for slot, (topic, _, _) in zip(expected, examples):
            bind(slot, topic)
            cell = manager.table.item(rows[slot], 2)
            self.assertFalse(cell.flags() & Qt.ItemIsEditable)
            self.assertEqual(cell.text(), expected[slot])

        bind('front_camera')
        self.assertEqual(manager.table.item(rows['front_camera'],2).text(), 'front_optical')
        self.assertIn('wuba_base', manager.table.item(rows['front_lidar'],2).toolTip())
        manager.table.item(rows['left_camera'],1).setText('/camera/left/image')
        expected['left_camera'] = 'camera_left_image_frame'
        expected['right_camera'] = 'right_camera_frame'  # Existing configured name.
        manager.publish()
        model = f.models(self.root)['A']
        self.assertEqual({slot:mount['frame'] for slot,mount in model['mounts'].items()}, expected)
        self.assertEqual(model['mounts']['front_lidar']['message_frame_ids'], ['wuba_base'])
        manager.load()
        self.assertEqual({slot:manager.table.item(row,2).text() for slot,row in rows.items()}, expected)
        manager.table.item(rows['front_camera'],1).setText('/camera/replacement/image')
        self.assertEqual(manager.table.item(rows['front_camera'],2).text(), 'camera_replacement_image_frame')

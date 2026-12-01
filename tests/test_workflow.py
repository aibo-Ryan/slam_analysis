"""Backend contracts: real input parsing, generic frames, resumability and export."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from multi_sensor.workflow.common import read, write, digest, CalibrationCancelled
from multi_sensor.workflow.schema import new_project, load_intrinsics_file, normalize_project, validate_project
from multi_sensor.workflow.export import base_transform, write_config, verify_config
from multi_sensor.workflow.engine import prepare_run, export_delivery, _evidence, _evidence_ok, effective_options
from multi_sensor.workflow.spatial import settings
from multi_sensor.workflow.spatial.planes import automatic_ground_plane
from multi_sensor.workflow.spatial.targets import normals_rotation


def pose(rpy, t):
    value=np.eye(4);value[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();value[:3,3]=t
    return value


class WorkflowBackendTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.directory=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_automatic_ground_fits_wide_floor_and_rejects_wall_and_small_patch(self):
        random = np.random.default_rng(101)
        floor = np.column_stack([random.uniform(1, 5, 1200),
                                 random.uniform(-2, 2, 1200),
                                 random.normal(-.45, .002, 1200)])
        wall = np.column_stack([random.normal(3, .002, 2400),
                                random.uniform(-3, 3, 2400),
                                random.uniform(-1.6, -.1, 2400)])
        patch = floor.copy()
        patch[:, :2] = [2., 0.] + patch[:, :2] / 20.
        rotation = Rotation.from_euler('xyz', [.65, -.25, 1.2])
        origin = np.array([.3, -.2, .15])
        forward, up = rotation.apply([[1., 0., 0.], [0., 0., 1.]])
        options = settings(new_project())
        fitted = automatic_ground_plane(rotation.apply(np.vstack([wall,floor]))+origin,
                                        origin,up,forward,options)
        self.assertEqual(fitted['status'],'ok')
        self.assertGreater(np.dot(fitted['normal'], up),.995)
        self.assertAlmostEqual(fitted['lidar_height_above_plane_m'],.45,places=2)
        for cloud in [wall, patch]:
            fitted = automatic_ground_plane(rotation.apply(cloud)+origin,origin,up,forward,options)
            self.assertNotEqual(fitted['status'],'ok')

    def test_board_normals_recover_camera_from_lidar_rotation(self):
        lidar = np.array([[0.,0.,1.], [.4,0.,1.], [-.3,.2,1.]])
        lidar /= np.linalg.norm(lidar, axis=1, keepdims=True)
        known = Rotation.from_euler('xyz', [.7, -.15, 1.2])
        rotation, errors = normals_rotation(known.apply(lidar), lidar)
        np.testing.assert_allclose(rotation, known.as_matrix(), atol=1e-12)
        self.assertLess(errors.max(), 1e-5)

    def test_parallel_boards_cannot_resolve_automatic_orientation(self):
        normals = np.tile([0.,0.,1.], (3,1))
        with self.assertRaisesRegex(ValueError, '相机识别到的板面朝向太接近'):
            normals_rotation(normals, normals)
        camera = Rotation.from_euler('y', [-20., 0., 20.], degrees=True).apply(normals)
        with self.assertRaisesRegex(ValueError, '点云 ROI.*排除地面或墙面'):
            normals_rotation(camera, normals)

    def rig(self):
        p=new_project('another_installation')
        p['output_dir']=str(self.directory/'runs')
        for name,kind,origin in [('laser_a','lidar',[.3,.01,-.05]),('laser_b','lidar',[-.2,.02,.04]),('lens-a','camera',None),('lens_a','camera',None)]:
            item={'enabled':True,'kind':kind,'topic':'/'+name+'/data','frame_id':name+'_frame'}
            if kind=='camera':
                item.update(K=[[500.,0.,320.],[0.,505.,240.],[0.,0.,1.]],D=[0.]*4,image_size=[640,480],camera_model='fisheye')
            else:
                item.update(input_coordinates='driver_transformed',native_origin_in_input_m=origin)
            p['sensors'][name]=item
        p['sensors']['inertial']={'enabled':True,'kind':'imu','topic':'/inertial','frame_id':'inertial_frame'}
        p['sensors']['removed_stereo']={'enabled':False,'kind':'camera','frame_id':'old','topic':'/old'}
        p['base'].update(frame_id='chassis',reference_sensor='laser_a',forward_axis=[1.,0.,0.])
        p['base']['origin'].update(mode='lidar_x_midpoint',anchor_sensors=['lens-a','lens_a'],anchor_mean_m=[-.23,0.,.04],midpoint_lidars=['laser_a','laser_b'])
        p['imu'].update(enabled=True,measurement_center_confirmed=True,measurement_center_reference_m=[-.1,0.,.01])
        p['installation_continuity']['user_confirmed']=True
        relative={'laser_a':np.eye(4),'laser_b':pose([.1,-.05,3.0],[-.45,.03,.12]),
                  'lens-a':pose([.03,.05,1.5],[.1,-.15,.1]),'lens_a':pose([-.02,.01,-1.5],[.12,.15,.11])}
        spatial={'reference_sensor':'laser_a','T_reference_sensor':{n:t.tolist() for n,t in relative.items()},
                 'ground':{'normal_reference':[.03,-.04,(1-.03**2-.04**2)**.5]}}
        return p,spatial

    def test_mechanical_midpoint_uses_hardware_origins_not_input_frame_zero(self):
        p,s=self.rig();base,mechanical,relative=base_transform(p,s)
        centers=[(base@relative[n]@np.r_[p['sensors'][n]['native_origin_in_input_m'],1])[:3] for n in ['laser_a','laser_b']]
        self.assertAlmostEqual(np.mean(centers,axis=0)[0],0.,places=12)
        wrong=np.mean([(base@relative[n])[:3,3] for n in ['laser_a','laser_b']],axis=0)[0]
        self.assertGreater(abs(wrong),.01)
        anchors=np.mean([(base@relative[n])[:3,3] for n in ['lens-a','lens_a']],axis=0)
        np.testing.assert_allclose(anchors[1:],[0.,.04],atol=1e-12)
        np.testing.assert_allclose(base[:3,:3]@s['ground']['normal_reference'],[0,0,1],atol=1e-12)
        self.assertEqual(mechanical[1,3],0.)
        self.assertEqual(mechanical[2,3],0.)

    def test_generic_inventory_export_and_frame_equations(self):
        p,s=self.rig();base,mechanical,relative=base_transform(p,s)
        imu=pose([.02,-.04,.06],(mechanical@np.r_[p['imu']['measurement_center_reference_m'],1])[:3])
        cfg=write_config(p,self.directory,s,{'T_base_imu':imu.tolist(),'translation_dynamically_identified':False})
        self.assertEqual(len(cfg['sensors']),5)
        self.assertNotIn('cam0',cfg['sensors'])
        self.assertNotIn('removed_stereo',cfg['sensors'])
        self.assertIn('removed_stereo',cfg['excluded_sensors'])
        self.assertEqual(verify_config(self.directory)['directed_pairs'],25)
        nodes=ET.parse(self.directory/'config/sensor_static_tf.launch').getroot().findall('node')
        self.assertEqual(len({n.get('name') for n in nodes}),5)
        np.testing.assert_allclose(cfg['sensors']['inertial']['T_base_sensor'],imu,atol=1e-12)
        info=read(self.directory/'config/lens-a_camera_info.yaml')
        self.assertEqual(info['distortion_model'],'equidistant')
        # A real corruption in quaternion direction must be detected.
        bad=copy.deepcopy(cfg);bad['sensors']['inertial']['quaternion_xyzw']=[0,0,0,1]
        write(self.directory/'config/calibration.json',bad);write(self.directory/'config/calibration.yaml',bad)
        with self.assertRaisesRegex(ValueError,'不一致'):
            verify_config(self.directory)

    def test_vendor_rational_intrinsics_not_truncated_to_five_coefficients(self):
        path=self.directory/'vendor.txt'
        path.write_text('imageWidth=1920\nimageHeight=1536\nfx=1000\nfy=1010\ncx=960\ncy=768\nk1=1\nk2=2\np1=.001\np2=.002\nk3=3\nk4=4\nk5=5\nk6=6\n')
        value=load_intrinsics_file(path)
        self.assertEqual(value['camera_model'],'rational_polynomial')
        self.assertEqual(value['D'],[1.,2.,.001,.002,3.,4.,5.,6.])
        self.assertEqual(value['image_size'],[1920,1536])

    def test_imu_base_alignment_preserves_every_relative_transform(self):
        p,s=self.rig();p['base']['align_to_imu']=True
        imu=pose([.12,-.07,.3],[.2,.03,-.04])
        cfg=write_config(p,self.directory,s,{'T_base_imu':imu.tolist()})
        self.assertEqual(cfg['base_origin_mode'],'imu')
        np.testing.assert_array_equal(cfg['sensors']['inertial']['T_base_sensor'],np.eye(4))
        original=cfg['solver_reference']['sensors']
        for a in original:
            for b in original:
                before=np.linalg.inv(original[a]['T_base_sensor'])@original[b]['T_base_sensor']
                after=np.linalg.inv(cfg['sensors'][a]['T_base_sensor'])@cfg['sensors'][b]['T_base_sensor']
                np.testing.assert_allclose(before,after,atol=1e-12,rtol=0)
        self.assertEqual(verify_config(self.directory)['sensors'],5)

    def test_delivery_yaml_and_camera_info_corruption_invalidates_verification(self):
        p,s=self.rig();write_config(p,self.directory,s)
        write(self.directory/'reports/verification.json',verify_config(self.directory))
        entry={'evidence':{name:digest(self.directory/name) for name in _evidence(self.directory,'verify')}}
        self.assertTrue(_evidence_ok(self.directory,entry))
        info_path=self.directory/'config/lens-a_camera_info.yaml'
        info=read(info_path);info['camera_matrix']['data'][0]+=5;write(info_path,info)
        self.assertFalse(_evidence_ok(self.directory,entry))
        with self.assertRaisesRegex(ValueError,'camera_info'):
            verify_config(self.directory)
        write_config(p,self.directory,s)
        write(self.directory/'config/calibration.yaml',{'corrupted':True})
        self.assertFalse(_evidence_ok(self.directory,entry))
        with self.assertRaisesRegex(ValueError,'JSON与YAML'):
            verify_config(self.directory)

    def test_calibration_only_delivery_publishes_one_verified_yaml(self):
        project, spatial = self.rig()
        config = write_config(project, self.directory, spatial, calibration_only=True)
        self.assertEqual(verify_config(self.directory, calibration_only=True)['status'], 'passed')
        self.assertEqual({path.name for path in (self.directory/'config').iterdir()},
                         {'calibration.json', 'calibration.yaml'})

        delivery = Path(export_delivery(self.directory, calibration_only=True)['delivery'])
        yaml_path = delivery/'calibration.yaml'
        self.assertEqual(list(delivery.iterdir()), [yaml_path])
        self.assertEqual(read(yaml_path), config)
        self.assertEqual(_evidence(self.directory,'export',calibration_only=True), ['delivery/calibration.yaml'])

        updated = dict(config, robot_id='later_attempt')
        write(self.directory/'config/calibration.yaml', updated)
        with self.assertRaisesRegex(ValueError,'JSON与YAML'):
            verify_config(self.directory, calibration_only=True)
        write(self.directory/'config/calibration.json', updated)
        self.assertEqual(verify_config(self.directory, calibration_only=True)['status'], 'passed')

        def cancel():
            raise CalibrationCancelled('cancel')
        with self.assertRaises(CalibrationCancelled):
            export_delivery(self.directory, calibration_only=True, cancel_check=cancel)
        with patch('multi_sensor.workflow.engine.shutil.copy2', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                export_delivery(self.directory, calibration_only=True)
        self.assertEqual(read(yaml_path), config)
        self.assertEqual(list(self.directory.glob('.delivery-*')), [])

    def test_unknown_options_fail_instead_of_silently_ignoring_user_input(self):
        p=new_project();p['options']['spatial']['typo_sampling']=1
        with self.assertRaisesRegex(ValueError,'未知'):
            effective_options(p)

    def test_relative_paths_resolve_against_project_not_process_cwd(self):
        p=new_project();p['data']['dynamic']=[{'id':'one','bag':'data/raw.bag'}]
        result=normalize_project(p,self.directory)
        self.assertEqual(result['data']['dynamic'][0]['bag'],str(self.directory/'data/raw.bag'))
        self.assertEqual(result['output_dir'],str(self.directory/'runs'))

    def test_content_and_board_changes_do_not_reuse_another_run(self):
        bag=self.directory/'raw.bag';bag.write_bytes(b'raw observation A')
        p=new_project();p['output_dir']=str(self.directory/'runs');p['data']['dynamic']=[{'id':'a','bag':str(bag)}]
        path=self.directory/'project.yaml'
        first=prepare_run(path,p,lambda x:None,lambda:None)
        again=prepare_run(path,p,lambda x:None,lambda:None)
        self.assertEqual(first,again)
        p['boards']['checkerboard']['square_size_m']=.05
        second=prepare_run(path,p,lambda x:None,lambda:None)
        self.assertNotEqual(first,second)
        bag.write_bytes(b'raw observation B')
        third=prepare_run(path,p,lambda x:None,lambda:None)
        self.assertNotEqual(second,third)
        evidence=first/'sample.json';write(evidence,{'value':1})
        entry={'evidence':{'sample.json':digest(evidence)}}
        self.assertTrue(_evidence_ok(first,entry))
        write(evidence,{'value':2})
        self.assertFalse(_evidence_ok(first,entry))

    def test_cancel_during_fingerprint_never_creates_a_successful_run(self):
        bag=self.directory/'raw.bag';bag.write_bytes(b'test')
        p=new_project();p['output_dir']=str(self.directory/'runs');p['data']['dynamic']=[{'id':'a','bag':str(bag)}]
        def cancel():
            raise CalibrationCancelled('cancel')
        with self.assertRaises(CalibrationCancelled):
            prepare_run(self.directory/'project.yaml',p,lambda x:None,cancel)
        self.assertFalse((self.directory/'runs/latest_run.json').exists())

    def test_export_is_independent_of_large_frontend_cache_and_preserves_old_on_failure(self):
        p,s=self.rig();write_config(p,self.directory,s)
        write(self.directory/'reports/index.json',{'actual':True})
        write(self.directory/'reports/time_sync/lidar_motion/cache/large.json',{'raw_cache':True})
        for name in ['project_snapshot.yaml','manifest.json']:
            write(self.directory/name,{'test':True})
        write(self.directory/'workflow_state.json',{'status':'completed','stages':{'export':{'status':'completed','evidence':{'delivery/checksums.sha256':'circular'}}}})
        export_delivery(self.directory)
        self.assertFalse((self.directory/'delivery/reports/time_sync/lidar_motion/cache').exists())
        archived=read(self.directory/'delivery/workflow_state.json')
        self.assertNotIn('evidence',archived['stages']['export'])
        checksum=digest(self.directory/'delivery/config/calibration.json')
        with patch('multi_sensor.workflow.engine.shutil.copytree',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):
                export_delivery(self.directory)
        self.assertEqual(digest(self.directory/'delivery/config/calibration.json'),checksum)
        self.assertEqual(list(self.directory.glob('.delivery-*')),[])


if __name__=='__main__':
    unittest.main()

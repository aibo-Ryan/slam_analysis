"""Input gates exercise actual schema validation; no solver success is mocked."""
import copy
import tempfile
import unittest
from pathlib import Path

from multi_sensor.workflow import schema


class WorkflowSchemaTests(unittest.TestCase):
    def project(self):
        p=schema.new_project('input_gates')
        p['sensors']={
            'range_custom':{'kind':'lidar','enabled':True,'topic':'/custom/range','frame_id':'range_input',
                            'input_coordinates':'native','native_origin_in_input_m':[0.,0.,0.]},
            'camera_custom':{'kind':'camera','enabled':True,'topic':'/custom/image','frame_id':'camera_optical',
                             'K':[[100.,0.,50.],[0.,100.,50.],[0.,0.,1.]],'D':[0.,0.,0.,0.,0.],
                             'image_size':[100,100],'camera_model':'plumb_bob'}}
        p['data']['targets']=[{'id':'board','bag':'capture.bag','lidar':'range_custom','camera':'camera_custom',
            'fractions':[.2,.5,.8],'rotation_hint_camera_lidar':[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]],
            'camera_origin_hint_input_m':[.1,0.,0.]}]
        p['base']['reference_sensor']='range_custom'
        p['base']['ground'].update(bag='capture.bag',lidar='range_custom')
        p['base']['origin']['mode']='explicit'
        return p

    def errors(self,p):
        return '\n'.join(schema.validate_project(p,check_files=False)['errors'])

    def test_valid_roi_or_camera_hint_supports_broad_target_search(self):
        p=self.project()
        self.assertEqual(self.errors(p),'')
        row=p['data']['targets'][0]
        row.pop('camera_origin_hint_input_m')
        row['roi']={'min':[-1.,-1.,-1.],'max':[1.,1.,1.]}
        self.assertEqual(self.errors(p),'')

    def test_non_rigid_mounting_hint_fails_preflight(self):
        for value in [[[1.,0.],[0.,1.]],[[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.]],
                      [[2.,0.,0.],[0.,1.,0.],[0.,0.,1.]]]:
            p=self.project()
            p['data']['targets'][0]['rotation_hint_camera_lidar']=value
            self.assertIn('rotation_hint_camera_lidar',self.errors(p))

    def test_automatic_orientation_accepts_station_search_or_explicit_roi(self):
        p=self.project()
        row=p['data']['targets'][0]
        row.pop('rotation_hint_camera_lidar')
        self.assertEqual(self.errors(p),'')
        row.pop('camera_origin_hint_input_m')
        row['roi']={'min':[-1.,-1.,-1.],'max':[1.,1.,1.]}
        self.assertEqual(self.errors(p),'')

    def test_target_search_and_ground_roi_are_checked_before_extraction(self):
        p=self.project();p['data']['targets'][0].pop('camera_origin_hint_input_m')
        self.assertEqual(self.errors(p),'')
        p=self.project();p['data']['targets'][0]['roi']={'min':[1.,0.,0.],'max':[0.,1.,1.]}
        self.assertIn('目标ROI',self.errors(p))
        for fraction in [-.1,1.1,float('nan')]:
            p=self.project();p['base']['ground']['fraction']=fraction
            self.assertIn('地面取样比例',self.errors(p))
        p=self.project();p['base']['ground']['roi']={'min':[0.,0.],'max':[1.,1.]}
        self.assertIn('地面ROI',self.errors(p))

    def test_auto_ground_identifies_front_topic_and_uses_declared_targets_only(self):
        p=self.project()
        lidar=p['sensors']['range_custom']
        lidar['topic']='/front_up/points'
        p['sensors']['second_range']=dict(lidar,topic='/rear/points',frame_id='rear_input')
        p['data']['targets'].append(dict(p['data']['targets'][0],id='rear_board',lidar='second_range'))
        p['base']['ground']={'auto':True,'bag':'outdated.bag'}
        self.assertEqual(self.errors(p),'')
        self.assertEqual(schema.normalize_project(p)['base']['reference_sensor'],'range_custom')
        self.assertEqual(schema.input_files(p),['capture.bag'])
        p['data']['targets'].pop(0)
        self.assertIn('自动提取地面需要登记前雷达的雷视联合 bag',self.errors(p))
        lidar['topic']='/unnamed/points'
        self.assertIn('无法识别前雷达',self.errors(p))

    def test_target_marker_ids_dictionary_and_dimensions_are_real_inputs(self):
        cases=[('marker_ids',[1,1,2,3]),('marker_ids',[1,2,3]),('marker_ids',[1,2,3,250]),
               ('aruco_dictionary','DICT_not_real'),('circle_radius',float('nan'))]
        for key,value in cases:
            p=self.project();p['boards']['target'][key]=value
            self.assertTrue(self.errors(p),(key,value))
        p=self.project();p['boards']['checkerboard']['cols']=11.5
        self.assertIn('棋盘',self.errors(p))

    def test_disabled_missing_intrinsics_are_preserved_without_opening_file(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            p=self.project()
            p['sensors']['disabled_camera']={'enabled':False,'kind':'camera','topic':'/unused',
                'frame_id':'unused','intrinsics_path':'missing_intrinsics.yaml'}
            path=folder/'project.yaml';schema.save_project(path,p)
            loaded=schema.load_project(path,resolve=True)
            self.assertFalse(loaded['sensors']['disabled_camera']['enabled'])
            self.assertEqual(loaded['sensors']['disabled_camera']['intrinsics_path'],str(folder/'missing_intrinsics.yaml'))

    def test_midpoint_requires_two_different_lidars(self):
        p=self.project()
        p['base']['origin'].update(mode='lidar_x_midpoint',anchor_sensors=['camera_custom'],
            midpoint_lidars=['range_custom','range_custom'])
        self.assertIn('两台不同',self.errors(p))


if __name__=='__main__':
    unittest.main()

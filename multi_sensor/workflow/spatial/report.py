"""Scientific plots and a readable report from this run's raw measurements."""
import html
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import Geometry, PERMUTATIONS, apply, cloud_points, read


def projection_preview(project, evidence, scene, solution, output):
    import rosbag
    import rospy
    geometry = Geometry(project)
    camera = scene['primary']
    image = cv2.imread(str(evidence/scene['image_file']))
    if image is None:
        raise ValueError('Missing raw projection source image')
    with rosbag.Bag(scene['bag_path']) as bag:
        messages = list(bag.read_messages(topics=[scene['lidar_topic']],
                        start_time=rospy.Time.from_sec(scene['record_stamp']-.001),
                        end_time=rospy.Time.from_sec(scene['record_stamp']+.001)))
    if not messages:
        raise ValueError('Raw cloud corresponding to target evidence is missing')
    _, message, _ = min(messages, key=lambda row: abs(row[2].to_sec()-scene['record_stamp']))
    T = np.array(solution['T_camera_input'][camera])
    points = apply(T, cloud_points(message))
    points = points[(points[:, 2] > .15) & (np.linalg.norm(points, axis=1) < 40)]
    pixels = geometry.project(camera, points)
    width, height = image.shape[1], image.shape[0]
    valid = np.isfinite(pixels).all(1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < width) & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
    pixels, points = pixels[valid], points[valid]
    colors = cv2.applyColorMap(np.uint8(np.clip(points[:, 2]/15, 0, 1)*255), cv2.COLORMAP_TURBO).reshape(-1, 3)
    overlay = image.copy()
    for index in np.argsort(points[:, 2])[::-1]:
        cv2.circle(overlay, tuple(np.rint(pixels[index]).astype(int)), 1, colors[index].tolist(), -1)
    image = cv2.addWeighted(image, .55, overlay, .45, 0)
    lidar = np.array(scene['lidar_holes']['centers_input'])
    nominal = apply(np.array(scene['observations'][camera]['T_camera_board']), geometry.hole_objects())
    order = min(PERMUTATIONS, key=lambda order: np.sum((apply(T, lidar[list(order)])-nominal)**2))
    predicted = geometry.project(camera, apply(T, lidar[list(order)]))
    measurements = read(evidence/'image_holes/observations.json')['records']
    record = next(row for row in measurements if row['scene'] == scene['id'])
    for index, (pixel, detection) in enumerate(zip(predicted, record['detections'])):
        point = tuple(np.rint(pixel).astype(int))
        cv2.circle(image, point, 11, (0, 255, 0), 2)
        cv2.putText(image, str(index), (point[0]+13, point[1]), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
        if detection['accepted']:
            measured = tuple(np.rint(detection['pixel']).astype(int))
            cv2.drawMarker(image, measured, (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.rectangle(image, (0, 0), (width, 70), (20, 20, 20), -1)
    cv2.putText(image, scene['lidar']+' -> '+camera+' | raw single scan', (20, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
    cv2.putText(image, 'Green: projected lidar holes | Magenta: measured image boundaries', (20, 54), cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 220, 220), 1)
    if not cv2.imwrite(str(output), image):
        raise IOError('Cannot save point-cloud projection preview')
    return {'scene': scene['id'], 'bag': scene['bag'], 'lidar': scene['lidar'], 'camera': camera,
            'projected_raw_points': len(pixels), 'file': output.name,
            'source': 'original single PointCloud2 and this run raw target image; configured input XYZ'}


def render(project, run_dir, result, cancel_check=lambda: None):
    directory = Path(run_dir)/'reports/calibration'
    evidence = directory/'evidence'
    directory.mkdir(parents=True, exist_ok=True)
    camera = result['metrics']['surround']
    plots = []
    if camera.get('holdout_transfer_validation'):
        training = camera['training_transfer_validation']
        testing = camera['holdout_transfer_validation']
        labels = sorted(testing)
        x = np.arange(len(labels))
        fig, axis = plt.subplots(figsize=(9, 4.3), constrained_layout=True)
        axis.bar(x-.18, [training[key]['bidirectional_transfer_rms_px'] for key in labels], .36, label='Training transfer')
        axis.bar(x+.18, [testing[key]['bidirectional_transfer_rms_px'] for key in labels], .36, label='Held-out transfer')
        axis.set_xticks(x)
        axis.set_xticklabels([Path(key).stem for key in labels], rotation=15)
        axis.set_ylabel('Bidirectional corner-transfer RMS (px)')
        axis.legend(); axis.grid(axis='y', alpha=.2)
        fig.savefig(directory/'surround_holdout.png', dpi=150)
        plt.close(fig)
        plots.append('surround_holdout.png')
    direct = result['validation']['direct_image_holes']
    if direct:
        labels = sorted({row['group']+' / '+row['camera'] for row in direct})
        x = np.arange(len(labels))
        fig, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
        for index, model in enumerate(['full_fit', 'held_out_bag']):
            values = {row['group']+' / '+row['camera']: row['direct_image_rms_px'] for row in direct if row['model'] == model}
            axis.bar(x+(index-.5)*.36, [values.get(label, np.nan) for label in labels], .36, label=model)
        axis.set_xticks(x); axis.set_xticklabels(labels)
        axis.set_ylabel('Direct image-hole RMS (px)'); axis.legend(); axis.grid(axis='y', alpha=.2)
        fig.savefig(directory/'image_hole_validation.png', dpi=150)
        plt.close(fig)
        plots.append('image_hole_validation.png')
    scenes = read(evidence/'target_observations.json')['scenes']
    previews = []
    for key, solution in result['metrics']['targets'].items():
        cancel_check()
        scene = next(row for row in scenes if row['lidar'] == solution['lidar'] and row['primary'] == solution['camera'])
        previews.append(projection_preview(project, evidence, scene, solution, directory/('projection_'+key+'.jpg')))
    escape = lambda value: html.escape(str(value))
    body = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>空间标定报告</title>',
            '<style>body{max-width:1120px;margin:32px auto;font:16px/1.7 system-ui;color:#203046}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5df;padding:8px;text-align:left}.note{background:#fff5dc;padding:15px}code{background:#edf2f7;padding:2px 5px}</style>',
            '<h1>空间标定报告</h1><p>设备：'+escape(project['robot_id'])+'；参考传感器：'+escape(result['reference_sensor'])+'</p>',
            '<p>本次结果从项目登记的原始 bag 重新提取棋盘、ArUco角点、雷达孔边界和场景平面。流程依次完成固定内参的相机联合优化、雷视目标优化与外参链组合，最后由参考站姿地面定义坐标轴。</p>',
            '<div class="note">这是工程候选结果。训练残差、同批图像孔、整包留出和共同平面分别检查不同误差，不能视为已获得绝对精度或独立第二次采集验收。点云输入采用项目声明的原生/驱动已变换坐标。</div>',
            '<h2>相机棋盘与留出检查</h2><p>训练完整棋盘对 '+escape(camera.get('training_frames',0))+'；保留验证对 '+escape(camera.get('holdout_frames',0))+'。配对时钟：'+escape(camera.get('sync_method','未请求'))+'。</p>',
            '<p>'+escape(camera.get('identity_validation_limit',''))+'</p>']
    if 'surround_holdout.png' in plots:
        body.append('<img src="surround_holdout.png" alt="各共视录制的训练和留出角点转移误差">')
    body.append('<h2>雷达与相机目标</h2><table><tr><th>连接</th><th>孔中心3D RMS</th><th>推断孔像素RMS</th><th>整包留出数</th></tr>')
    for key, row in result['metrics']['targets'].items():
        metric = row['training'][row['camera']]
        body.append('<tr><td>'+escape(key)+'</td><td>%.3f mm</td><td>%.3f px</td><td>%d</td></tr>' %
                    (metric['rms_3d_mm'], metric['circle_reprojection_rms_px'], len(row['leave_one_bag_out'])))
    body.append('</table><p>表中像素参考由ArUco板姿推断；下面另用图像真实圆孔边界检查，二者分别保留。</p>')
    if 'image_hole_validation.png' in plots:
        body.append('<img src="image_hole_validation.png" alt="直接图像圆孔边界投影误差">')
    body.append('<h2>原始点云重投影</h2><p>彩色点来自原始单帧点云；绿色圆圈为雷达孔中心投影，紫色十字为独立图像边界测得的中心。此处展示同批静态录制，帮助检查对应关系。</p>')
    for row in previews:
        body.append('<figure><img src="'+escape(row['file'])+'" alt="'+escape(row['scene'])+'"><figcaption>'+escape(row['bag'])+'，'+escape(row['scene'])+'，投影原始点 '+str(row['projected_raw_points'])+'</figcaption></figure>')
    ground = result['ground']
    body.append('<h2>地面与共同场景平面</h2><p>参考地面来自 '+escape(ground['bag'])+'，传感器 '+escape(ground['sensor'])+'，拟合RMS %.3f mm。法向转换到参考传感器后用于定义水平轴；不同录制不假定相同地面高度。</p>' % (ground['fit_rms_m']*1000))
    if ground.get('selection') == 'automatic_front_lidar':
        body.append('<p>从已登记的前雷达联合包自动选取地面。<a href="evidence/planes/ground_summary.json">查看取样与地面拟合证据</a></p>')
    body.append('<p>共同场景平面没有用于外参拟合。完整正反、偏移及点到平面误差均保留，未对改善不足的录制隐藏结果。</p>')
    body.append('<h2>复核与证据</h2><p><a href="evidence/target_observations.json">雷视原始观测</a> · <a href="evidence/surround/surround_camera_calibration.json">相机解与指标</a> · <a href="evidence/image_holes/reprojection_validation.json">直接图像孔</a> · <a href="evidence/planes/fixed_transform_validation.json">共同平面</a> · <a href="evidence/planes/shared_patch_validation.json">共同区域</a> · <a href="evidence/input_sha256.json">输入SHA256</a> · <a href="verification.json">残差复算与来源核验</a></p></html>')
    (directory/'index.html').write_text('\n'.join(body))
    return {'report': str(directory/'index.html'), 'plots': plots, 'raw_projections': previews}

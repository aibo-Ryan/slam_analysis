"""Human-readable run report; generated from actual current results."""
import html
from pathlib import Path
from .common import read


def render(project, run_dir, state):
    root = Path(run_dir)
    folder = root/'reports'
    folder.mkdir(parents=True,exist_ok=True)
    def table(headers, rows):
        return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    parts=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>联合标定运行报告</title><style>body{background:#f4f6f9;color:#173247;font:16px/1.7 sans-serif;margin:0}main{max-width:1120px;margin:24px auto;background:white;padding:32px;border-radius:12px}h1{font-size:28px}h2{font-size:21px;border-bottom:1px solid #ddd;padding-bottom:8px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px;border:1px solid #dce4ec}th{background:#edf4f8}a{color:#006b9b}pre{background:#eef3f6;padding:12px;overflow:auto}.note{padding:15px;background:#fff5df;border-left:4px solid #e3ab3d}img{max-width:100%}</style><main><h1>联合标定运行报告</h1>''',
           '<p>设备：'+html.escape(project['robot_id'])+' · 基座：'+html.escape(project['base']['frame_id'])+'</p>',
           '<div class="note">本报告区分原始观测、求解结果、内部验证与独立验收。当前交付为工程候选；成功完成流程不代表毫米级绝对精度或硬件时间同步已经通过验收。</div>']
    parts.append('<h2>执行记录</h2>')
    parts.append(table(['步骤','状态','说明'],[[n,s.get('status','pending'),s.get('message','')] for n,s in state.get('stages',{}).items()]))
    cfg_path=root/'config/calibration.json'
    if cfg_path.exists():
        cfg=read(cfg_path);rows=[]
        for name,s in cfg['sensors'].items():
            rows.append([name,s['frame_id'],', '.join('%.3f'%(v*1000) for v in s['translation_m']),', '.join('%.4f'%v for v in s['rpy_xyz_deg']),s.get('source','')])
        links = [('calibration.yaml','主配置YAML'), ('sensor_static_tf.launch','静态TF'),
                 ('all_pairwise_extrinsics.json','全部两两外参')]
        links = [f'<a href="../config/{name}">{label}</a>' for name,label in links if (cfg_path.parent/name).is_file()]
        parts.append('<h2>当前空间结果</h2><p>'+' · '.join(links)+'</p>')
        parts.append(table(['传感器','源frame','XYZ (mm)','RPY (度)','方法'],rows))
        parts.append('<p>方向为p_base=T_base_sensor×p_sensor，平移单位米。雷达矩阵适用于项目中声明的每话题输入XYZ；静态TF不修改时间戳。IMU加速度从测量中心换算到基座原点需要额外的杆臂补偿。</p>')
    parts.append('<h2>求解与验证证据</h2><ul>')
    for name, label in [('calibration/index.html','空间标定与投影验证'),('time_sync/index.html','动态时间与时钟审计'),('imu_calibration/index.html','IMU旋转、平移依据与验证'),('verification.json','配置与数值一致性检查'),('reference_comparison.json','与指定参考结果的复算比较'),('input_audit.json','原始bag话题与类型检查')]:
        if (folder/name).exists():
            parts.append('<li><a href="'+name+'">'+label+'</a></li>')
    parts.append('</ul>')
    comparison=folder/'reference_comparison.json'
    if comparison.exists():
        c=read(comparison)
        parts.append('<p>参考复算比较：'+html.escape(c['status'])+'；最大旋转差 %.6f°，最大位置差 %.6f mm。参考结果只用于此项比较，不参与求解。</p>'%(c['maximum_rotation_difference_deg'],c['maximum_translation_difference_m']*1000))
    parts.append('<h2>复现条件</h2><p>全部用户输入保存在同一个项目配置。运行使用的配置、输入文件SHA256和方法版本见 <a href="../project_snapshot.yaml">项目快照</a>、<a href="../manifest.json">运行清单</a>。更换数据或参数会生成不同运行目录；不会复用另一个项目的成功状态。</p></main></html>')
    (folder/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    return folder/'index.html'


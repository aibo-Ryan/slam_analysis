# 运行、依赖与验证

## 入口

```bash
cd ~/analysis
./analysis_ui.sh --calibration-project projects/current_rig/project.yaml
/usr/bin/python3 -B -m multi_sensor.workflow check --project projects/current_rig/project.yaml
/usr/bin/python3 -B -m multi_sensor.workflow run --project projects/current_rig/project.yaml
```

GUI 使用 `sys.executable` 启动同一 CLI。默认 `run --stage all`；可选 spatial、dynamic、imu、verify、export；`--force`要求重跑相应阶段。旧 `multi_sensor_calibration.py`/`multi_sensor.cli` 保留 schema=1 兼容入口，不启动新流水线。

## 本机环境

Python `/usr/bin/python3` 3.8.10，numpy 1.24.4，scipy 1.10.1，PyYAML 6.0.3，OpenCV 4.13.0，PyQt5/Qt5，ROS1 rosbag/sensor_msgs，Open3D 0.19。后端离线读bag，无需启动roscore；不自动安装依赖或改ROS工作区。旧FAST/LiDAR工具页仍有各自的外部依赖，新工作台完整流程不调用它们。

数值进程设置 OPENBLAS/OMP 线程数，避免并行前端内部过度开线程。算法源码保持Python3.8兼容。输出中的manifest记录本次输入与方法哈希；ICP可能存在小幅非确定性，不能宣称跨运行逐比特一致。

## 验证命令

```bash
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m unittest discover -s tests -v
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -B tests/validate_workflow_ui.py --resume
```

2026-11-10，53项单元/交互测试通过，日志在 `docs/verification/current_rig/unittest.log`。覆盖既有33项回归、新输入几何门槛、任意ID/非零名义雷达原点、N²导出、内参模型、输入内容寻址、输出破坏检测、原子交付失败恢复，以及真实Qt表单保存、真实ROSbag检查、缺话题失败、实际子进程取消和未完整交付不发布TF。

完整GUI验收另行从真正MainWindow点击“运行全部”，调用未模拟的后端读取14个原始bag。证据位于 `docs/verification/current_rig/`：截图、子进程日志、ui_acceptance.json及重复点击的缓存恢复记录。**以该JSON中的status和实际run_dir为准**；不能以窗口可打开或单元测试代替原始数据验收。该脚本的七路/参考比较断言只适用于本次安装。

原始空间独立回归已复现27组孔中心、149训练/37留出棋盘、98/108独立图像孔；六路结果与既有结果最大差4.82e-7度/1.77e-8米。动态独立回归四相机时移逐值一致，后雷达时移差0.324ms、IMU旋转差0.000818度，后者与ICP细小变化有关。正式UI整流程数值另见实际验收JSON，不把独立模块结果冒充GUI整流程结果。

## 本次真实UI整流程结果

实际MainWindow点击运行，首轮351.84秒完成：空间77.60秒、动态214.00秒、IMU50.47秒；14个原始bag。再次点击9.42秒，核验缓存并重新执行验证，配置SHA256相同。7路外参/49项有向变换通过，最大旋转回归差0.00081870度（IMU），最大平移差1.7658e-8米；这些是重复求解差异，不是绝对精度。

交付187个文件校验和通过，4页HTML的32条本地链接有效。真实xcb桌面窗口已打开，7行结果与TF加载按钮有效；界面文案更新后另复核5项真实交互测试通过。查看[截图与验收入口](verification/current_rig/index.html)。

## 故障定位

- 输入检查失败：查看集中输入中的具体文件、topic、类型、ROI、板规格、旋转提示、机械中心确认；不要复制旧输出绕过。
- 数值失败：看阶段日志及运行目录保留证据。检查板检测、连通图、每条雷视至少三个录制、静止窗口与动态激励。
- 缓存无法复用：检查原始内容、项目参数、代码或保留证据是否改变。参数改变会生成新目录，这是预期行为。
- 验证失败：YAML/JSON/TF/CameraInfo数值不一致或观测源被改会阻止交付；修正输入后重新求解，不修改passed字段。
- 动态平移不可靠：补充激励或选用已确认的机械测量中心；算法不会静默替换用户指定的动态模式。
- 任务取消：GUI等待进程退出，保留取消状态；已有成功delivery不受影响。
- 旧工具页placeholder：查看该页可选依赖，不代表新工作台后端失败。

## 非文档源码基线

实际 Git 顶层为 `/`；本轮只运行 `git -C / status --short --untracked-files=no -- home/abo/analysis`，结果为空。根仓库没有独立的 analysis 提交边界，因此另记录下列维护源码内容哈希；排除 outputs、examples 数值快照、pycache 和第三方构建产物。后续实现会有意改变这些值；它们仅用于证明理解阶段的起点，不是要求长期锁定源码。

<details><summary>2026-11-10 理解阶段起始 SHA256</summary>

```json
{
  "analysis_ui.py": "f89bd90233457857404d81d96a68a65029df5529e6bf3776ce53329bc1cf8779",
  "analysis_ui.sh": "ca21b9c437bfd26ff3830a392a21d615f88d2ea917e14187a546406855ef003e",
  "bag_tool.py": "873b04ce42aa375873785becfd0f15947c86e06be90ddfb7c1f3870272c8b437",
  "cloud_view.py": "aa838ccb67a4d6c2ea8c8380effe4991191c9c3340518c2e2ec8201cfec7f59a",
  "compare_trajectories.py": "e1b7bf66c67f158062441dd08913627a9dbebcea07f23feb1b55d441b57b7311",
  "degeneracy_eval.py": "9a5232d503aec37b07c20a7540e9ec898687035ad12264556eb9fd1b156804a2",
  "degeneracy_gui.py": "5238dba77bdb2f854ff715769944669623b99d54e9695c65b685988c7efdb5e6",
  "eval_map.py": "959a2b1d1f5d22559a5d55af94b49c960d905bc64db4f06ce29b5d94acaadf9d",
  "eval_map.sh": "b451c7a55d2cad175358ad3eb9446c69b9e5f14ab424026bf0d67633a90d7c29",
  "fast_calib_panel.py": "536e946ad088b2f7b49e56242edc022c4be32c8f206c3bea9ada9f72f43ecba4",
  "imu_pitch_calib.py": "8cca96371f58aa458e2287a5b49d37ceeee37db6ba4a2cd88a3b250617ef5ad0",
  "l2l_view.py": "f347afff1591eef9053010bdece2892fde67f32355b074d36b2928df6ba0c88b",
  "lidar2lidar_calib.py": "b22d1750572c55498fc531e6711a8e1096745a72c3977aded1d65c3097bc6edb",
  "mapping_status_to_tum.py": "07eec3344e29b7fd33d454b4bd604086eb56507ca2d03f171a3f4e5488b1517d",
  "mcap_to_rosbag.py": "9b9ce616effdba5d629c46e45849bda0f0b0eb89ad6682bf653cd0a83d2099f0",
  "multi_sensor/__init__.py": "4db4e47285356e6a5e2dcbceabfd21d388d6577a913f6c8285dad0fe0402e790",
  "multi_sensor/bag_audit.py": "b0d344722da9548a0b066d3f9f07baac036af56b343493eaf57191200153504c",
  "multi_sensor/cli.py": "c1b904f518be47e364c7bec0d4daf01108f39b568cbb45fd07bff07c2cc508af",
  "multi_sensor/core.py": "b7373c1f87aaf2ed3f109926008e8193bddf89c307d15f0f0b718e2103d981d6",
  "multi_sensor_calibration.py": "339d8a57ee1ff75551eb9d43293758543accb15bf8ad30a54e6945f81baf5ca5",
  "multi_sensor_calibration_panel.py": "2dcbd1649c7dbb8c3d3bf66ab37bcc1040d58df428879c0982fe03cd77612bf4",
  "pcd_view.py": "bebfe5e7531ec3be2e076a539301b8e935c99a04e07c523223c219fd917ae2db",
  "proj_view.py": "c413a147208a770aabd03b289ce7dbba4e7bad23c9a5cb9157364c09ef95588c",
  "ring_calibration.py": "fc9fc2bb55542534adf69ab8b3faf7d1222274d00578722895856deb5d973be1",
  "ros2_to_rosbag.py": "4bbcfbed5b7f04f369ba3d93d5bf99aae09cf520d71c28353dab3cb661ec3091",
  "sensor_tf_viewer.py": "4d19878a08fc63b9f0d454d425cfc857e242c72581385dd1194f15cd6cf337d7",
  "surround_camera_calib.py": "d1bb780670bf74c4ef05f3234895fff1fcc02129b96cdd9b4cf74934e79f06d4",
  "surround_validation.py": "3538620ceae2bd52ecb7e7aaaae6462435c2f579445c7f85373203f9739e27ac",
  "surround_validation_panel.py": "10d9c08b4d51046c69301b4a688932ba17f653ce1207c37ce728d9681d052247",
  "tests/test_multi_sensor_calibration.py": "5440929754fede935ae84562565f2e5dc0edf232995cd5286dde9b4245bc4516",
  "tests/test_ring_calibration.py": "993fda4252795097b55ccd798f53fc43cac3bf8afb56e00ad91b40624d96fb02",
  "tests/test_surround_validation.py": "2b03bec15903c5badd66f8e61dfd3849046e783bc85ff148d514570e01cd0214",
  "tests/validate_ring_dataset.py": "15138a08b542ddfefef7aef3bfcebbbb733b63cec2b475a990ee586b8adee75b"
}
```

</details>


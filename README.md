# SLAM 分析工具箱

面向 ROS1 数据的 PyQt5 离线桌面工具。可以检查和转换 ROS bag，查看点云与相机投影，比较轨迹，并完成相机、激光雷达与 IMU 的联合标定。

## 启动

在可导入 ROS1 `rosbag`、PyQt5、NumPy、SciPy、OpenCV 和 PyYAML 的 Python 3 环境中，从仓库根目录运行以下命令。

```bash
./analysis_ui.sh
```

多传感器标定也提供命令行入口。新项目可从 [workflow_template.yaml](multi_sensor/examples/workflow_template.yaml) 配置本机的数据路径、传感器、话题和标定板参数。

```bash
python3 -m multi_sensor.workflow --help
python3 -m multi_sensor.workflow check --project /path/to/project.yaml
```

雷达间自动标定页使用本地编译的 C++ 程序。安装 PCL、Eigen3、CMake 和 C++ 编译器后，在仓库根目录构建。

```bash
cmake -S lidar2lidar/auto_calib -B lidar2lidar/auto_calib/build
cmake --build lidar2lidar/auto_calib/build
```

## 测试与文档

```bash
QT_QPA_PLATFORM=offscreen OPENBLAS_NUM_THREADS=1 python3 -B -m unittest discover -s tests -v
```

- [联合标定工作台使用说明](docs/联合标定工作台使用说明.md)
- [运行环境、依赖与验证记录](docs/runtime_and_build.md)
- [模块与任务状态](docs/architecture.md)
- [坐标约定与数据流](docs/data_flow.md)
- [算法与适用范围](docs/core_algorithms.md)

示例工程保留了采集时的路径和传感器配置。重跑实机验收需要对应的原始 bag。雷达间标定组件来自 [OpenCalib](https://github.com/PJLab-ADG/SensorsCalibration)，许可见 [lidar2lidar/LICENSE](lidar2lidar/LICENSE)。

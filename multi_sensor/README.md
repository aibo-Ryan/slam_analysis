# 多传感器联合标定

工具箱第12页“联合标定工作台”从原始 ROS1 bag 完成空间标定、相对 IMU 的时间同步验证、IMU 外参、观测重播验证与交付。全部输入保存在一份 schema=2 项目 YAML。

- [使用说明](../docs/联合标定工作台使用说明.md)
- [架构](../docs/architecture.md)、[算法](../docs/core_algorithms.md)、[运行与验证](../docs/runtime_and_build.md)
- 当前安装：`../projects/current_rig/project.yaml`
- 空模板：`examples/workflow_template.yaml`，或在 UI 点“新建”。

```bash
cd ~/analysis
./analysis_ui.sh --calibration-project projects/current_rig/project.yaml
/usr/bin/python3 -B -m multi_sensor.workflow check --project projects/current_rig/project.yaml
/usr/bin/python3 -B -m multi_sensor.workflow run --project projects/current_rig/project.yaml
```

`workflow/` 是当前 GUI/CLI 共用后端。当前 IMU 使用动态旋转和已确认的机械测量中心平移；时移是诊断结果，不写入静态 TF。成功产物为带证据的工程候选，不等于独立绝对精度验收。

`core.py`、`cli.py`、`bag_audit.py` 及旧模板继续兼容 schema=1 的结果导入/外参图工具，不是新工作台求解入口。`examples/current_machine_reference/` 是旧安装快照，不能作为新机默认外参。

# 软件架构与任务状态

2026-11-10 集成后的实际实现。第12页是 `WorkflowPanel`，从原始 ROS1 bag 执行空间、动态同步、IMU、验证和交付；旧 schema=1 工具保留用于兼容。

| 模块 | 职责 |
|---|---|
| `analysis_ui.py:MainWindow` | 页面容器，接收已验证配置并送入 TF 查看页 |
| `multi_sensor_workflow_panel.py` | 集中表单与同一份 YAML、任务状态、日志和结果表，不包含求解算法 |
| `multi_sensor/workflow/schema.py` | schema=2，输入检查、路径解析、厂家内参读取 |
| `multi_sensor/workflow/__main__.py` | GUI/CLI 共用入口、结构化进度、退出码、协作取消 |
| `multi_sensor/workflow/engine.py` | 原始文件 SHA256、运行身份、阶段依赖、证据校验、断点续跑、原子交付 |
| `multi_sensor/workflow/spatial/` | 原始棋盘、靶标图像/点云观测，固定内参 BA、雷视求解、地面及独立验证 |
| `multi_sensor/workflow/dynamic/` | 原始图像运动、纯雷达里程计、时钟审计、相对 IMU 时移与零时移对照 |
| `multi_sensor/workflow/imu/` | 联合旋转、时移/偏置、分组验证、动态平移诊断与机械平移 |
| `multi_sensor/workflow/export.py` | 基座组合、正逆外参、N²两两外参、静态 TF、CameraInfo 与一致性检查 |
| `multi_sensor/{core,cli,bag_audit}.py` | 旧 schema=1 导入/图/审计兼容工具，不是新工作台后端 |

```mermaid
flowchart LR
 UI[集中输入 project.yaml] -->|QProcess| CLI[multi_sensor.workflow]
 CLI --> E[engine / 运行身份与状态]
 E --> S[原始棋盘与靶标 / 空间求解]
 E --> D[原始动态 bag / 运动与时移]
 S --> I[IMU 外参]
 D --> I
 S --> V[观测重播 / 配置检查 / 可选回归比较]
 D --> V
 I --> V
 V --> O[原子 delivery / 配置与报告]
 O --> R[UI 结果 / TF 查看]
```

## 数据所有权

`project.yaml` 是全部用户输入的唯一来源。表单、传感器表、采集表、详情 YAML 和完整 YAML 是它的不同视图。内参路径非空时以文件为准；手填 K/D 前需清空路径。相对路径以项目文件目录为基准。

执行保存 `project_snapshot.yaml`、`manifest.json`。运行目录由项目参数、原始输入内容及后端源码 SHA256 确定。`verification.reference_bundle` 只在求解后比较，不参与任何数值求解；新设备使用空模板。

## 进程、取消与恢复

Qt 用当前解释器的 QProcess 启动 `python -B -m multi_sensor.workflow`，GUI 只消费日志和状态。运行期间锁定输入，避免参数快照和界面不一致。CLI 创建进程组，取消先协作退出，超时终止整组；输入检查、失败、取消不会触发标定成功信号。

持久阶段为 inputs、spatial、dynamic、imu、verify、export；按项目配置省略不需要的动态/IMU阶段。CLI 可执行单阶段，IMU 自动补齐依赖，验证和交付要求上游完成。

| 事件 | 行为 |
|---|---|
| 参数、输入内容或算法源码变化 | 建立新的运行身份 |
| 已完成求解且证据哈希匹配 | 明示复用已核验阶段 |
| 求解阶段重跑 | 依赖的 IMU、验证和交付置为待执行 |
| 每次运行到验证阶段 | 重播观测残差、检查全部配置、读取当前参考；验证不跳过 |
| 证据或输出被改 | 缓存失效或验证失败，不发布成功 |
| GUI 修改输入 | 清除旧结果的可发布状态 |
| 失败/取消 | 保留日志和状态，不覆盖已成功交付 |

导出先写临时目录，再原子替换 delivery；失败恢复上次交付。交付包含配置、报告、参数快照、方法/输入哈希及逐文件校验和，排除大型前端缓存。归档状态去除自身交付的哈希引用，避免 checksum 自引用。

## 边界

离线读取 bag，不启动 ROS 节点、不修改消息时间戳、不发布 TF。相机和雷达 ID/数量可变，但空间观测图必须可解且连通；每项目支持一个参考 IMU。独立精度验收与内部一致性分开表达。

参见 [数据流](data_flow.md)、[算法](core_algorithms.md)、[运行与验证](runtime_and_build.md)、[使用说明](联合标定工作台使用说明.md)。

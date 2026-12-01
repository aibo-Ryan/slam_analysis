# 原始数据、坐标与结果流

本文对应 2026-11-10 已集成的 schema 2 实现。新入口已经能从原始 ROS1 bag 提取空间、动态时间和 IMU 标定观测，调用求解器并导出结果；不是旧结果导入器。数学与验证边界见 [core_algorithms.md](core_algorithms.md)。

## 入口与统一配置

`analysis_ui.py` 的联合标定页现在使用 [WorkflowPanel](../multi_sensor_workflow_panel.py)。页面维护一份 schema 2 YAML，保存后通过 `QProcess` 调用同一套 CLI：

```bash
cd /home/abo/analysis
/usr/bin/python3 -B -m multi_sensor.workflow check --project project.yaml
/usr/bin/python3 -B -m multi_sensor.workflow run --project project.yaml --stage all
```

`run --stage` 还支持 `spatial`、`dynamic`、`imu`、`verify`、`export`；`--force` 重新执行选定步骤。UI 接收子进程的进度事件、日志和阶段状态，取消信号传到计算循环。标定计算不在 UI 线程执行。UI 的“载入 TF 页”读取当前配置供查看；导出的 launch 文件不会自行启动 ROS publisher。

[schema.py](../multi_sensor/workflow/schema.py) 负责配置归一化、内参导入与输入校验，[engine.py](../multi_sensor/workflow/engine.py) 负责执行顺序。`equidistant` 归一化为内部 `fisheye`；相对文件路径按项目文件所在目录解析。相机内参来自项目中的 K/D 或声明的内参文件，保持固定，不从旧标定结果偷偷补齐。

| 配置区域 | 内容与消费者 |
|---|---|
| `sensors.<任意ID>` | `kind`、`enabled`、topic、frame；相机 K/D/model/image_size；雷达 `input_coordinates`、`native_origin_in_input_m`；按 kind 选传感器，不绑定四台相机的名称 |
| `data.surround` | bag、两台共视相机、采样设置；生成棋盘观测并求相机图 |
| `data.targets` | bag、雷达/相机、采样位置、ROI 或粗略搜索提示；生成标记角点和雷达孔观测 |
| `data.dynamic` | 一组或多组 `{id, bag}`；每段独立计算有效时移，IMU 可检查跨录制旋转一致性 |
| `boards` | 棋盘内角点数/格长，孔板孔距/孔径、标记尺寸/编号/字典；长度单位米 |
| `base` | 参考传感器、前向轴、参考站姿地面、原点模式和机械锚点 |
| `imu` | 是否计算 IMU、机械或动态平移模式、测量中心及确认状态 |
| `options.spatial/dynamic/imu` | 三个后端 `defaults()` 与项目覆盖值合并；未知参数在入口拒绝 |
| `verification` | 可选参考交付及回归容差；仅比较结果，不进入观测提取或求解 |

目前动态计算要求恰好一个启用的参考 IMU，且至少启用一台相机或雷达；IMU 旋转还要求这些源已具有当前项目的空间链。动态平移的可靠候选要求至少两路雷达的独立诊断通过，只有一路时不会冒充已确认平移。schema 校验还检查 topic/frame 唯一性、图连通条件、内参、板尺寸和基座输入；检查 bag 时核对真实话题类型和首帧点云字段。

## 阶段依赖

```mermaid
flowchart TD
    UI[UI / 同一份项目 YAML] --> S[schema 2 归一化与原始文件检查]
    S --> E[engine: 输入与源码指纹 / 运行状态]
    E --> A[空间原始观测提取与求解]
    A --> G[相对传感器图 + 参考地面]
    G --> B[base 定义与六路空间配置]
    E --> D[动态 bag: 时钟审计 / 背景运动 / 纯雷达轨迹]
    D --> T[逐会话时间结果 + 保留运动观测]
    B --> I[共同 IMU 旋转 + 平移诊断 / 机械中心]
    T --> I
    I --> C[加入 IMU 后重导出空间配置]
    A --> V[观测残差复算 / 来源哈希 / 配置一致性]
    T --> V
    C --> V
    V --> P[HTML 报告与 delivery 交付]
    R[可选参考交付] --> V
```

`dynamic` 阶段可独立运行，只需要项目内参和原始动态数据；它不读取空间 `config/calibration.json`。`imu` 阶段才把各源运动通过固定空间链表达成 base 坐标。默认 `all` 顺序为 inputs → spatial → dynamic → imu → verify → export，未请求动态或 IMU 时跳过相应步骤。`imu` 入口会先安排空间、动态前置步骤；`verify` 不会偷偷补做缺失的求解。

## 从 bag 到数值观测

| 阶段 | 实际处理 | 主要保留结果 |
|---|---|---|
| `spatial.surround` | 原始图像配对、棋盘角点、训练/留出划分、固定内参 BA | `evidence/surround/` 的角点、相机解、逐包留出与转移重投影 |
| `spatial.targets` | 标记角点/PnP；同一静态目标附近多扫描点云、平面和孔边界；孔对应与联合目标优化 | `target_observations.json`、场景图片/孔观测、雷视结果 |
| `spatial.image_holes/planes` | 直接图像孔边界、地面与共同场景平面的独立测量；固定外参评估 | 图像孔验证、地面法向、共同平面与共享区域验证 |
| `dynamic.raw` | 全包有 header 消息的整数纳秒 header/record/seq 审计；原始 gyro/accel；真实逐点时间和点云缓存；每台相机的背景转动 | 时钟 CSV/NPZ、MCU 证据、原始 IMU、相机 intervals/运动 NPZ |
| `dynamic.odometry` | 每路雷达独立局部图 ICP；上一雷达运动或上一轮雷达轨迹去畸变，完全不读取 IMU | 各轮轨迹；最终轨迹、有效运动区间和质量分数 |
| `dynamic.*_fit` | 源运动与原始 gyro 的旋转/偏置/时移匹配；精确 SO(3) 复核 | 逐源时间候选、零时移对照、条件分段/重采样诊断、运动匹配图 |
| `imu.rotation` | 从原始观测重新初始化独立旋转和共同旋转；联合 bias/逐源 lag；有清除带的联合时间留出 | `rotation.json`、积分分辨率敏感性和一致性图 |
| `imu.translation` | 原始加速度与独立雷达轨迹的刚体积分方程；重力/bias/杆臂分离和稳定性诊断 | `translation.json`，不可靠自由平移明确标为不可采用 |

空间默认按 bag record 时间配对静态共视图像，容差 45 ms、抽样间隔约 0.95 s；项目也可选择 header。该选择只用于这些空间观测，不能证明曝光同步。动态相机匹配使用图像 header；雷达动态参考时间为有限点实际 timestamp 的最小值和最大值中点，不用消息到达时刻或数组最后一点代替。

逐点时间按真实字段 offset、datatype、endianness、`point_step/row_step` 解码；动态阶段可声明字段、单位比例和绝对秒/相对 header 语义。先判断时间语义，再保存扫描内 float64 相对时间。相机按声明模型去畸变；不支持的模型/编码、尺寸不符或时间回跳直接报错。

## 空间坐标契约

所有新模块采用齐次列向量，平移单位米：

```text
p_target = T_target_source @ p_source
T_base_sensor = T_base_reference @ T_reference_sensor
T_A_B = inverse(T_base_A) @ T_base_B
```

四元数顺序 xyzw；RPY 为 SciPy 固定轴 xyz 角，单位度。相机坐标为光学 x 向右、y 向下、z 向前；IMU 旋转针对 bag 中实际发布的消息轴。点云按所选 topic 的实际 input XYZ 使用，`input_coordinates` 声明不会再次给点云乘 driver 外参。多个话题即使消息 frame 字符串相同，也仍按独立传感器 ID/topic 区分，不能凭字符串认定两点云在同一物理坐标系。

`native_origin_in_input_m` 表示物理雷达原点在当前 input 坐标中的位置；它用于基座中心定义，不是第二次变换点云的指令。`input_coordinates: native` 归一化为原点 `[0,0,0]`；driver 已变换的输入需填写真实原点依据。

[export.base_transform](../multi_sensor/workflow/export.py) 用参考地面法向确定 z，将配置前向投影到地面得到 x，再以右手规则得到 y。原点先按显式平移或机械锚点均值建立；`lidar_x_midpoint` 模式再只沿 X 平移，使两台名义物理雷达原点的纵向均值为零。Y/Z 保留原机械锚点，不能称为两雷达三维中心。

导出的 `T_base_mechanical_reference` 是该机械参考到新基座的转换；当前实现仅保存原点变化，延续“名义机械板轴与参考站姿 base 轴对齐”的近似，没有独立测得的机械板倾角。机械 IMU 中心由此矩阵转换，不把本次安装的 144 mm/8.8 mm 尺寸硬编码到通用计算中。

## 时间与 IMU 来源契约

逐源有效时移的符号统一为：

```text
t_IMU_label(同一运动事件) = t_sensor_label + delta_sensor
```

要把该源放进 IMU 标签域，给该源加 delta；要把 IMU 放进某一指定传感器域，给 IMU 减该源 delta，不能两边同时补偿。每个动态会话分别保存自己的 lag；主会话默认第一条，也可通过 `primary_session` 指定。附加会话保存独立求解和旋转比较，不强行合并成一个全局硬件延时。

header−record、相机标签相位或 MCU `valid=true` 只能描述时钟/传输证据，不等于采样同步。主报告同时保留零时移残差对照；相机优先使用零时移下重拟合 R/bias 的对照，雷达使用相同 R/bias 的精确零时移回放。改善不足 5% 标为 `near_zero_or_weakly_identified`，这是工程诊断规则，不是置信区间或硬件精度阈值。

IMU 空间主结果明确区分动态旋转与平移来源。机械模式需要已确认测量中心；动态模式只有可靠性诊断通过才给可导出的 T。动态平移失败时 `T_base_imu=None`，engine 阻止导出，不替换为零或机械值。加速度/角速度分量乘 R；换算加速度测量位置还需角加速度和向心杆臂项，不能给加速度直接添加平移向量。

## 运行目录、复用与交付

```text
output_dir/
  latest_run.json
  run_<配置+原始输入SHA256+workflow源码SHA256指纹>/
    project_snapshot.yaml, manifest.json, workflow_state.json
    spatial_result.json
    config/                 # calibration JSON/YAML、逆变换、两两外参、TF、camera_info
    reports/calibration/    # 原始空间观测包、结果、复算与图
    reports/time_sync/      # 原始动态观测、时钟/时间报告、sessions/
    reports/imu_calibration/# rotation、translation、solution、独立检查、sessions/
    work/                   # 临时线性问题等
    delivery/               # 验证完成后的自包含配置/报告快照
```

engine 保存输入内容与源码指纹，只有阶段状态完成且保留证据逐文件哈希一致才复用结果。大逐扫描 `cache` 不进入阶段证据清单；最终 motion、IMU、拟合和验证需要的数值观测仍受保护。上游重跑会使依赖它的 IMU、verify、export 状态失效。缓存复用表示同一输入与方法的完整证据复用，不是把冻结旧结果冒充原始数据重算。

“验证”除了 JSON/YAML/逆矩阵/四元数/两两链/TF/camera_info 一致性，还调用三阶段 `verify()`：重算棋盘/目标残差、相机和雷达 gyro 残差、IMU gyro 与加速度刚体方程，并核对来源。验证不重新优化位姿，也不每次重哈希所有多 GB 原包；原包 SHA256 已记入运行清单。数值复算通过不升级成独立绝对精度验收。

schema 2 导出包含 calibration JSON/YAML、`reference_extrinsics.json`、`all_pairwise_extrinsics.json`、静态 TF launch 和各相机 camera_info。`delivery` 先写临时目录，再以目录重命名替换；保留报告、观测、项目/输入清单与总校验和，排除大逐扫描 cache、日志、`__pycache__` 和 work。交付状态快照去除缓存账本中的 evidence 字段，避免总校验和自引用。原始 bag 不修改、不复制进交付，静态 TF 不改变时间戳。

## schema 1 兼容路径

旧 [multi_sensor_calibration.py](../multi_sensor_calibration.py) → `multi_sensor.cli/core` 继续支持 schema 1 的结果导入、手工边、BFS 刚体图审核、前 N 条 bag 审计和旧交付适配器；旧 `MultiSensorPanel` 源码也保留。schema 2 新页拒绝把 v1 项目当作原始求解项目使用，需另建/填写 v2 配置。旧 Tab9 环视和 FAST-Calib 外部工作区入口也保留，但新 workflow 的 raw 空间阶段直接调用自身实现，不调用它们代替本次完整计算。

v1 `export_bundle` 的 Super-LIO/`airy.yaml` 和固定列优先旋转适配属于旧路径；不能据此声称 schema 2 当前导出也会生成该适配文件。`examples/current_machine_reference` 与可选 `verification.reference_bundle` 仅作历史/回归资料，不是新求解器的观测输入或初始真值。

# 已集成的标定算法与证据边界

本文描述 2026-11-10 的 [schema 2 workflow](../multi_sensor/workflow/)，包括真正从原始 bag 开始的空间、动态时间、IMU 求解和残差验证。输入/产物流与 v1 兼容说明见 [data_flow.md](data_flow.md)。本流程分阶段拟合并组合空间图，不是一次共同优化全部雷达、相机和 IMU 的完整全局 BA。

## 统一约定

`p_target = T_target_source @ p_source`，齐次列向量、平移米；四元数 xyzw，RPY 为固定轴 xyz 度。相对 body 转动为 `R_world_source(t0).T @ R_world_source(t1)`。时间偏移 `delta` 满足 `t_IMU_label(同事件) = t_source_label + delta`；它是运动模型下的会话有效时移，不自动等同于硬件曝光/发射延迟。

输入点云 XYZ 按原 topic 已发布的坐标使用；不隐式补乘 driver 安装变换。机械搜索提示和真实拟合观测、参考回归输出和拟合输入必须区分。当前模板的厂家 K/D 固定，不联合估计内参；内参错误会进入外参和时间拟合的系统误差。

## 相机棋盘图与固定内参 BA

实现：[spatial/surround.py](../multi_sensor/workflow/spatial/surround.py)、模型投影/PnP 在 [spatial/common.py](../multi_sensor/workflow/spatial/common.py)。共视图由配置的相机对组成，传感器数量和 ID 可变。

1. 原始图像按配置的 record/header 时间配对、抽样和检测完整棋盘；支持原先的 classic 棋盘检测 fallback。默认图像检测缩放 0.6、配对容差 45 ms、抽样间隔 0.95 s，每五对留一对。
2. 每幅图固定 K/D 做模型感知 PnP；目标棋盘编号尝试正序/逆序。默认用训练图像形成离散编号共识，至少五个完整对。`identity_consensus=all` 可复现原参考安装，但留出图像参与了离散编号选择，其验证不能称为完全隔离。
3. 普通相机用固定内参 `stereoCalibrate` 初始化边；含 fisheye 的边用模型感知 PnP 相对位姿的旋转均值/平移中位数初始化。锚定一台配置相机，其他相机和每帧棋盘都用 6D 位姿参数化。
4. 全图 BA 最小化两幅图的像素重投影误差，使用 SciPy 稀疏 Jacobian、`soft_l1`、默认 `f_scale=1.5 px`、最多 100 次评估。内参不进入优化变量。
5. 留出评估将一幅图的棋盘姿态传到另一相机，报告双向转移重投影误差；另做逐 bag 留出。若排除一包后图断开，记录 `disconnected_remaining_graph`，不伪造可比较的该折结果。

配对和棋盘训练/留出评估检查空间几何，不能认证相机曝光同步。`identity_consensus=training` 是通用默认；当前原安装回归配置保留 `all` 时，报告明确记录共享图像的限制。

## 标记角点与多扫描雷达孔联合优化

实现：[spatial/targets.py](../multi_sensor/workflow/spatial/targets.py)。板几何来自 `boards.target`，默认四个孔中心距 0.5×0.4 m、孔半径 0.12 m、标记边长 0.16 m。实际板参数和字典/编号由项目提供。

每个静态目标采样先从图像检测所需 ArUco 标记及角点，再通过 PnP 估计板的大致位置。粗略安装旋转/相机原点提示只用来确定搜索 ROI、方向和离散对应门限，不作为优化残差中的“已知外参”。雷达在采样时刻附近默认 ±1 s 多扫描累积，提取板平面，在平面上寻找四个空圆盘、边界扇区和鲁棒圆；输出实测孔中心、半径、间距偏差与质量信息。

孔对应枚举 24 个排列，交替更新跨场景对应与刚体变换，用粗旋转方向作宽门限。随后共同优化该雷视变换和各场景板位姿：

```text
r_center = (T_input_board · hole_board − measured_hole_input) / 0.01 m
r_marker = (project(T_camera_input · T_input_board · marker_board) − measured_pixel) / 0.7 px
```

默认 `soft_l1`、`f_scale=2`、最多 160 次评估；至少两个不同录制才能拟合，目标数据常用至少三包以开展逐包留出。归一化中心与像素残差的联合代价不是纯毫米或纯像素误差；报告另列实际 3D RMS 和像素指标。

目标拟合报告中的 `circle_reprojection_rms_px` 以标记 PnP 推导的孔像素为参考，不是直接看见孔边界的测量。独立的 [image_holes.py](../multi_sensor/workflow/spatial/image_holes.py) 在原图提孔边界、回到板平面拟合圆，覆盖度/半径/边界残差门限通过后，固定已求外参评估投影；没有检测到的孔保留失败统计，不当作零误差。

## 传感器图、地面与基座

相机图边与各雷视边通过 `graph_poses` 组成 `T_reference_sensor`。图组合使用可达路径，不对全部边做另一次概率融合或全局非线性优化。独立边的闭环差超过默认 2° 或 0.05 m 时失败；这些是工程门限，不是厂家精度。

[planes.py](../multi_sensor/workflow/spatial/planes.py) 对配置 ROI 做点云 RANSAC/SVD，用交替、互不重叠的拟合点和评估点报告平面误差。地面法向按配置的物理雷达原点定向，参考录制的一帧法向定义站姿水平轴；不同包的地面高度/姿态允许变化，不假定机器人恒高。共同场景平面和可选共享区域只在固定传感器外参下评估，不借它们再次拟合外参。

[export.base_transform](../multi_sensor/workflow/export.py) 的轴定义为：将配置前向在地面平面上投影并归一化为 x，法向为 z，`y=z×x`。平移来自显式配置或机械锚点均值；`lidar_x_midpoint` 再只把两台物理雷达原点的 X 均值移到零。该原点不是三维中点；Y/Z 和名义机械板轴的近似要随结果保存。

## 动态原始观测与时间匹配

实现位于 [dynamic/](../multi_sensor/workflow/dynamic/)，不是从历史 NPZ 读取冻结运动当作 raw 运行。

| 环节 | 默认算法 |
|---|---|
| 时钟审计 | 全包 header/record/seq 以整数纳秒保留；消息计数、回跳/重复、相机标签相位、接收配对、MCU PPS/GPRMC 与逐点时间语义分别记录 |
| 相机运动 | JPEG 半分辨率灰度，GFTT 最多 900 点、双向 LK，迭代去畸变，essential RANSAC 与 recoverPose；场景转动取逆得到机体转动；同时保留 homography 近似诊断 |
| 雷达初始缓存 | 有限 XYZ/真实逐点时间 min/max 中点；范围 0.7–25 m；0.10 m voxel，保留 float64 扫描内时间 |
| 独立雷达轨迹 | Open3D 点到平面 ICP，0.18 m 几何、七关键帧局部图、Huber 0.08，0.7/0.3/0.15 m 对应距离，迭代 20/20/15 |
| 去畸变 | 第 0 轮用上一段雷达恒定 twist；第 1–3 轮使用上一轮雷达轨迹的旋转/平移插值。配准与去畸变均不读 IMU |
| 时移 | 先按区间平均 gyro 扫 lag、自由旋转/bias，再以 20 步中点 SO(3) 积分拟合 lag/旋转/bias；相机默认 ±1.5 s，雷达 ±0.5 s |

预测相对转动为 `R_source_imu · Π Exp((gyro−bias)·dt) · R_source_imu.T`；残差为观测与预测 SO(3) 相对误差的 rotvec 除以区间时长。雷达使用绝对中心有限差分，避免零初始时移导致相对步长导数失效。观测率的区间筛选默认自适应，用户也可显式配置。

零时移对照与识别强弱一起输出。相机对照优先在零 lag 重新拟合 R/bias；雷达对照固定最佳 R/bias，只把 lag 改为零。默认改善不足 5% 归为 `near_zero_or_weakly_identified`。本安装前雷达最佳约 +2.9 ms，但相对零只改善约 0.19%，不能当作已精确识别的非零延迟。多源运动曲线是保留观测与 gyro 的可视对照，不引入新的拟合。

原时间模型的逐段/重采样结果是条件内部诊断；旧式 midpoint 分段在边界可共享端点图像或 gyro 片段，报告已明确标为 non-purged。曝光/rolling shutter、图像视差、ICP/deskew、IMU 滤波与时间标签语义没有被分离；MCU 时间状态有效也不能代替采样事件对齐证明。

## 共同 IMU 旋转、bias 与各源 lag

实现：[imu/rotation.py](../multi_sensor/workflow/imu/rotation.py)。每个相机或雷达先用当前空间旋转，把独立观测转动通过共轭变到 base。共同模型为：

```text
observed_base = R_base_source · observed_source · R_base_source.T
predicted_base = R_base_imu · integrated_raw_gyro(lag, bias) · R_base_imu.T
residual = Log(observed_base.T · predicted_base) / interval_duration
```

从新 lag 网格/Wahba 初始化每源旋转，继而联合求一个 `R_base_imu`、一个 gyro bias 和每源 lag。不会直接把旧时间拟合中的 nuisance 旋转当作完成的新 IMU 外参。gyro bias 约定为 `gyro_true = gyro_measured − bias`。残差先乘 `sqrt(mean(N_source)/N_source)` 做区间数归一化，再经过 `soft_l1`、分量尺度 0.03 rad/s；不能称为精确等总鲁棒权重。

验证包括独立源差异、相机/雷达组差异、排除单源和联合三段时间留出。联合时间留出丢弃所有与测试时间块及其至少 ±0.20 s 缓冲相交的训练完整区间，并记录拟合 lag 后的 gyro 区间间隔。各源单独的原 midpoint 分段只保留为非清除的内部诊断。排除源评分中的该源 lag 来自其自身全数据拟合，因此只验证旋转迁移，不是完整未知时移的跨源泛化。

旋转 Jacobian 在投影消去 bias/lag 后报告奇异值与条件数。参考安装的奇异值约 `[17.541,16.969,4.029]`、条件数 4.35，说明存在可用三轴信息，但主要 yaw 运动使部分方向较弱。六路独立旋转最大差约 1.485°、相机组和雷达组约 0.896°；联合有清除带时间留出最大约 0.188°。内部留出稳定不能把近 1° 的跨源系统差抹掉。

20/40/80 步积分收敛诊断保留主解；参考解改为 80 步重拟合只改变约 0.00848°。主旋转可作为工程候选，不能据此宣称亚度绝对安装精度或完整六自由度运动标定。

## IMU 平移与独立静止检查

[imu/translation.py](../multi_sensor/workflow/imu/translation.py) 采用三角窗的刚体积分式。设 `r` 是 base 原点到 IMU 测量中心、用 base 轴表达的向量，半窗长 h：

```text
D²_h p_world_base + D²_h R_world_base · r
  = integral[-h,h] (h−|tau|) R_world_imu · (f_imu−bias_accel) d_tau
    + h² g_world
```

`D²_h R` 已包含角加速度和向心项，无需对角速度再数值求导。默认 h 为 0.25/0.4/0.6/0.8 s，中心步长 0.2 s；同时估计 r、世界重力和加速度 bias 共九个变量，用鲁棒加权最小二乘。约束重力模长只作敏感性检查，不把加速度 bias 假定为零。

自由平移诊断检查矩阵秩、时间块 bootstrap、不同窗宽/平滑/插值/lag/旋转、分段及清除重叠窗口后的留出。原工程 gate 包括秩 9、各轴 bootstrap 半宽不超过 20 mm、模型/分段变化不超过 20 mm、重力模长差小于 0.3 m/s²、bias 模长小于 0.5 m/s²；wrapper 还要求至少两路雷达通过且杆臂彼此一致，默认 20 mm。满秩可能来自位姿噪声，窄条件 bootstrap 也不能消除模型系统误差；近似平面运动中重力、bias 与杆臂仍可能混淆。

机械模式仅使用已确认的测量中心，经 `T_base_mechanical_reference` 转到当前 base。动态诊断不可靠不妨碍明确标注来源的机械候选；用户选择动态平移而诊断失败时，结果无可导出 T，engine 阻断后续导出，不采用零或机械后备值。

有地面证据和 `sensor/bag_path/record_stamp/normal` 时，wrapper 原始读取独立静态包的 IMU，在 ±0.5 s 接收窗口比较旋转后的平均比力与对应 input 法向，排除动态拟合 bag 和明显运动窗口。该检查不进入拟合；无匹配证据则标记不可用。未测地面坡度和加速度 bias 限制其含义，它不验证 yaw 或平移。

## 复算验证与可重复性

`engine` 的 verify 先要求前置阶段及其证据完整，再执行 schema 2 配置一致性和三个后端 `verify()`。空间复算训练/留出棋盘转移和目标孔残差；时间复算各源精确 SO(3) residual；IMU 复算共同旋转、加速度刚体方程和实际导出的 T。来源快照与数值观测受 SHA256 保护；IMU 空间来源只绑定实际使用的源 R/frame/topic，新增 IMU 不会因整个配置文件变化破坏复核。

验证不会重优化观测。原始大包的 SHA256 在创建运行时保存，轻量验证主要检查保留观测/参数/结果，而不每次重读所有原包。配置 JSON/YAML、逆变换、xyzw、RPY、两两链、camera_info 和 TF 的代数一致性也检查，但不能单独证明外参准确。

可选参考交付只在求解完成后做回归比较；不匹配时按配置记录 different 或阻断交付。它不是初值、正则先验或真值。结果和报告仍保留 `independent_absolute_accuracy_accepted=False`。

## 已完成的原始数据回归

以下为移植验证记录，不是通用设备的精度承诺。空间回归从原始静态包开始；动态回归的空间链作为明确给定输入，用于隔离动态/IMU 移植误差，运动和 gyro 均从原始 `dynamic_data.bag` 重建。

| 回归项目 | 实测结果 |
|---|---|
| 空间目标/孔提取 | 27 个目标场景，多扫描实测孔中心相对原保留观测逐值最大差 0 |
| 空间环视 | 186 完整共视对，149 训练/37 留出；训练点 RMS 0.16410696 px |
| 直接图像孔/地面 | 98/108 孔成功；参考地面 normal 逐值差 0 |
| 六路空间外参对原正式交付 | 最大旋转差 4.82×10⁻⁷°、平移差 1.77×10⁻⁸ m；前/后目标 3D RMS 10.7068/14.1679 mm |
| 四相机有效 lag | +24.3928191161、+22.8828696433、+24.0760930456、+23.3393859177 ms，四路相对原结果逐值一致 |
| 前雷达 lag | +2.9165836333 ms，相对原结果约 2.3×10⁻¹³ s；零时移改善约 0.187%，仍为弱识别 |
| 后雷达 lag | 本次 +16.3362296426 ms，原 +16.0118575940 ms，变化 0.324372 ms |
| 共同 IMU 旋转 | 相对原解旋转角变化 0.00081846°；机械平移仍由显式测量输入给定 |
| 动态/IMU耗时 | 40.464 s、2.49 GB bag，四相机双雷达动态约 164.47 s，IMU 含双雷达平移诊断约 45.47 s；依机器/线程/数据变化，不含完整空间首轮耗时 |
| 通用 ID 子集 | `camera_front_test/lidar_front_test/gyro_ref` 的单相机单雷达原始运行通过，动态约 106.5 s，IMU 约 12.2 s |

Open3D 多线程 ICP 及其局部图/对应阈值不保证跨执行逐位确定性。本次后雷达最终纯雷达轨迹相对原结果最多变化约 3.72 mm、0.0366°，相应 lag 变化约 0.324 ms；该变化小于原分段/模型不确定性，但不能写成每个浮点数完全复现。四相机和前雷达几乎逐值复现，也不能据此将所有模型误差称为零。

这批回归证明原始前端、数值求解与新集成保持了既有方法/工程精度。它仍使用同批采集的留出、不同观测形式和模型诊断，没有增加新会话的独立绝对计量验收。测试记录中的角点/孔 RMS、清除带留出、跨源系统差和参考数值差应分别解释，不能合并为一个“联合标定精度”。

## schema 1 与旧工具的算法位置

`multi_sensor/core.py` 仍提供 v1 的矩阵校验、BFS 图审核、结果导入和旧导出；它本身不启动 LI-Init、GRIL 或本次 raw 优化。`multi_sensor/bag_audit.py` 仍是每话题前 N 条的字段/时间抽样，不是新动态时移求解。旧 Tab9 `ring_calibration.py`、FAST-Calib 包装和 `imu_pitch_calib.py` 分别保留原职责，不能与 schema 2 的原始空间链、六路共同 IMU 旋转混为同一条调用链。

# FAST-Calib 板面旋转问题修复说明

日期：2026-10-22  
项目：融合感知平台多传感器联合标定  
适用版本：本机 `/home/abo/ros_workspace/fast_calib_ws` 中的 ROS1 FAST-Calib 工作空间

## 1. 修复结论

本次修复了 **LiDAR 标定板平面旋转时，旋转轴未经归一化就传入 `Eigen::AngleAxisd`** 的问题。该问题会使本应保持尺寸的刚性旋转产生缩放及对齐误差，导致部分倾斜板取样虽然检测到了四个圆孔，仍因几何尺寸检查不通过而被拒绝。

修复已同步到原工作空间的源码，并重新编译了实际使用的 `fast_calib` 可执行文件。相同输入回归中，圆孔提取通过数由 **10/18 提升到 16/18**；其中六个原本失败的前向取样全部恢复。

这里的 18 个取样来自 **6 段原始 bag，每段取 3 个时间窗口**，不是 18 个独立板姿态。仍有两个后向取样未通过几何检查，不能将本次修复理解为解决了所有圆孔提取问题。

本说明描述的是本地版本中已确认的问题，不据此断言 FAST-Calib 所有版本均存在同样问题。

## 2. 修改位置与内容

修改文件：[lidar_detect.hpp](/home/abo/ros_workspace/fast_calib_ws/src/FAST-Calib/src/lidar_detect.hpp)

| 处理路径 | 函数 | 修改位置（当前源码） | 内容 |
|---|---|---|---|
| 机械雷达圆孔提取 | `detect_mech_lidar` | 约第 182～186 行 | 修复边缘点旋转到拟合平面时的旋转矩阵 `R_align` |
| 固态雷达/通用边界提取 | `detect_solid_lidar` | 约第 413～416 行 | 修复平面点云旋转时的旋转矩阵 `R` |

本机机械雷达提取失败后会尝试通用边界提取路径，因此两处均进行了修复。行号可能随源码后续编辑变化，精确变更见 [source_fix.diff](calibration_runs/20261022_fastcalib_workspace_fix/source_fix.diff)。

### 修复前

两条路径均采用以下写法，仅结果变量名不同：

```cpp
Eigen::Vector3d z_axis(0, 0, 1);
Eigen::Vector3d axis = normal.cross(z_axis);
double angle = acos(normal.dot(z_axis));

Eigen::AngleAxisd rotation(angle, axis);
Eigen::Matrix3d R_align = rotation.toRotationMatrix();
```

当 `normal` 和 `z_axis` 均为单位向量，夹角为 θ 时：

```text
||normal × z_axis|| = |sin(θ)|
```

因此，叉乘得到的 `axis` 通常不是单位向量。Eigen 的 `AngleAxis` 要求输入轴为单位向量，构造函数不会自动替调用者完成这一步。原写法得到的矩阵可能不满足刚性旋转所需的 `RᵀR = I`、`det(R) = 1`，从而改变点间距离。

此外，当法向与目标方向平行或反平行时，叉乘轴为零；直接对叉乘轴做归一化还需要处理这些特殊情况。

### 修复后

机械雷达路径：

```cpp
Eigen::Vector3d z_axis(0, 0, 1);
Eigen::Matrix3d R_align =
    Eigen::Quaterniond::FromTwoVectors(normal, z_axis).toRotationMatrix();
```

固态雷达/通用边界路径：

```cpp
Eigen::Vector3d z_axis(0, 0, 1);
Eigen::Matrix3d R =
    Eigen::Quaterniond::FromTwoVectors(normal, z_axis).toRotationMatrix();
```

`FromTwoVectors` 直接构造把板面法向旋转到目标 z 方向的刚性旋转，避免手工使用非单位轴，并处理非零法向的平行、反平行情形。输入法向仍须来自有效的平面拟合；本次没有扩展无效或零法向的异常处理。

## 3. 故障表现与定位依据

典型取样：`front-lidar-camera-2026-10-22-02-28-05_sample1`。

该取样的日志显示：

1. 相机侧成功识别标定板并得到四个圆心。
2. 雷达机械提取路径检测到了四个圆，每圆约有 10～12 个边缘内点。
3. 随后出现 `Unable to find a candidate set that matches target's geometry`。
4. 回退边界提取路径也未形成有效的四孔集合，最终跳过外参求解。

依据该取样拟合的板面法向复算，板面相对雷达 z 方向约倾斜 **26.5°**。原写法构成的矩阵奇异值约为 **0.916**，已经包含明显缩放；随后取平面二维坐标又会受到未正确对齐的影响。

该取样日志中的四圆心给出的矩形边长约为：

```text
长边：452～461 mm
短边：357～364 mm
```

与配置中的 **500×400 mm** 圆心间距相比，部分边长偏差超出了源码的 **8% 边长相对容差**，因此被几何检查拒绝。

这说明该类失败不能主要归因于“没有找到四个孔”或“只读两帧导致点数不足”。先前将失败主要解释为边缘点不足不够准确，现已更正。

原始故障日志：[console.log](calibration_runs/20261022_joint_v1/scenes/front-lidar-camera-2026-10-22-02-28-05_sample1/fast/console.log)。

## 4. 修复验证

### 4.1 受控对照

先在隔离源码副本中替换上述两处旋转构造，保持同一组输入及以下设置不变：

- 每个取样读取的两帧点云、图像和 ROI。
- 圆孔板配置及圆半径搜索范围。
- 几何一致性阈值、RANSAC 设置和其余提取流程。

对比结果：

| 原始数据组 | 取样数 | 修复前通过 | 修复后通过 |
|---|---:|---:|---:|
| 前向三段 bag | 9 | 3 | 9 |
| 后向三段 bag | 9 | 7 | 7 |
| 合计 | 18 | 10 | 16 |

通过的含义是“本次取样得到可接受的四孔圆心并保存记录”，不是精度验收结论。

### 4.2 原工作空间回归

隔离对照确认后，将同一修复同步到原工作空间并重新编译：

```bash
source /opt/ros/noetic/setup.bash
source /home/abo/ros_workspace/fast_calib_ws/devel/setup.bash
cmake --build /home/abo/ros_workspace/fast_calib_ws/build \
    --target fast_calib -- -j2
```

实际更新的程序：

```text
/home/abo/ros_workspace/fast_calib_ws/devel/lib/fast_calib/fast_calib
```

随后用这个实际可执行文件回放相同 18 个取样，仍为 **16/18**，逐取样通过/失败状态与隔离修复版本一致。

- [编译日志](calibration_runs/20261022_fastcalib_workspace_fix/build.log)
- [回归日志](calibration_runs/20261022_fastcalib_workspace_fix/regression.log)
- [回归结果及源码、程序 SHA-256](calibration_runs/20261022_fastcalib_workspace_fix/verification.json)

仍失败的两个取样均来自同一段后向 bag：

```text
back-lidar-camera-2026-10-22-02-33-26_sample1
back-lidar-camera-2026-10-22-02-33-26_sample2
```

这两个取样的相机标记检测成功，雷达四孔集合仍未通过几何检查，不能用“图像不合格”解释。它们没有因本次旋转修复而恢复。

## 5. 修复范围与后续标定的关系

**本次 FAST-Calib C++ 修复仅包含上述两处旋转构造。**相关步骤应分别理解：

| 内容 | 与本次修复的关系 |
|---|---|
| 修正板面旋转矩阵 | 本次源码修复本身 |
| 增加点云读取帧数 | 本次没有修改，`max_lidar_frames` 仍为 2 |
| 放宽几何阈值或修改板尺寸 | 本次没有采用这些方式使失败取样通过 |
| Python 多帧圆孔边界拟合 | 首轮标定使用的另一种提取方法，不属于本次 C++ 修复 |
| 双目约束、多场景外参求解、完整传感器链导出 | 后续标定流程 |
| 虚拟 `base_link` 原点及地面对齐 | 坐标系定义与转换，未因本次源码修复而改变 |
| 新靶标、墙面独立验证 | 用于评价并选择已求出的两套外参，不属于源码修复 |

修复动作本身不会自动改变已经写出的历史标定文件。后续使用修复后的 FAST-Calib 重新提取圆心、求解外参，才产生了另一套外参数值。

随后用 **6 段新靶标、5 段新墙面 bag** 对两套固定外参做了独立比较。比较对象是“首轮多帧标定结果”和“修复 FAST-Calib 后的标定结果”，不应将这些数值当作只修改两行旋转代码前后的纯精度实验：

| 独立验证指标 | 首轮多帧结果 | 修复 FAST 后的结果 |
|---|---:|---:|
| 144 个直接图像孔中心的合并重投影 RMS | 5.80 px | 5.35 px |
| 五段墙面各段代表性点到平面 RMS 范围 | 32～49 mm | 22～35 mm |

综合验证后，当前统一推荐使用项目根目录的 [config/calibration.yaml](config/calibration.yaml)。右目及部分墙面法向角度指标并非全部改善；这些结果支持整体选用，不构成毫米级绝对精度证明。

详细比较：[独立验证报告](calibration_runs/20261022_independent_validation/独立验证报告.html)。

## 6. 已知限制与使用建议

- 修复消除了已确认的非刚性板面旋转错误，没有保证任意距离、角度、点云密度下都能提取四个圆。
- 新补录靶标的修复 FAST 提取中，前向为 9/9，后向为 2/9。后向提取可靠性仍需进一步改进，这与旧数据回归的 16/18 是不同数据集的结果。
- 点云圆孔边界存在稀疏采样、边缘回波及拟合偏差等影响；多帧叠加也不会自动消除系统偏差。
- 采集时可适度改变板面朝向；应使用修复后的程序处理倾斜板，不应靠全部正对拍摄来规避代码错误。
- 后续运行使用新的输出目录，避免复用修复前的圆心缓存。历史运行目录的源码和程序快照仍代表当时版本，应保留用于追溯。

## 7. 备份与复现入口

| 文件 | 用途 |
|---|---|
| [lidar_detect.hpp.before](calibration_runs/20261022_fastcalib_workspace_fix/lidar_detect.hpp.before) | 原工作空间修复前的源码备份 |
| [fast_calib.before](calibration_runs/20261022_fastcalib_workspace_fix/fast_calib.before) | 修复前可执行文件备份 |
| [source_fix.diff](calibration_runs/20261022_fastcalib_workspace_fix/source_fix.diff) | 实际应用到原工作空间的源码差异 |
| [regression.py](calibration_runs/20261022_fastcalib_workspace_fix/regression.py) | 对原工作空间程序进行 18 个取样回归 |
| [audit_fast_calib.py](calibration_runs/20261022_joint_v1/scripts/audit_fast_calib.py) | 隔离修复、原始对照和同观测比较脚本 |

隔离对照脚本保留了当时的修复过程。当前工作空间源码已经包含修复，重新构建修复前后对照时，应从修复前备份建立独立副本，避免向已修复源码重复套用补丁。日常复查使用下面的回归入口即可。

从当前项目目录重新执行原工作空间回归：

```bash
source /opt/ros/noetic/setup.bash
source /home/abo/ros_workspace/fast_calib_ws/devel/setup.bash
OPENBLAS_NUM_THREADS=1 /usr/bin/python3 \
    calibration_runs/20261022_fastcalib_workspace_fix/regression.py
```

回归脚本使用私有 ROS master 端口 11339，更新修复记录目录中的回归输出，不重新求解整套标定外参，也不发布机器人传感器 TF。

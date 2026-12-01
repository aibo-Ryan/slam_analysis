# 旧机参考案例，禁止直接用于另一只机器狗

日期：2026-10-27归档。

来源：/home/abo/slam_dataset_home/fusion_percept/融合感知平台项目/多传感器标定/multi_sensor_calibration/config/calibration.yaml

SHA256：ca10c4c2c3e5a1f84486ae8b81fac6adaf655540c342578e051a385d07544371

保留旧机数值仅用于核对链路与导出方向。IMU平移来自机械测量，GRIL旋转/时延做过内部复验；全六自由度运动标定尚未得到可信结果。静止565mm高度用于行走的实验已判定模型不适用。

新机必须用init创建空项目，不应把本文件作为新机基线。

`identified_reference.yaml`额外带reference_dog_20261023设备ID，用于演示跨机器ID拒绝。`calibration.yaml`为旧格式原样快照。
FAST-Calib修复说明/补丁和GRIL版本信息在本目录保存，未复制历史bag。

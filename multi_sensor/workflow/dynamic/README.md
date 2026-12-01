Dynamic timing from ROS1 bags
===========================

`run(project, run_dir, progress=print, cancel_check=...)` reads each declared
`data.dynamic` bag. It never imports an existing calibration run or motion cache.
Enabled sensor IDs, topics and camera intrinsics come from the project; exactly
one enabled reference IMU and at least one enabled camera or lidar are required.
The dynamic stage does not depend on a spatial calibration file.

The default frontend reproduces the original method:

* Camera: JPEG half-resolution grayscale; 900 GFTT corners, bidirectional LK,
  iterative distortion removal, essential-matrix RANSAC and body rotation.
  Pinhole/radtan and fisheye/equidistant distortion are handled explicitly.
* Lidar: finite actual point-time min/max midpoint; range 0.7–25 m and 0.10 m
  extraction voxel. Open3D point-to-plane ICP uses 0.18 m geometry, a seven-frame
  local map, Huber 0.08, and correspondence distances 0.7/0.3/0.15 m.
  Pass 0 uses preceding lidar twist; passes 1–3 deskew using only the previous
  lidar trajectory. IMU is excluded from odometry and deskew.
* Timing: source-specific rotation/bias/lag fits followed by exact 20-step
  midpoint SO(3) gyro integration. Camera and lidar timing convention is
  `t_imu(same event) = t_sensor + delta`. Lidar time means the actual scan midpoint.

`defaults()` supplies algorithm options. Point-time field, unit scale and
absolute/relative-to-header semantics can also be set on each lidar sensor.
The original nonlinear objectives and default thresholds are retained. Camera
interval acceptance and lidar maximum pair duration adapt to the observed rate
unless explicitly configured.

Outputs are under `reports/time_sync`. Each nonprimary dynamic recording has its
own `sessions/<id>` folder and effective offsets; sessions are not assigned one
shared hardware lag. The first recording is the default primary, configurable
with `primary_session`. The raw per-scan cache supports reruns but is excluded
from evidence fingerprints and can be omitted from delivery.

`verify(project, run_dir)` checks retained evidence SHA256, declared intrinsics,
clock counts and freshly recomputed exact camera/lidar gyro residuals. This is
measurement-model verification, not certification of hardware shutter/firing
synchronization. Original time-model temporal splits remain internal non-purged
diagnostics; the IMU joint spatial validation uses a purged split separately.

Dependencies: ROS Noetic `rosbag`, NumPy, SciPy, OpenCV, Open3D and PyYAML.
Use `/usr/bin/python3` in this installation (Python 3.8). A real 40.46 s,
2.49 GB bag with one camera, one lidar and four odometry passes took 106.5 s.
That raw regression reproduced camera lag exactly and lidar lag within
`4.6e-13 s`; sensor IDs were renamed to verify generic selection. The matrices
used for spatial regression are explicit inputs, never frozen motion evidence.

IMU extrinsics from newly computed motion
========================================

Run dynamic extraction first. The IMU workflow then uses its retained camera
background rotations, independent lidar trajectories and raw gyro/acceleration,
plus `config/calibration.json` from this project's spatial solve. Sensor IDs are
selected by kind, not fixed camera or lidar names.

Rotation uses fresh lag-grid/Wahba initialization, independent source fits and
one common `R_base_imu`, common gyro bias and one effective lag per source:
`v_base = R_base_imu @ v_imu`. Known spatial rotations are fixed inputs. Joint
time-block validation purges every training interval touching the held-out
block expanded by at least 0.20 s. Source disagreement, bias/lag-marginalized
rotation information and leave-one-source-out sensitivity remain in the report.
The latter uses the excluded source's own fitted lag and checks rotation
transfer, not full spatiotemporal generalization. Per-source temporal splits are
explicitly marked as internal, non-purged diagnostics.

Mechanical translation requires a confirmed IMU measurement center in the
declared mechanical reference, transformed using the spatial solve's
`T_base_mechanical_reference`. No previous robot lever arm or zero translation
is substituted. Dynamic translation uses the exact triangular-window rigid-body
position equation and estimates gravity and accelerometer bias as nuisance
variables. Window/smoothing/lag/rotation sensitivity, temporal fits and
independent lidar agreement determine whether a dynamic candidate is usable.
A failed dynamic translation produces no exportable transform. A confirmed
mechanical translation remains clearly identified as mechanically supplied.

If spatial ground evidence includes `sensor`, `bag_path`, `record_stamp` and
`normal`, the workflow reads independent static IMU bags and compares specific
force against the normal in base axes. This check never enters the fit and
does not validate yaw or translation. Unsurveyed floor slope and acceleration
bias limit its interpretation.

The primary result is `reports/imu_calibration/solution.json`; additional
recordings retain separate solutions and rotation comparisons.
`verify(project, run_dir)` replays gyro and acceleration equations from compact
retained observations, checks their fingerprints and the actual exported IMU
transform. Numerical success and temporal stability do not establish absolute
metrological accuracy.

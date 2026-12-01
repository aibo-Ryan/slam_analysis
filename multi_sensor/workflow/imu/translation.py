#!/usr/bin/env python3
"""IMU lever-arm diagnostics from independent lidar poses and accelerometer data.

In frame B=the current base_link, unknown r_B is the IMU measurement origin.
For a symmetric triangular window of half-width h:
    D2 p_WB + D2 R_WB r_B = integral(w R_WI (f_I-b_a)) + h^2 g_W.
This is the exact integrated rigid-body equation. D2 R contains the angular-
acceleration and centripetal terms; no numerical angular derivatives are needed.
Gravity and accelerometer bias are estimated nuisance variables, not set to zero.
No mechanical lever-arm prior or old IMU calibration is used in the free fit.
The user-confirmed mechanical center is evaluated in a separate fixed-origin fit.
"""
from pathlib import Path
import argparse, json, hashlib, sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.interpolate import CubicSpline, interp1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.signal import savgol_filter
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/imu_calibration"
SCRATCH = ROOT / "work/imu_calibration/translation"
SENSORS = []
FINAL_PASS = 3
TIME = ROOT / "reports/time_sync"
CANCEL = lambda: None
MECHANICAL_ORIGIN = None  # Explicitly supplied by the current project, if confirmed


def read(p):
    return json.loads(Path(p).read_text())


def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parameter_sha(value):
    """Hash only numerical parameters actually consumed by this diagnostic."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def source(sensor, joint=None, parameters=None):
    d = TIME / "lidar_motion"
    a = np.load(d / f"{sensor}_pass{FINAL_PASS}.npz")
    im = np.load(d / "imu.npz")["data"]
    cfg = read(ROOT / "config/calibration.json")
    cfg = cfg.get("solver_reference", cfg)
    bs = np.array(
        parameters["T_base_lidarInput"]
        if parameters
        else cfg["sensors"][sensor]["T_base_sensor"]
    )
    ws = a["T"]
    sb = np.linalg.inv(bs)
    wb = ws @ sb
    if parameters:
        Rbi = np.array(parameters["R_base_imu"])
        lag = parameters["imu_minus_lidar_offset_s"]
        rotation_source = "saved numerical parameter snapshot"
    elif joint:
        obj = read(joint)
        row = obj.get("full", obj)
        value = row.get("R_base_imu", obj.get("R_base_imu"))
        if value is None:
            raise ValueError(
                "Joint rotation file must contain full.R_base_imu or R_base_imu"
            )
        Rbi = np.array(value, float)
        lags = row.get(
            "source_offsets_s",
            obj.get("source_offsets_s", row.get("offsets_s", obj.get("offsets_s", {}))),
        )
        lag = float(lags[sensor])
        rotation_source = "common gyro rotation supplied by " + str(joint)
    else:
        fit = read(d / f"{sensor}_pass{FINAL_PASS}_exact_so3.json")
        Rbi = bs[:3, :3] @ np.array(fit["R_lidarInput_imu"])
        lag = fit["offset_s"]
        rotation_source = (
            "independent per-lidar gyro fit composed with current spatial input frame"
        )
    return {
        "time": a["time"],
        "R": wb[:, :3, :3],
        "p": wb[:, :3, 3],
        "valid": a["valid"],
        "imu_time": im[:, 0],
        "f": im[:, 5:8],
        "Rbi": Rbi,
        "lag": lag,
        "rotation_source": rotation_source,
        "parameters": {
            "T_base_lidarInput": bs.tolist(),
            "R_base_imu": Rbi.tolist(),
            "imu_minus_lidar_offset_s": lag,
        },
        "paths": {
            "odom": d / f"{sensor}_pass{FINAL_PASS}.npz",
            "imu": d / "imu.npz",
        },
    }


def matrices(
    data,
    halfwidths=(0.25, 0.4, 0.6, 0.8),
    smooth_frames=1,
    interpolation="cubic",
    lag_adjust=0.0,
    rotation_adjust=None,
    step=0.2,
):
    t = data["time"]
    p = data["p"].copy()
    rr = data["R"]
    Rbi = (
        data["Rbi"]
        if rotation_adjust is None
        else data["Rbi"] @ Rotation.from_rotvec(rotation_adjust).as_matrix()
    )
    shift = data["lag"] + lag_adjust
    if smooth_frames > 1:
        p = savgol_filter(p, smooth_frames, 3, axis=0, mode="interp")
    pf = (
        CubicSpline(t, p, axis=0)
        if interpolation == "cubic"
        else interp1d(t, p, axis=0, kind="linear")
    )
    rf = Slerp(t, Rotation.from_matrix(rr))
    M = []
    y = []
    centers = []
    widths = []
    for h in halfwidths:
        CANCEL()
        lo = max(t[0] + h + 0.25, data["imu_time"][0] + h - shift + 0.25)
        hi = min(t[-1] - h - 0.25, data["imu_time"][-1] - h - shift - 0.25)
        for c in np.arange(lo, hi, step):
            a, b = c - h, c + h
            valid = (t >= a - 0.11) & (t <= b + 0.11)
            if not np.all(data["valid"][valid]):
                continue
            q = np.linspace(a, b, int(np.ceil(2 * h / 0.005)) + 1)
            w = h - np.abs(q - c)
            R = rf(q).as_matrix()
            Rwi = R @ Rbi
            f = np.stack(
                [
                    np.interp(q + shift, data["imu_time"], data["f"][:, k])
                    for k in range(3)
                ],
                axis=-1,
            )
            integ = np.trapz(w[:, None] * np.einsum("nij,nj->ni", Rwi, f), q, axis=0)
            B = np.trapz(w[:, None, None] * Rwi, q, axis=0)
            rc = rf([a, c, b]).as_matrix()
            D = rc[0] - 2 * rc[1] + rc[2]
            pc = pf([a, c, b])
            dp = pc[0] - 2 * pc[1] + pc[2]
            # Divide by h^2 so residuals have acceleration units (m/s^2).
            M.append(np.c_[D, -h * h * np.eye(3), B] / h**2)
            y.append((integ - dp) / h**2)
            centers.append(c)
            widths.append(h)
    return np.asarray(M), np.asarray(y), np.array(centers), np.array(widths)


def fit(M, y, gravity_norm=False):
    A = M.reshape(-1, 9)
    b = y.ravel()
    x = np.linalg.lstsq(A, b, rcond=1e-9)[0]
    for _ in range(8):
        e = np.linalg.norm(np.einsum("nij,j->ni", M, x) - y, axis=1)
        w = np.minimum(1.0, 0.08 / np.maximum(e, 1e-12))
        x = np.linalg.lstsq(
            (M * np.sqrt(w[:, None, None])).reshape(-1, 9),
            (y * np.sqrt(w[:, None])).ravel(),
            rcond=1e-9,
        )[0]
    if gravity_norm:

        def residual(v):
            return np.r_[
                ((M @ v - y) / 0.08).ravel(), (np.linalg.norm(v[3:6]) - 9.80665) / 0.03
            ]

        op = least_squares(
            residual,
            x,
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=150,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-9,
        )
        x = op.x
    nuisance = A[:, 3:]
    projected = A[:, :3] - nuisance @ np.linalg.lstsq(nuisance, A[:, :3], rcond=1e-9)[0]
    sv = np.linalg.svd(projected, compute_uv=False)
    res = M @ x - y
    return x, {
        "imu_origin_in_base_m": x[:3].tolist(),
        "gravity_world_m_s2": x[3:6].tolist(),
        "gravity_norm_m_s2": float(np.linalg.norm(x[3:6])),
        "accelerometer_bias_imu_m_s2": x[6:9].tolist(),
        "accelerometer_bias_norm_m_s2": float(np.linalg.norm(x[6:9])),
        "accelerometer_bias_role": "nuisance estimate for this dynamic trajectory; not an accepted standalone IMU bias calibration",
        "window_residual_vector_rms_m_s2": float(
            np.sqrt(np.mean(np.sum(res * res, axis=1)))
        ),
        "window_residual_p95_m_s2": float(
            np.quantile(np.linalg.norm(res, axis=1), 0.95)
        ),
        "lever_nuisance_projected_singular_values": sv.tolist(),
        "lever_nuisance_projected_condition_number": float(sv[0] / max(sv[-1], 1e-15)),
        "full_design_singular_values": np.linalg.svd(A, compute_uv=False).tolist(),
        "full_design_rank": int(np.linalg.matrix_rank(A)),
        "windows": len(y),
        "gravity_norm_constraint": gravity_norm,
        "gravity_constraint_note": "if true: soft physical g norm9.80665,scale0.03m/s2; no lever-arm or accelerometer-bias prior",
    }


def bootstrap(M, y, centers, reps=160):
    groups = np.floor((centers - centers.min()) / 2).astype(int)
    keys = np.unique(groups)
    rng = np.random.default_rng(20261110)
    draw = []
    for _ in range(reps):
        ix = np.concatenate(
            [
                np.flatnonzero(groups == k)
                for k in rng.choice(keys, len(keys), replace=True)
            ]
        )
        x, _ = fit(M[ix], y[ix])
        draw.append(x[:3])
    a = np.array(draw)
    q = np.quantile(a, [0.025, 0.5, 0.975], axis=0)
    return {
        "replicates": reps,
        "temporal_block_s": 2.0,
        "quantile025_m": q[0].tolist(),
        "median_m": q[1].tolist(),
        "quantile975_m": q[2].tolist(),
        "half_width95_m": ((q[2] - q[0]) / 2).tolist(),
        "scope": "within this lidar trajectory/rotation/time model; not absolute confidence; overlap accounted by temporal blocks, model systematics omitted",
    }


def fixed_origin_fit(M, y, origin=None, gravity_norm=False):
    origin = MECHANICAL_ORIGIN if origin is None else np.asarray(origin)
    """Keep mechanical origin fixed; estimate only gravity and acceleration bias."""
    reduced = M[:, :, 3:]
    target = y - M[:, :, :3] @ origin
    x = np.linalg.lstsq(reduced.reshape(-1, 6), target.ravel(), rcond=1e-9)[0]
    for _ in range(8):
        e = np.linalg.norm(reduced @ x - target, axis=1)
        w = np.minimum(1.0, 0.08 / np.maximum(e, 1e-12))
        x = np.linalg.lstsq(
            (reduced * np.sqrt(w[:, None, None])).reshape(-1, 6),
            (target * np.sqrt(w[:, None])).ravel(),
            rcond=1e-9,
        )[0]
    if gravity_norm:

        def residual(v):
            return np.r_[
                ((reduced @ v - target) / 0.08).ravel(),
                (np.linalg.norm(v[:3]) - 9.80665) / 0.03,
            ]

        x = least_squares(
            residual, x, loss="soft_l1", max_nfev=150, xtol=1e-10, ftol=1e-10, gtol=1e-9
        ).x
    res = reduced @ x - target
    return {
        "imu_origin_in_base_m": origin.tolist(),
        "gravity_world_m_s2": x[:3].tolist(),
        "gravity_norm_m_s2": float(np.linalg.norm(x[:3])),
        "accelerometer_bias_imu_m_s2": x[3:].tolist(),
        "accelerometer_bias_norm_m_s2": float(np.linalg.norm(x[3:])),
        "window_residual_vector_rms_m_s2": float(
            np.sqrt(np.mean(np.sum(res * res, axis=1)))
        ),
        "window_residual_p95_m_s2": float(
            np.quantile(np.linalg.norm(res, axis=1), 0.95)
        ),
        "gravity_norm_constraint": gravity_norm,
        "note": "Mechanically confirmed measurement center, fitted only as a diagnostic; no mechanical prior in the free lever-arm solution.",
    }


def analyze(sensor, joint=None):
    data = source(sensor, joint)
    M, y, c, h = matrices(data)
    x, full = fit(M, y)
    _, constrained = fit(M, y, gravity_norm=True)
    boot = bootstrap(M, y, c)
    variants = []
    mechanical = fixed_origin_fit(M, y) if MECHANICAL_ORIGIN is not None else None
    mechanical_constrained = fixed_origin_fit(M, y, gravity_norm=True) if MECHANICAL_ORIGIN is not None else None
    if mechanical is not None:
        mechanical["residual_rms_increase_m_s2"] = mechanical["window_residual_vector_rms_m_s2"]-full["window_residual_vector_rms_m_s2"]
    for width in [0.25, 0.4, 0.6, 0.8, 1.0]:
        mm, yy, cc, hh = matrices(data, halfwidths=[width])
        _, z = fit(mm, yy)
        variants.append({"kind": "halfwidth_s", "value": width, **z})
    for smooth in [5, 9]:
        mm, yy, cc, hh = matrices(data, smooth_frames=smooth)
        _, z = fit(mm, yy)
        variants.append({"kind": "position_savgol_frames", "value": smooth, **z})
    mm, yy, cc, hh = matrices(data, interpolation="linear")
    _, z = fit(mm, yy)
    variants.append({"kind": "position_interpolation", "value": "linear", **z})
    for delta in [-0.01, -0.005, 0.005, 0.01]:
        mm, yy, cc, hh = matrices(data, lag_adjust=delta)
        _, z = fit(mm, yy)
        variants.append({"kind": "lag_adjust_s", "value": delta, **z})
    # Model sensitivity to plausible small rotation errors; not an uncertainty prior.
    for axis in range(3):
        for deg in [-0.5, 0.5]:
            v = np.zeros(3)
            v[axis] = np.deg2rad(deg)
            mm, yy, cc, hh = matrices(data, rotation_adjust=v)
            _, z = fit(mm, yy)
            variants.append(
                {
                    "kind": "R_base_imu_right_rotation_deg",
                    "value": {"axis": axis, "degrees": deg},
                    **z,
                }
            )
    if joint:
        for group, item in (
            read(joint).get("validation", {}).get("sensor_group_fits", {}).items()
        ):
            other = dict(data)
            other["Rbi"] = np.array(item["R_base_imu"])
            mm, yy, cc, hh = matrices(other)
            _, z = fit(mm, yy)
            variants.append(
                {"kind": "common_rotation_sensor_group", "value": group, **z}
            )
    edges = np.linspace(c.min(), c.max(), 4)
    segments = []
    folds = []
    for i in range(3):
        m = (c >= edges[i]) & (c <= (edges[i + 1] if i == 2 else edges[i + 1] - 1e-8))
        _, z = fit(M[m], y[m])
        segments.append(
            {"center_time_interval_s": [float(edges[i]), float(edges[i + 1])], **z}
        )
        # Purge training windows that overlap even the edge of any held-out window.
        train = (c + h < edges[i] - h.max()) | (c - h > edges[i + 1] + h.max())
        xx, z = fit(M[train], y[train])
        e = M[m] @ xx - y[m]
        fixed = fixed_origin_fit(M[train], y[train]) if MECHANICAL_ORIGIN is not None else None
        if fixed is not None:
            xf=np.r_[MECHANICAL_ORIGIN,fixed["gravity_world_m_s2"],fixed["accelerometer_bias_imu_m_s2"]]
            ef=M[m]@xf-y[m]
        else:ef=None
        folds.append(
            {
                "held_out_center_time_s": [float(edges[i]), float(edges[i + 1])],
                "purged_nonoverlapping_training_windows": int(train.sum()),
                "heldout_residual_vector_rms_m_s2": float(
                    np.sqrt(np.mean(np.sum(e * e, axis=1)))
                ),
                "fixed_mechanical_heldout_residual_vector_rms_m_s2": None if ef is None else float(np.sqrt(np.mean(np.sum(ef * ef, axis=1)))),
                "fixed_mechanical_training_fit": fixed,
                **z,
            }
        )
    origin = np.array(full["imu_origin_in_base_m"])
    allorigins = np.array([z["imu_origin_in_base_m"] for z in variants])
    segmentorigins = np.array([z["imu_origin_in_base_m"] for z in segments])
    sensitivity = float(np.max(np.linalg.norm(allorigins - origin, axis=1)))
    repeat = float(np.max(np.linalg.norm(segmentorigins - origin, axis=1)))
    half = np.array(boot["half_width95_m"])
    gate = bool(
        full["full_design_rank"] == 9
        and np.max(half) <= 0.02
        and sensitivity <= 0.02
        and repeat <= 0.02
        and abs(full["gravity_norm_m_s2"] - 9.80665) < 0.3
        and full["accelerometer_bias_norm_m_s2"] < 0.5
    )
    result = {
        "sensor": sensor,
        "rotation_source": data["rotation_source"],
        "R_base_imu_used": data["Rbi"].tolist(),
        "imu_minus_lidar_offset_s": data["lag"],
        "base_frame": "current project base frame",
        "method": "triangular rigid-body position integration; angular acceleration and centripetal acceleration implicit in D2R",
        "full": full,
        "gravity_norm_constrained_sensitivity": constrained,
        "temporal_block_bootstrap": boot,
        "model_sensitivity": variants,
        "three_segment_fits": segments,
        "leave_one_segment_out": folds,
        "max_model_variant_origin_change_m": sensitivity,
        "max_segment_origin_change_from_full_m": repeat,
        "internal_20mm_diagnostic_gate": gate,
        "gate_note": "engineering diagnostic repeatability only; not manufacturer specification or absolute metrology",
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p) for p in data["paths"].values()
        },
        "source_parameters": data["parameters"],
        "source_parameters_sha256": parameter_sha(data["parameters"]),
        "provenance": "independent lidar-only trajectory, raw accelerometer; no CAD position or old IMU translation prior",
    }
    result["fixed_confirmed_mechanical_origin"] = mechanical
    result["fixed_confirmed_mechanical_origin_gravity_norm_sensitivity"] = (
        mechanical_constrained
    )
    result["free_to_mechanical_distance_m"] = float(
        np.linalg.norm(x[:3] - MECHANICAL_ORIGIN)
    ) if MECHANICAL_ORIGIN is not None else None
    result["observability_interpretation"] = (
        "Algebraic full rank is not sufficient: pose noise can create false out-of-plane excitation. Window/smoothing/segment and two independent lidar comparisons assess practical reliability. Gravity versus bias remains weakly separated during approximately planar motion."
    )
    np.savez_compressed(
        SCRATCH / f"{sensor}_linear_problem.npz",
        M=M,
        y=y,
        centers=c,
        halfwidth=h,
        estimate=x,
    )
    return result




def self_test():
    # Analytic smooth motion at fine grid, independently differentiated IMU path.
    tt = np.arange(0, 30.0001, 0.002)
    angles = np.c_[
        0.32 * np.sin(0.8 * tt),
        0.29 * np.sin(0.65 * tt + 0.7),
        0.45 * np.sin(0.5 * tt + 0.2),
    ]
    r = Rotation.from_euler("xyz", angles).as_matrix()
    p = np.c_[
        0.3 * np.sin(0.45 * tt), 0.25 * np.cos(0.56 * tt), 0.2 * np.sin(0.75 * tt + 0.1)
    ]
    lever = np.array([0.12, -0.07, 0.09])
    Rbi = Rotation.from_euler("xyz", [0.03, -0.04, 0.1]).as_matrix()
    bias = np.array([0.025, -0.018, 0.032])
    g = np.array([0.1, -0.12, -np.sqrt(9.80665**2 - 0.1**2 - 0.12**2)])
    pi = p + np.einsum("nij,j->ni", r, lever)
    acc = CubicSpline(tt, pi, axis=0)(tt, 2)
    f = np.einsum("nji,nj->ni", r @ Rbi, acc - g) + bias
    errors = {}
    for sample_s in [0.1, 0.02]:
        t = np.arange(0.1, 29.9, sample_s)
        rr = Rotation.from_euler(
            "xyz",
            np.c_[
                0.32 * np.sin(0.8 * t),
                0.29 * np.sin(0.65 * t + 0.7),
                0.45 * np.sin(0.5 * t + 0.2),
            ],
        ).as_matrix()
        pp = np.c_[
            0.3 * np.sin(0.45 * t),
            0.25 * np.cos(0.56 * t),
            0.2 * np.sin(0.75 * t + 0.1),
        ]
        data = {
            "time": t,
            "R": rr,
            "p": pp,
            "valid": np.ones(len(t), bool),
            "imu_time": tt,
            "f": f,
            "Rbi": Rbi,
            "lag": 0.0,
        }
        M, y, c, h = matrices(data)
        x, z = fit(M, y)
        error = float(np.linalg.norm(x[:3] - lever))
        errors[str(sample_s)] = error
    assert errors["0.02"] < 0.0002 and errors["0.1"] < 0.005, errors
    return {
        "status": "passed",
        "lever_true_m": lever.tolist(),
        "lever_recovered_50Hz_m": x[:3].tolist(),
        "lever_error_by_pose_sampling_s_m": errors,
        "gravity_recovered_norm_m_s2": float(np.linalg.norm(x[3:6])),
        "meaning": "independent physical trajectory and specific-force simulation validates sign,gravity,bias,full rotational lever terms; rate convergence checks interpolation error; not real-data observability",
    }


def trajectory_consistency(joint=None):
    """Align the first simultaneous base pose, then compare two lidar-only paths."""
    sources = [source(sensor, joint) for sensor in SENSORS]
    lo = max(x["time"][0] + x["lag"] for x in sources)
    hi = min(x["time"][-1] + x["lag"] for x in sources)
    time = np.arange(lo, hi, 0.1)
    poses = []
    for item in sources:
        t = time - item["lag"]
        r = Slerp(item["time"], Rotation.from_matrix(item["R"]))(t).as_matrix()
        p = CubicSpline(item["time"], item["p"], axis=0)(t)
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = r
        T[:, :3, 3] = p
        poses.append(T)
    front, rear = poses
    aligned = (front[0] @ np.linalg.inv(rear[0])) @ rear
    error = np.linalg.inv(front) @ aligned
    position = np.linalg.norm(error[:, :3, 3], axis=1)
    angle = np.degrees(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    return {
        "samples": len(time),
        "alignment": "common IMU clock via fitted offsets; each T_world_base from T_world_lidarInput @ inverse(T_base_lidarInput); constant world transform chosen from first paired pose",
        "position_rms_m": float(np.sqrt(np.mean(position**2))),
        "position_p95_m": float(np.quantile(position, 0.95)),
        "position_max_m": float(position.max()),
        "rotation_rms_deg": float(np.sqrt(np.mean(angle**2))),
        "rotation_p95_deg": float(np.quantile(angle, 0.95)),
        "rotation_max_deg": float(angle.max()),
        "front_world_axis_position_extent_m": np.ptp(front[:, :3, 3], axis=0).tolist(),
        "interpretation": "Shared rigid body should yield the same path after one world alignment. Differences include lidar ICP/deskew/drift and spatial/time extrinsic error, so they are a model-systematic warning rather than an isolated IMU error.",
    }





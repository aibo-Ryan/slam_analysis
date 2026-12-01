#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bag 点云查看:解码 + VTK 渲染 + 后台取帧线程

给 bag_tool.py 的「点云」页用。渲染引擎就是 pcl_viewer 底下那套 VTK,
只是嵌进 Qt 页签里,不弹独立窗口。

VTK / PyQt5 缺失时本模块 import 会抛异常,调用方据此降级成说明页。
"""
import os
import numpy as np

# VTK 7.1 的 vtk/util/numpy_support.py 还在用已删掉的 np.bool 等别名,
# 不先补上,import 就直接 AttributeError。必须在 import vtk 之前做。
# 查 np.__dict__ 而不是 hasattr: 新版 numpy 的 __getattr__ 一碰到 np.bool 就打 FutureWarning。
for _name, _typ in (("bool", bool), ("object", object), ("float", float), ("int", int)):
    if _name not in np.__dict__:
        setattr(np, _name, _typ)

import vtk                                   # noqa: E402
from vtk.util import numpy_support as ns     # noqa: E402
from vtk.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor  # noqa: E402

import rosbag                                # noqa: E402

from PyQt5.QtCore import QMutex, QThread, QWaitCondition, pyqtSignal  # noqa: E402
from PyQt5.QtWidgets import QVBoxLayout, QWidget                      # noqa: E402


def patch_roslz4_frame():
    """让 rosbag 能读 Python `rosbags` 库写出的 LZ4 Frame 包。

    ROS 自带的 roslz4 是私有流格式; 标准 LZ4 Frame 魔数是 04 22 4D 18,
    roslz4 会直接报 malformed data, 点云/图像/IMU 全部读不出来。
    """
    try:
        import roslz4
    except ImportError:
        return
    fn = getattr(roslz4, "decompress", None)
    if fn is None or getattr(fn, "_lz4_frame_fallback", False):
        return
    _orig = fn
    _magic = b"\x04\x22\x4d\x18"

    def decompress(data):
        if data[:4] == _magic:
            import lz4.frame
            return lz4.frame.decompress(data)
        return _orig(data)

    decompress._lz4_frame_fallback = True
    roslz4.decompress = decompress


patch_roslz4_frame()

PC2_TYPE = "sensor_msgs/PointCloud2"
LIVOX_TYPES = (
    "livox_ros_driver/CustomMsg",
    "livox_ros_driver2/CustomMsg",
    "livox_msgs/CustomMsg",
)
CLOUD_TYPES = (PC2_TYPE,) + LIVOX_TYPES


def is_cloud_type(mtype):
    """是否为点云页能解的类型(含 MetaCam 的 livox_msgs/CustomMsg)。"""
    if not mtype:
        return False
    if mtype in CLOUD_TYPES:
        return True
    norm = mtype.replace("/msg/", "/")
    pkg, _, name = norm.partition("/")
    return name == "CustomMsg" and "livox" in pkg.lower()

# 单帧渲染点数上限,超过按步长均匀抽稀(100 万点约 24fps,再多拖起来就顿了)
MAX_POINTS = 2_000_000

# sensor_msgs/PointField.datatype → numpy 格式
_PF_DTYPE = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}

COLOR_Z = "高度 z"
COLOR_RGB = "RGB 颜色"
COLOR_INTENSITY = "强度"
COLOR_RING = "线号"
COLOR_DIST = "距离"
COLOR_SOLID = "单色"
COLOR_LIDAR = "雷达"

# 着色模式 → 候选字段名(按顺序找第一个存在的,大小写不敏感)
_COLOR_FIELDS = {
    COLOR_INTENSITY: (
        "intensity", "intensities", "intensity_f",
        "reflectivity", "reflectance", "signal", "i",
    ),
    COLOR_RING: ("ring", "line", "channel", "laser_id"),
}

# VTK 的 id 类型可能是 32 位也可能是 64 位,构造 verts 时要对上
_ID_DTYPE = np.int64 if vtk.vtkIdTypeArray().GetDataTypeSize() == 8 else np.int32


# ────────────────────────── 解码 ──────────────────────────

def decode_cloud(msg, datatype):
    """把点云消息解成 (xyz Nx3 float32, fields dict)。fields 是除 xyz 外的逐点属性。"""
    if is_cloud_type(datatype) and datatype != PC2_TYPE:
        xyz, fields = _decode_livox(msg)
    else:
        xyz, fields = _decode_pc2(msg)

    # 无效点(NaN/Inf)在 is_dense=False 的包里很常见,留着会把 bounds 撑爆
    ok = np.isfinite(xyz).all(axis=1)
    if not ok.all():
        xyz = xyz[ok]
        fields = {k: v[ok] for k, v in fields.items()}
    return xyz, fields


def _decode_pc2(msg):
    """sensor_msgs/PointCloud2 → 结构化 dtype 直接 view msg.data,不逐点循环。"""
    names, formats, offsets = [], [], []
    prefix = ">" if msg.is_bigendian else "<"
    for f in msg.fields:
        fmt = _PF_DTYPE.get(f.datatype)
        if fmt is None or f.name in names:
            continue
        names.append(f.name)
        formats.append(prefix + fmt)
        offsets.append(f.offset)
    for axis in ("x", "y", "z"):
        if axis not in names:
            raise ValueError("点云缺少 %s 字段(现有: %s)" % (axis, ", ".join(names)))

    dt = np.dtype({"names": names, "formats": formats,
                   "offsets": offsets, "itemsize": msg.point_step})
    n = int(msg.height) * int(msg.width)
    buf = np.frombuffer(msg.data, dtype=np.uint8)

    row_bytes = int(msg.width) * int(msg.point_step)
    if msg.height > 1 and int(msg.row_step) != row_bytes:
        # 有行填充的 organized 点云,先把每行多余的字节切掉
        buf = buf.reshape(int(msg.height), int(msg.row_step))[:, :row_bytes]
        buf = np.ascontiguousarray(buf).reshape(-1)
    arr = buf[:n * msg.point_step].view(dt)

    xyz = np.empty((len(arr), 3), dtype=np.float32)
    xyz[:, 0] = arr["x"]
    xyz[:, 1] = arr["y"]
    xyz[:, 2] = arr["z"]

    fields = {}
    for name in names:
        if name in ("x", "y", "z"):
            continue
        col = arr[name]
        # point_step 里 rgb 也是打包整数,保持原样避免 float32 抹掉低 8 位
        if name.lower() == "rgb":
            fields[name] = np.asarray(col)
        else:
            fields[name] = col.astype(np.float32)
    return xyz, fields


def _decode_livox(msg):
    """livox_ros_driver(2)/CustomMsg → 逐点结构体列表,只能遍历。"""
    pts = msg.points
    n = len(pts)
    if n == 0:
        return np.empty((0, 3), np.float32), {}
    xyz = np.fromiter(
        (c for p in pts for c in (p.x, p.y, p.z)),
        dtype=np.float32, count=3 * n).reshape(n, 3)
    fields = {
        "reflectivity": np.fromiter((p.reflectivity for p in pts),
                                    dtype=np.float32, count=n),
        "line": np.fromiter((p.line for p in pts), dtype=np.float32, count=n),
        "tag": np.fromiter((p.tag for p in pts), dtype=np.float32, count=n),
    }
    return xyz, fields


# ────────────────────────── 着色 ──────────────────────────

def _lookup_field(fields, names):
    """按候选名取字段,大小写不敏感。找不到返回 None。"""
    if not fields:
        return None
    lower = {str(k).lower(): k for k in fields}
    for name in names:
        key = lower.get(str(name).lower())
        if key is not None:
            return fields[key]
    return None


def rgb_colors(fields):
    """fields 里的打包 rgb → (n,3) uint8。

    PCL 打包为 R<<16 | G<<8 | B(TYPE U 4 字节,高位字节是 R;盘上小端即 B G R 0xff)。
    没有该字段返回 None。
    """
    vals = _lookup_field(fields, ("rgb",))
    if vals is None:
        return None
    u = np.asarray(vals)
    if np.issubdtype(u.dtype, np.floating) and u.size:
        lo, hi = float(u.min()), float(u.max())
        if lo >= 0.0 and hi <= 1.5:          # 归一化的浮点颜色(0~1)
            return np.clip(u * 255.0, 0.0, 255.0).astype(np.uint8)
    u = u.astype(np.uint32)
    out = np.empty((len(u), 3), dtype=np.uint8)
    out[:, 0] = (u >> 16) & 0xFF             # R
    out[:, 1] = (u >> 8) & 0xFF              # G
    out[:, 2] = u & 0xFF                     # B
    return out


def available_color_modes(fields):
    """着色下拉项。强度始终可选(没有该字段时仍按高度画,避免选项闪没)。"""
    modes = [COLOR_Z, COLOR_INTENSITY]
    if fields and "lidar_id" in fields:
        modes.insert(0, COLOR_LIDAR)
    if rgb_colors(fields) is not None:
        modes.insert(0, COLOR_RGB)
    if _lookup_field(fields, _COLOR_FIELDS[COLOR_RING]) is not None:
        modes.append(COLOR_RING)
    modes += [COLOR_DIST, COLOR_SOLID]
    return modes


def pick_scalars(xyz, fields, mode):
    """按着色模式取标量和色阶范围。返回 (scalars | None, (lo, hi) | None)。

    找不到对应字段就退回高度着色。
    """
    if mode == COLOR_SOLID or len(xyz) == 0:
        return None, None

    values = None
    exact_range = False
    if mode == COLOR_RGB:
        values = rgb_colors(fields)
        return values, None
    if mode == COLOR_LIDAR and fields is not None and "lidar_id" in fields:
        values = np.asarray(fields["lidar_id"], dtype=np.float32)
        lo, hi = float(values.min()), float(values.max())
        if hi - lo < 1e-9:
            hi = lo + 1.0
        return values, (lo, hi)
    if mode in _COLOR_FIELDS:
        values = _lookup_field(fields, _COLOR_FIELDS[mode])
        exact_range = (mode == COLOR_RING)
    elif mode == COLOR_DIST:
        values = np.linalg.norm(xyz, axis=1)
    if values is None:
        values = xyz[:, 2]

    if exact_range:
        lo, hi = float(values.min()), float(values.max())
    else:
        # 个别离群点会把色阶整个压平,掐掉两头 1%
        lo, hi = (float(v) for v in np.percentile(values, (1.0, 99.0)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        lo, hi = float(values.min()), float(values.max())
        if hi - lo < 1e-9:
            hi = lo + 1.0
    return values, (lo, hi)


# ────────────────────────── 渲染 ──────────────────────────

def _robust_bounds(xyz, pct=1.0, pad=0.05):
    """按 1%~99% 分位取包围盒,避免个别远点把视野撑得太大。返回 VTK 的 6 元组。"""
    if len(xyz) == 0:
        return None
    lo = np.percentile(xyz, pct, axis=0)
    hi = np.percentile(xyz, 100.0 - pct, axis=0)
    span = hi - lo
    # 某轴退化成 0 厚度(比如单线雷达)时给个最小厚度,免得相机算不出距离
    floor = max(float(span.max()) * 0.01, 1e-3)
    grow = np.maximum(span * pad, floor)
    lo, hi = lo - grow, hi + grow
    return [float(lo[0]), float(hi[0]), float(lo[1]),
            float(hi[1]), float(lo[2]), float(hi[2])]


def _union_bounds(a, b):
    """合并两个 VTK 6 元组包围盒。"""
    if a is None:
        return b
    if b is None:
        return a
    return [min(a[0], b[0]), max(a[1], b[1]),
            min(a[2], b[2]), max(a[3], b[3]),
            min(a[4], b[4]), max(a[5], b[5])]

class CloudCanvas(QWidget):
    """VTK 点云视图。换帧只更新数据,不重建 actor,也不动相机。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._vtkw = QVTKRenderWindowInteractor(self)
        lay.addWidget(self._vtkw)

        self._ren = vtk.vtkRenderer()
        self._ren.SetBackground(0.08, 0.08, 0.10)
        render_window = self._vtkw.GetRenderWindow()
        render_window.AddRenderer(self._ren)
        render_window.GetInteractor().SetInteractorStyle(
            vtk.vtkInteractorStyleTrackballCamera())

        self._points = vtk.vtkPoints()
        self._poly = vtk.vtkPolyData()
        self._poly.SetPoints(self._points)

        self._lut = vtk.vtkLookupTable()
        self._lut.SetNumberOfTableValues(256)
        self._lut.SetHueRange(0.667, 0.0)   # 蓝 → 红,和 pcl_viewer 默认一致
        self._lut.SetSaturationRange(1.0, 1.0)
        self._lut.SetValueRange(1.0, 1.0)
        self._lut.Build()

        self._mapper = vtk.vtkPolyDataMapper()
        self._mapper.SetInputData(self._poly)
        self._mapper.SetLookupTable(self._lut)
        self._mapper.SetColorModeToMapScalars()

        self._actor = vtk.vtkActor()
        self._actor.SetMapper(self._mapper)
        self._actor.GetProperty().SetPointSize(2)
        self._actor.GetProperty().SetColor(0.85, 0.85, 0.90)
        self._ren.AddActor(self._actor)

        self._axes = vtk.vtkAxesActor()
        self._axes.SetTotalLength(1.0, 1.0, 1.0)
        try:
            self._axes.AxisLabelsOff()
        except AttributeError:
            pass
        self._ren.AddActor(self._axes)
        self._axes.SetVisibility(1)

        self._traj_poly = vtk.vtkPolyData()
        self._traj_mapper = vtk.vtkPolyDataMapper()
        self._traj_mapper.SetInputData(self._traj_poly)
        self._traj_actor = vtk.vtkActor()
        self._traj_actor.SetMapper(self._traj_mapper)
        self._traj_actor.GetProperty().SetColor(1.0, 0.85, 0.15)
        self._traj_actor.GetProperty().SetLineWidth(2.5)
        self._traj_actor.GetProperty().SetPointSize(5)
        self._traj_actor.SetVisibility(0)
        self._ren.AddActor(self._traj_actor)

        self._loop_poly = vtk.vtkPolyData()
        self._loop_mapper = vtk.vtkPolyDataMapper()
        self._loop_mapper.SetInputData(self._loop_poly)
        self._loop_actor = vtk.vtkActor()
        self._loop_actor.SetMapper(self._loop_mapper)
        self._loop_actor.GetProperty().SetColor(0.15, 0.95, 0.95)
        self._loop_actor.GetProperty().SetLineWidth(2.0)
        self._loop_actor.SetVisibility(0)
        self._ren.AddActor(self._loop_actor)

        self._kf_actors = []         # vtkBillboardTextActor3D 列表
        self._inited = False
        self._n_verts = 0
        self._need_reset = True
        self._bounds = None          # 点云 ∪ 轨迹 ∪ 回环 ∪ 编号 的稳健包围盒
        self._cloud_bounds = None
        self._traj_bounds = None
        self._loop_bounds = None
        self._kf_bounds = None
        self._traj_on = True         # 用户是否要显示轨迹
        self._loop_on = True         # 用户是否要显示回环
        self._kf_on = False        # 用户是否要显示关键帧编号

    # ---------- 生命周期 ----------
    def showEvent(self, ev):
        # Initialize() 必须等 widget 真正显示后才能调;这页在启动时是隐藏的
        super().showEvent(ev)
        if not self._inited:
            self._inited = True
            self._vtkw.Initialize()
            self.render()

    def shutdown(self):
        """退出前收掉渲染窗口,否则进程结束时会 segfault。"""
        if self._vtkw is None:
            return
        try:
            self._vtkw.Finalize()
        except Exception:
            pass
        self._vtkw = None

    def render(self):
        if self._inited and self._vtkw is not None:
            self._vtkw.GetRenderWindow().Render()

    def _recompute_bounds(self):
        b = _union_bounds(self._cloud_bounds, self._traj_bounds)
        b = _union_bounds(b, self._loop_bounds)
        self._bounds = _union_bounds(b, self._kf_bounds)

    # ---------- 数据 ----------
    def show_cloud(self, xyz, scalars=None, scalar_range=None, *, view=None):
        """更新点云。view 可指定 (位置, 前向, 上向, 最远距离)，用于第一人称视角。"""
        xyz = np.ascontiguousarray(xyz, dtype=np.float32)
        n = len(xyz)
        self._points.SetData(ns.numpy_to_vtk(xyz, deep=1))

        # verts 只是 [1, i] 的序列,点数没变就不用重建
        if n != self._n_verts:
            conn = np.empty(2 * n, dtype=_ID_DTYPE)
            conn[0::2] = 1
            conn[1::2] = np.arange(n, dtype=_ID_DTYPE)
            cells = vtk.vtkCellArray()
            cells.SetCells(n, ns.numpy_to_vtkIdTypeArray(conn, deep=1))
            self._poly.SetVerts(cells)
            self._n_verts = n

        if scalars is None:
            self._poly.GetPointData().SetScalars(None)
            self._mapper.SetScalarModeToDefault()
            self._mapper.SetColorModeToMapScalars()
            self._mapper.SetScalarVisibility(0)
        elif np.ndim(scalars) == 2:
            # RGB 每点上色: 直接用作颜色,不再走色带(LUT)
            colors = ns.numpy_to_vtk(
                np.ascontiguousarray(scalars, dtype=np.uint8), deep=1)
            colors.SetName("RGB")
            self._poly.GetPointData().SetScalars(colors)
            self._mapper.SetScalarModeToUsePointData()
            self._mapper.SetColorModeToDirectScalars()
            self._mapper.SetScalarVisibility(1)
        else:
            s = np.ascontiguousarray(scalars, dtype=np.float32)
            self._poly.GetPointData().SetScalars(ns.numpy_to_vtk(s, deep=1))
            self._mapper.SetScalarModeToDefault()
            self._mapper.SetColorModeToMapScalars()
            self._mapper.SetScalarVisibility(1)
            if scalar_range is not None:
                self._mapper.SetScalarRange(scalar_range[0], scalar_range[1])

        self._poly.Modified()
        if view is not None:
            position, forward, up, distance = view
            cam = self._ren.GetActiveCamera()
            cam.ParallelProjectionOff()
            cam.SetPosition(*position)
            cam.SetFocalPoint(*(position + forward))
            cam.SetViewUp(*up)
            cam.SetViewAngle(70.0)
            cam.SetClippingRange(min(0.02, distance / 10.0), distance * 1.01)
            self.render()
            return

        self._cloud_bounds = _robust_bounds(xyz)
        self._recompute_bounds()
        if self._need_reset and n:
            self._need_reset = False
            self.reset_view()
        else:
            self._ren.ResetCameraClippingRange()
            self.render()

    def show_traj(self, xyz):
        """叠画轨迹折线(位姿位置)。少于 2 点则隐藏。"""
        if xyz is None:
            xyz = np.empty((0, 3), np.float32)
        else:
            xyz = np.ascontiguousarray(xyz, dtype=np.float32)
            if xyz.ndim != 2 or xyz.shape[1] != 3:
                xyz = np.empty((0, 3), np.float32)
        n = len(xyz)
        if n < 2:
            self._traj_actor.SetVisibility(0)
            self._traj_bounds = None
            self._recompute_bounds()
            if self._inited:
                self.render()
            return

        pts = vtk.vtkPoints()
        pts.SetData(ns.numpy_to_vtk(xyz, deep=1))
        self._traj_poly.SetPoints(pts)

        # 一条折线 + 每个位姿一个点,远看也看得见路径
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(n)
        for i in range(n):
            line.GetPointIds().SetId(i, i)
        lines = vtk.vtkCellArray()
        lines.InsertNextCell(line)
        self._traj_poly.SetLines(lines)

        conn = np.empty(2 * n, dtype=_ID_DTYPE)
        conn[0::2] = 1
        conn[1::2] = np.arange(n, dtype=_ID_DTYPE)
        verts = vtk.vtkCellArray()
        verts.SetCells(n, ns.numpy_to_vtkIdTypeArray(conn, deep=1))
        self._traj_poly.SetVerts(verts)
        self._traj_poly.Modified()

        self._traj_bounds = _robust_bounds(xyz)
        self._recompute_bounds()
        self._traj_actor.SetVisibility(1 if self._traj_on else 0)
        if self._need_reset and (self._cloud_bounds is not None or n):
            self._need_reset = False
            self.reset_view()
        else:
            self._ren.ResetCameraClippingRange()
            self.render()

    def clear_traj(self):
        self.show_traj(np.empty((0, 3), np.float32))

    def set_traj_visible(self, visible):
        """显示或隐藏已加载的轨迹折线。"""
        self._traj_on = bool(visible)
        has = self._traj_poly.GetNumberOfPoints() >= 2
        self._traj_actor.SetVisibility(1 if (self._traj_on and has) else 0)
        self.render()

    def show_loops(self, segments):
        """叠画回环边。segments 为 Nx2x3,每行是 (起点, 终点) 世界坐标。"""
        if segments is None:
            segments = np.empty((0, 2, 3), np.float32)
        else:
            segments = np.ascontiguousarray(segments, dtype=np.float32)
            if segments.ndim != 3 or segments.shape[1:] != (2, 3):
                segments = np.empty((0, 2, 3), np.float32)
        n = len(segments)
        if n < 1:
            self._loop_actor.SetVisibility(0)
            self._loop_bounds = None
            self._recompute_bounds()
            if self._inited:
                self.render()
            return

        pts = segments.reshape(-1, 3)
        vpts = vtk.vtkPoints()
        vpts.SetData(ns.numpy_to_vtk(pts, deep=1))
        self._loop_poly.SetPoints(vpts)

        conn = np.empty(3 * n, dtype=_ID_DTYPE)
        conn[0::3] = 2
        conn[1::3] = np.arange(0, 2 * n, 2, dtype=_ID_DTYPE)
        conn[2::3] = np.arange(1, 2 * n, 2, dtype=_ID_DTYPE)
        lines = vtk.vtkCellArray()
        lines.SetCells(n, ns.numpy_to_vtkIdTypeArray(conn, deep=1))
        self._loop_poly.SetLines(lines)
        self._loop_poly.Modified()

        self._loop_bounds = _robust_bounds(pts)
        self._recompute_bounds()
        self._loop_actor.SetVisibility(1 if self._loop_on else 0)
        if self._need_reset and (self._cloud_bounds is not None or n):
            self._need_reset = False
            self.reset_view()
        else:
            self._ren.ResetCameraClippingRange()
            self.render()

    def clear_loops(self):
        self.show_loops(np.empty((0, 2, 3), np.float32))

    def set_loops_visible(self, visible):
        """显示或隐藏已加载的回环边。"""
        self._loop_on = bool(visible)
        has = self._loop_poly.GetNumberOfLines() >= 1
        self._loop_actor.SetVisibility(1 if (self._loop_on and has) else 0)
        self.render()

    def _clear_kf_actors(self):
        if self._ren is None:
            self._kf_actors = []
            return
        for actor in self._kf_actors:
            self._ren.RemoveActor(actor)
        self._kf_actors = []

    def show_kf_labels(self, ids, xyz):
        """在位姿位置叠关键帧编号。ids 与 xyz 等长。"""
        self._clear_kf_actors()
        if ids is None or xyz is None:
            ids = np.empty(0, np.int64)
            xyz = np.empty((0, 3), np.float32)
        else:
            ids = np.asarray(ids, dtype=np.int64).reshape(-1)
            xyz = np.ascontiguousarray(xyz, dtype=np.float32).reshape(-1, 3)
            if len(ids) != len(xyz):
                ids = np.empty(0, np.int64)
                xyz = np.empty((0, 3), np.float32)
        n = len(ids)
        if n < 1:
            self._kf_bounds = None
            self._recompute_bounds()
            if self._inited:
                self.render()
            return

        for i in range(n):
            actor = vtk.vtkBillboardTextActor3D()
            actor.SetInput(str(int(ids[i])))
            actor.SetPosition(float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2]))
            tp = actor.GetTextProperty()
            tp.SetFontSize(18)
            tp.SetColor(1.0, 0.95, 0.85)
            tp.SetBold(1)
            tp.SetShadow(1)
            actor.SetVisibility(1 if self._kf_on else 0)
            self._ren.AddActor(actor)
            self._kf_actors.append(actor)

        self._kf_bounds = _robust_bounds(xyz)
        self._recompute_bounds()
        if self._need_reset and (self._cloud_bounds is not None or n):
            self._need_reset = False
            self.reset_view()
        else:
            self._ren.ResetCameraClippingRange()
            self.render()

    def clear_kf_labels(self):
        self.show_kf_labels(None, None)

    def set_kf_labels_visible(self, visible):
        """显示或隐藏已加载的关键帧编号。"""
        self._kf_on = bool(visible)
        vis = 1 if self._kf_on else 0
        for actor in self._kf_actors:
            actor.SetVisibility(vis)
        self.render()

    def clear(self):
        self.clear_traj()
        self.clear_loops()
        self.clear_kf_labels()
        self.show_cloud(np.empty((0, 3), np.float32))
        self._need_reset = True

    def set_point_size(self, size):
        self._actor.GetProperty().SetPointSize(int(size))
        self.render()

    def set_axes_visible(self, visible):
        """显示或隐藏世界坐标系 XYZ 轴。"""
        self._axes.SetVisibility(1 if visible else 0)
        self.render()

    def reset_view(self):
        """回到默认的斜后上方视角;ResetCamera 保方向、只调距离。"""
        cam = self._ren.GetActiveCamera()
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.SetFocalPoint(0.0, 0.0, 0.0)
        cam.SetPosition(-1.0, -1.0, 0.6)
        # 按稳健包围盒取景,否则几个远处离群点会把画面拉得极远、主体缩成一小团
        if self._bounds is not None:
            self._ren.ResetCamera(self._bounds)
        else:
            self._ren.ResetCamera()
        self._ren.ResetCameraClippingRange()
        self.render()

    def arm_reset(self):
        """标记下一帧到达时重置视角(换 topic / 换包用)。"""
        self._need_reset = True


# ────────────────────────── 取帧线程 ──────────────────────────

def open_bag_ro(path):
    """只读打开 bag。skip_index 避免一打开就把每条消息索引扫完(大包会卡好几秒)。"""
    try:
        return rosbag.Bag(path, "r", skip_index=True)
    except TypeError:
        return rosbag.Bag(path, "r")
    except Exception:
        return rosbag.Bag(path, "r", allow_unindexed=True)


def _topic_conn_ids(bag, topic):
    return [c.id for c in bag._get_connections(topic)]


def _chunk_counts(bag, conn_ids):
    """每个 chunk 里该 topic 的消息数(来自 chunk info,不用扫逐条索引)。"""
    ids = conn_ids
    n = len(bag._chunks)
    counts = np.zeros(n, dtype=np.int64)
    for i, ch in enumerate(bag._chunks):
        s = 0
        for cid in ids:
            s += ch.connection_counts.get(cid, 0)
        counts[i] = s
    return counts


def _read_chunk_topic_index(bag, chunk_info, conn_ids):
    """只读这一个 chunk 后面的 INDEX 记录,返回该 topic 的 IndexEntry 列表。"""
    hdr = bag._chunk_headers.get(chunk_info.pos)
    if hdr is None:
        bag._file.seek(chunk_info.pos)
        hdr = bag._reader.read_chunk_header()
        bag._chunk_headers[chunk_info.pos] = hdr
    bag._curr_chunk_info = chunk_info
    bag._file.seek(hdr.data_pos + hdr.compressed_size)
    want = set(conn_ids)
    entries = []
    for _ in range(len(chunk_info.connection_counts)):
        cid, index = bag._reader.read_connection_index_record()
        if cid in want:
            entries.extend(index)
    if len(conn_ids) > 1 and len(entries) > 1:
        entries.sort(key=lambda e: e.time.to_nsec())
    return entries


def intensity_of(fields):
    """取强度数组,没有则 None。"""
    return _lookup_field(fields, _COLOR_FIELDS[COLOR_INTENSITY])


class CloudSeekThread(QThread):
    """常驻一个打开的 rosbag,按帧索引随机取帧。

    大包不扫全量消息索引:用 chunk info 的条数做进度条,取帧时只读那一个 chunk。
    rosbag.Bag 不是线程安全的,所有 bag 访问都收在这个线程里。
    只处理最新的一次请求 —— 拖进度条时中间那些位置直接丢掉,这样才跟手。
    """
    indexed = pyqtSignal(object, str)        # (帧时间 ndarray | None, 错误信息)
    frame = pyqtSignal(int, object, object, str)  # (帧号, xyz | None, fields | None, 错误)

    def __init__(self, path, topic, datatype, bag_start, max_points=MAX_POINTS):
        super().__init__()
        self.path = path
        self.topic = topic
        self.datatype = datatype
        self.bag_start = bag_start
        self.max_points = int(max_points)
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._pending = None
        self._quit = False

    def request(self, idx):
        self._mutex.lock()
        self._pending = int(idx)
        self._cond.wakeAll()
        self._mutex.unlock()

    def stop(self):
        self._mutex.lock()
        self._quit = True
        self._cond.wakeAll()
        self._mutex.unlock()

    def _read_frame(self, bag, idx, conn_ids, cumsum, cache):
        k = int(np.searchsorted(cumsum, idx, side="right"))
        if k >= len(bag._chunks):
            raise RuntimeError("帧号超出范围")
        prev = 0 if k == 0 else int(cumsum[k - 1])
        local = idx - prev
        if cache[0] != k:
            cache[0] = k
            cache[1] = _read_chunk_topic_index(bag, bag._chunks[k], conn_ids)
        entries = cache[1]
        if local < 0 or local >= len(entries):
            raise RuntimeError("chunk 内帧号不对: %d/%d" % (local, len(entries)))
        _, msg, stamp = bag._read_message(entries[local].position)
        xyz, fields = decode_cloud(msg, self.datatype)
        if len(xyz) > self.max_points:
            step = int(np.ceil(len(xyz) / float(self.max_points)))
            xyz = xyz[::step]
            fields = {k: v[::step] for k, v in fields.items()}
        t_rel = stamp.to_sec() - self.bag_start
        return xyz, fields, t_rel

    def run(self):
        try:
            bag = open_bag_ro(self.path)
        except Exception as e:
            self.indexed.emit(None, str(e))
            return
        conn_ids = _topic_conn_ids(bag, self.topic)
        cache = [-1, None]  # [chunk_idx, entries]
        try:
            if conn_ids and getattr(bag, "_chunks", None):
                counts = _chunk_counts(bag, conn_ids)
                n = int(counts.sum())
                if n <= 0:
                    self.indexed.emit(None, "topic 中没有消息: %s" % self.topic)
                    return
                cumsum = np.cumsum(counts)
                t0 = t1 = None
                for ch, c in zip(bag._chunks, counts):
                    if c <= 0:
                        continue
                    ts, te = ch.start_time.to_sec(), ch.end_time.to_sec()
                    t0 = ts if t0 is None else min(t0, ts)
                    t1 = te if t1 is None else max(t1, te)
                t0 = (t0 if t0 is not None else self.bag_start) - self.bag_start
                t1 = (t1 if t1 is not None else self.bag_start) - self.bag_start
                times = (np.linspace(t0, t1, n, dtype=np.float64)
                         if n > 1 else np.array([t0], dtype=np.float64))
                self.indexed.emit(times, "")
                while True:
                    self._mutex.lock()
                    while self._pending is None and not self._quit:
                        self._cond.wait(self._mutex)
                    if self._quit:
                        self._mutex.unlock()
                        break
                    idx = self._pending
                    self._pending = None
                    self._mutex.unlock()
                    if not 0 <= idx < n:
                        continue
                    try:
                        xyz, fields, t_rel = self._read_frame(
                            bag, idx, conn_ids, cumsum, cache)
                        times[idx] = t_rel
                        self.frame.emit(idx, xyz, fields, "")
                    except Exception as e:
                        self.frame.emit(idx, None, None, str(e))
                return

            # 旧包 / 无 chunk:退回扫全量索引
            try:
                conns = list(bag._get_connections(self.topic))
                entries = list(bag._get_entries(conns))
            except Exception as e:
                self.indexed.emit(
                    None, "读取索引失败(包可能未建索引,先跑 rosbag reindex): %s" % e)
                return
            if not entries:
                self.indexed.emit(None, "topic 中没有消息: %s" % self.topic)
                return
            positions = [e.position for e in entries]
            times = np.array([e.time.to_sec() - self.bag_start for e in entries],
                             dtype=np.float64)
            self.indexed.emit(times, "")
            while True:
                self._mutex.lock()
                while self._pending is None and not self._quit:
                    self._cond.wait(self._mutex)
                if self._quit:
                    self._mutex.unlock()
                    break
                idx = self._pending
                self._pending = None
                self._mutex.unlock()
                if not 0 <= idx < len(positions):
                    continue
                try:
                    _, msg, _ = bag._read_message(positions[idx])
                    xyz, fields = decode_cloud(msg, self.datatype)
                    if len(xyz) > self.max_points:
                        step = int(np.ceil(len(xyz) / float(self.max_points)))
                        xyz = xyz[::step]
                        fields = {k: v[::step] for k, v in fields.items()}
                    self.frame.emit(idx, xyz, fields, "")
                except Exception as e:
                    self.frame.emit(idx, None, None, str(e))
        finally:
            bag.close()


# ────────────────────────── PCD 导出 ──────────────────────────

def write_pcd(path, xyz, intensity=None):
    """写 binary PCD,给「用 pcl_viewer 打开当前帧」用。"""
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    n = len(xyz)
    if intensity is None:
        fields, data = "x y z", xyz
    else:
        fields = "x y z intensity"
        data = np.empty((n, 4), dtype=np.float32)
        data[:, :3] = xyz
        data[:, 3] = intensity
    ncol = data.shape[1]
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS %s\n"
        "SIZE %s\n"
        "TYPE %s\n"
        "COUNT %s\n"
        "WIDTH %d\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        "POINTS %d\n"
        "DATA binary\n"
    ) % (fields, " ".join(["4"] * ncol), " ".join(["F"] * ncol),
         " ".join(["1"] * ncol), n, n)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(data).tobytes())
    return path


def topic_stem(topic):
    """/front_up/rslidar_points → front_up_rslidar_points,给文件名用。"""
    s = (topic or "").strip().strip("/").replace("/", "_")
    return s or "lidar"


def list_cloud_topics(bag_path):
    """读 bag 索引,返回 (start, end, [(topic, msg_type, count), ...])。"""
    bag = open_bag_ro(bag_path)
    try:
        topics = bag.get_type_and_topic_info().topics
        clouds = [(name, t.msg_type, t.message_count)
                  for name, t in sorted(topics.items())
                  if is_cloud_type(t.msg_type)]
        return bag.get_start_time(), bag.get_end_time(), clouds
    finally:
        bag.close()


def _nearest_topic_entry(bag, topic, t_abs):
    """按时刻找该 topic 最近的一条,只读邻近 chunk 的 INDEX。"""
    conn_ids = _topic_conn_ids(bag, topic)
    if not conn_ids:
        return None, 0
    counts = _chunk_counts(bag, conn_ids)
    n_frames = int(counts.sum())
    if n_frames <= 0:
        return None, 0
    pad = 0.3
    cands = []
    for i, ch in enumerate(bag._chunks):
        if counts[i] <= 0:
            continue
        ts, te = ch.start_time.to_sec(), ch.end_time.to_sec()
        if te < t_abs - pad or ts > t_abs + pad:
            continue
        cands.append(ch)
    if not cands:
        # 没有落在窗口里,取时间上最近的那个有数据的 chunk
        best_i, best_d = None, None
        for i, ch in enumerate(bag._chunks):
            if counts[i] <= 0:
                continue
            mid = 0.5 * (ch.start_time.to_sec() + ch.end_time.to_sec())
            d = abs(mid - t_abs)
            if best_d is None or d < best_d:
                best_i, best_d = i, d
        if best_i is None:
            return None, n_frames
        cands = [bag._chunks[best_i]]
    best_e, best_dt = None, None
    for ch in cands:
        for e in _read_chunk_topic_index(bag, ch, conn_ids):
            dt = abs(e.time.to_sec() - t_abs)
            if best_dt is None or dt < best_dt:
                best_e, best_dt = e, dt
    return best_e, n_frames


def extract_synced_clouds(bag_path, bag_start, t_rel, items, out_dir,
                          log=None, aborted=None):
    """按相对包头的时刻,每台雷达取最近一帧写成 PCD。

    items: [(role, topic, datatype), ...], role 为 'master' / 'slave'。
    返回 [{role, topic, path, dt, n, t_rel, idx, n_frames}, ...]。
    """
    t_abs = float(bag_start) + float(t_rel)
    os.makedirs(out_dir, exist_ok=True)
    bag = open_bag_ro(bag_path)
    results = []
    try:
        for role, topic, datatype in items:
            if aborted and aborted():
                raise RuntimeError("已取消")
            entry, n_frames = _nearest_topic_entry(bag, topic, t_abs)
            if entry is None:
                raise RuntimeError("topic 中没有消息: %s" % topic)
            hit_t = entry.time.to_sec()
            dt = hit_t - t_abs
            _, msg, _ = bag._read_message(entry.position)
            xyz, fields = decode_cloud(msg, datatype)
            inten = intensity_of(fields)
            fname = "%s_%s.pcd" % (role, topic_stem(topic))
            path = os.path.join(out_dir, fname)
            write_pcd(path, xyz, inten)
            rec = {
                "role": role, "topic": topic, "path": path,
                "dt": dt, "n": len(xyz),
                "t_rel": float(hit_t - bag_start),
                "idx": 0, "n_frames": n_frames,
            }
            results.append(rec)
            if log:
                log("%s  %s  %d 帧里最近一帧  Δt=%+.1f ms  %d 点\n  → %s"
                    % (role, topic, n_frames, dt * 1000.0, len(xyz), path))
    finally:
        bag.close()
    return results

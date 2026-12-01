"""沿轨迹从第一人称查看已经加载到地图坐标系的 PCD。"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from PyQt5.QtCore import QElapsedTimer, QSignalBlocker, Qt, QTimer
from PyQt5.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)

from cloud_view import CloudCanvas, _ID_DTYPE
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray


KEYFRAME_FPS = 5
LOAD_HINT = "请在上方加载点云和轨迹"
_EMPTY_POINTS = np.empty((0, 3), dtype=np.float32)


class PcdReplayData:
    """在线程中准备回放时间轴、姿态插值和地图近邻索引。"""

    def __init__(self, xyz, traj):
        self.xyz = xyz
        self.mesh = None
        self.positions = traj.xyz
        if not np.isfinite(self.positions).all() or not np.isfinite(traj.quat).all():
            raise ValueError("轨迹包含无效位姿")
        self.rotations = Rotation.from_quat(traj.quat)
        self.frame_count = len(traj)
        times = traj.ts - traj.ts[0]
        self.fixed_rate = (
            not traj.has_timestamps
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0))
        if self.fixed_rate:
            times = np.arange(self.frame_count, dtype=np.float64) / KEYFRAME_FPS
        self.times = times
        self.duration = float(times[-1])
        self._slerp = Slerp(times, self.rotations) if self.frame_count >= 2 else None
        self._tree = cKDTree(xyz)

    def sample(self, elapsed, radius):
        i = int(np.searchsorted(self.times, elapsed, side="right")) - 1
        position = self.positions[i]
        if i + 1 < self.frame_count and elapsed > self.times[i]:
            fraction = (elapsed - self.times[i]) / (self.times[i + 1] - self.times[i])
            position = position + fraction * (self.positions[i + 1] - position)
            rotation = self._slerp(elapsed).as_matrix()
        else:
            rotation = self.rotations[i].as_matrix()

        # 先按欧氏距离裁出局部地图，再由透视相机裁出前方视野。
        indices = self._tree.query_ball_point(position, radius)
        # 位姿为 T_map_body，机体 +X 向前、+Z 向上。
        view = (position, rotation[:, 0], rotation[:, 2], radius)
        return i, indices, view


class PcdReplayCanvas(CloudCanvas):
    def __init__(self):
        super().__init__()
        self._ren.SetBackground(0.05, 0.07, 0.10)
        self._ren.SetBackground2(0.12, 0.16, 0.21)
        self._ren.GradientBackgroundOn()
        self._lut.SetSaturationRange(0.58, 0.58)
        self._lut.Build()

        self._view_sphere = vtk.vtkSphere()
        self._mesh_clip = vtk.vtkClipPolyData()
        self._mesh_clip.SetClipFunction(self._view_sphere)
        self._mesh_clip.InsideOutOn()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(self._mesh_clip.GetOutputPort())
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        self._mesh_actor = vtk.vtkActor()
        self._mesh_actor.SetMapper(mapper)
        material = self._mesh_actor.GetProperty()
        material.SetAmbient(0.55)
        material.SetDiffuse(0.45)
        self._ren.AddActor(self._mesh_actor)
        self._mesh_actor.VisibilityOff()

    def set_mesh(self, mesh):
        poly = vtk.vtkPolyData()
        if mesh is not None:
            xyz, faces, colors = mesh
            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(xyz, deep=1))
            poly.SetPoints(points)
            connectivity = np.empty((len(faces), 4), dtype=_ID_DTYPE)
            connectivity[:, 0] = 3
            connectivity[:, 1:] = faces
            cells = vtk.vtkCellArray()
            cells.SetCells(len(faces), numpy_to_vtkIdTypeArray(connectivity.ravel(), deep=1))
            poly.SetPolys(cells)
            poly.GetCellData().SetScalars(numpy_to_vtk(colors, deep=1))
        self._mesh_clip.SetInputData(poly)
        self._mesh_actor.VisibilityOff()

    def show_frame(self, xyz, scalars, scalar_range, view, setback, show_mesh):
        position, forward, up, radius = view
        self._mesh_actor.SetVisibility(show_mesh)
        if show_mesh:
            self._view_sphere.SetCenter(*position)
            self._view_sphere.SetRadius(radius)
        self._actor.GetProperty().SetPointSize(2.5 if show_mesh else 4.0)
        # Keep the map crop around the trajectory, independently of camera setback.
        camera_view = (position - setback * forward, forward, up, radius + setback)
        self.show_cloud(xyz, scalars, scalar_range, view=camera_view)


class PcdReplayPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = None
        self._scalars = None
        self._scalar_range = None
        self._elapsed = 0.0
        self._started_at = 0.0
        self._speed = 0.5
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.timeout.connect(self._advance)

        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.b_play = QPushButton("播放")
        self.b_play.clicked.connect(self._toggle)
        controls.addWidget(self.b_play)
        self.b_restart = QPushButton("从头播放")
        self.b_restart.clicked.connect(self._restart)
        controls.addWidget(self.b_restart)
        controls.addWidget(QLabel("播放速度"))
        self.sp_speed = QDoubleSpinBox()
        self.sp_speed.setRange(0.10, 4.0)
        self.sp_speed.setSingleStep(0.10)
        self.sp_speed.setSuffix("×")
        self.sp_speed.setValue(self._speed)
        self.sp_speed.setKeyboardTracking(False)
        self.sp_speed.setToolTip("1× 为基准速度，播放过程中也可调整")
        self.sp_speed.valueChanged.connect(self._set_speed)
        controls.addWidget(self.sp_speed)
        self.ck_planes = QCheckBox("显示平面")
        self.ck_planes.setChecked(True)
        self.ck_planes.toggled.connect(self._draw)
        controls.addWidget(self.ck_planes)
        controls.addStretch(1)
        controls.addWidget(QLabel("镜头后移"))
        self.sp_setback = QDoubleSpinBox()
        self.sp_setback.setRange(0.0, 2.0)
        self.sp_setback.setSingleStep(0.10)
        self.sp_setback.setSuffix(" m")
        self.sp_setback.setValue(0.50)
        self.sp_setback.setKeyboardTracking(False)
        self.sp_setback.setToolTip("沿轨迹朝向往后移动镜头，0 m 对应轨迹原位")
        self.sp_setback.valueChanged.connect(self._draw)
        controls.addWidget(self.sp_setback)
        controls.addWidget(QLabel("视野距离"))
        self.sp_radius = QDoubleSpinBox()
        self.sp_radius.setRange(0.10, 100.0)
        self.sp_radius.setSingleStep(0.5)
        self.sp_radius.setSuffix(" m")
        self.sp_radius.setValue(2.0)
        self.sp_radius.setKeyboardTracking(False)
        self.sp_radius.setToolTip("只显示在前方视野内、且距离当前轨迹位置不超过此值的点云和面片")
        self.sp_radius.valueChanged.connect(self._draw)
        controls.addWidget(self.sp_radius)
        layout.addLayout(controls)

        timeline = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setToolTip("拖动以定位关键帧")
        self.slider.sliderPressed.connect(self.pause)
        self.slider.valueChanged.connect(self._seek)
        timeline.addWidget(self.slider, 1)
        self.status = QLabel()
        self.status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        timeline.addWidget(self.status)
        layout.addLayout(timeline)

        self.canvas = PcdReplayCanvas()
        self.canvas.setMinimumSize(320, 240)
        self.canvas.setEnabled(False)
        self.canvas.set_axes_visible(False)
        layout.addWidget(self.canvas, 1)
        self.set_data(None)

    def set_data(self, data, scalars=None, scalar_range=None, *, hint=LOAD_HINT):
        self.pause()
        self._data = data
        self._elapsed = 0.0
        mesh = data.mesh if data is not None else None
        self.canvas.set_mesh(mesh)
        frames = data.frame_count if data is not None else 0
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, max(0, frames - 1))
            self.slider.setValue(0)
        self.b_play.setEnabled(frames > 1)
        self.b_restart.setEnabled(frames > 1)
        self.slider.setEnabled(frames > 1)
        self.sp_speed.setEnabled(frames > 1)
        self.sp_setback.setEnabled(frames > 0)
        self.sp_radius.setEnabled(frames > 0)
        self.ck_planes.setEnabled(mesh is not None)
        self.ck_planes.setToolTip(
            "叠加点云中拟合的平面面片" if mesh is not None else "当前没有可显示的平面面片")
        self.status.setText(hint if data is None else "")
        self.set_colors(scalars, scalar_range)

    def set_colors(self, scalars, scalar_range):
        self._scalars = scalars
        self._scalar_range = scalar_range
        self._draw()

    def pause(self):
        self._timer.stop()
        self.b_play.setText("播放")

    def _toggle(self):
        if self._timer.isActive():
            self.pause()
        elif self._data is not None and self._data.frame_count > 1:
            if self._elapsed >= self._data.duration:
                self._elapsed = 0.0
            self._start()

    def _restart(self):
        self._elapsed = 0.0
        self._start()

    def _start(self):
        self._draw()
        self._started_at = self._elapsed
        self._clock.start()
        self.b_play.setText("暂停")
        self._timer.start()

    def _seek(self, frame):
        if self._data is None:
            return
        self.pause()
        self._elapsed = float(self._data.times[frame])
        self._draw()

    def _set_speed(self, speed):
        if self._timer.isActive():
            # 先按旧倍速推进到当前时刻，再从该位置开始按新倍速计时。
            self._started_at += self._clock.restart() * 1e-3 * self._speed
        self._speed = speed

    def _advance(self):
        elapsed = self._clock.nsecsElapsed() * 1e-9
        self._elapsed = min(
            self._data.duration, self._started_at + elapsed * self._speed)
        if self._elapsed >= self._data.duration:
            self.pause()
        self._draw()

    def _draw(self, *_):
        if not self.isVisible():
            return
        if self._data is None:
            self.canvas.show_cloud(_EMPTY_POINTS)
            return
        frame, indices, view = self._data.sample(self._elapsed, self.sp_radius.value())
        scalars = self._scalars[indices] if self._scalars is not None else None
        self.canvas.show_frame(
            self._data.xyz[indices], scalars, self._scalar_range, view, self.sp_setback.value(),
            self.ck_planes.isChecked() and self._data.mesh is not None)
        with QSignalBlocker(self.slider):
            self.slider.setValue(frame)
        rate = "   ·   基准 %d 帧/秒" % KEYFRAME_FPS if self._data.fixed_rate else ""
        self.status.setText("第 %d / %d 帧   ·   轨迹 %.1f / %.1f 秒%s" % (
            frame + 1, self._data.frame_count, self._elapsed, self._data.duration, rate))

    def showEvent(self, event):
        super().showEvent(event)
        self._draw()

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)

    def shutdown(self):
        self.pause()
        self.canvas.shutdown()

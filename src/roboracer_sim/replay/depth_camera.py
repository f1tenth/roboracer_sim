"""Depth images from the car's camera, rendered by MuJoCo for replays.

State-observation runs (pure pursuit, teleop, PPO on state) never render
images, so their replays had no depth to show. :class:`DepthCamera` renders
the physics scene (terrain heightfield, walls, obstacles) from a fixed camera
on the chassis with MuJoCo's own renderer, the same model a vision policy
sees, and returns linear optical-axis depth normalised by ``depth_max``: the
replay format's ``depth`` field (``policy_normalized_linear``).

Rendering needs an OpenGL context. On Linux the camera uses EGL (no display
or window, any thread) unless ``MUJOCO_GL`` picks a backend; where no context
can be made, :func:`open_depth_camera` returns ``None`` and the run is
recorded without depth.
"""

from __future__ import annotations

import os
import sys
import threading
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

__all__ = ["DepthCamera", "DepthCameraConfig", "open_depth_camera"]


_BACKEND_LOCK = threading.Lock()


def _offscreen_renderer(mujoco: Any, model: Any, height: int, width: int) -> Any:
    """A ``mujoco.Renderer``, on EGL on Linux unless ``MUJOCO_GL`` says otherwise.

    MuJoCo picks its GL backend once, on import, and defaults to GLFW, which
    needs a display and the main thread. EGL needs neither, so the physics
    thread of a live session can render too.
    """

    if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
        try:
            from mujoco.egl import GLContext as EGLContext
            from mujoco.rendering.classic import gl_context
        except Exception:  # no EGL here: fall back to MuJoCo's default
            pass
        else:
            with _BACKEND_LOCK:
                default = gl_context.GLContext
                gl_context.GLContext = EGLContext
                try:
                    return mujoco.Renderer(model, height, width)
                except Exception:
                    pass
                finally:
                    gl_context.GLContext = default
    return mujoco.Renderer(model, height, width)


@dataclass(frozen=True, slots=True)
class DepthCameraConfig:
    """Which chassis camera to render, at what size and depth range."""

    camera: str = "zed"
    width: int = 128
    height: int = 72
    depth_min: float = 0.1
    depth_max: float = 10.0

    def __post_init__(self) -> None:
        if self.width < 8 or self.height < 8 or self.width > 1024 or self.height > 1024:
            raise ValueError("depth image width and height must be within 8..1024")
        if not 0.0 <= self.depth_min < self.depth_max:
            raise ValueError("depth range must satisfy 0 <= depth_min < depth_max")

    def manifest(self) -> dict[str, Any]:
        """The ``sensor_observation`` entry that tells the viewer how to draw it."""

        return {
            **asdict(self),
            "source": "mujoco_renderer",
            "stored_representation": "policy_normalized_linear",
            "source_depth_min": self.depth_min,
            "source_depth_max": self.depth_max,
        }


def depth_scene(model: Any, *, wall_rise: float = 0.15, others: int = 0) -> Any:
    """A static MuJoCo model of the world a camera on the car sees, plus an eye.

    The terrain heightfield is copied, but steep cells (rising more than
    ``wall_rise`` above a neighbour: scanned walls, posts) are flattened to
    the floor beside them and drawn as solid columns instead. A heightfield is
    drawn as triangles between cell centres, so a wall one or two cells thick
    or running diagonally would show as separate spikes with floor between
    them; columns keep it as continuous as the wall it was scanned from.
    Other static world primitives are copied as they are. The eye is a mocap
    body carrying a camera.
    """

    import mujoco
    from scipy import ndimage

    spec = mujoco.MjSpec()
    spec.stat.extent = float(model.stat.extent)
    spec.visual.map.znear = float(model.vis.map.znear)
    spec.visual.map.zfar = float(model.vis.map.zfar)
    # No multisampling: averaging depths across an edge invents surfaces
    # that are not there (stray near pixels on silhouettes).
    spec.visual.quality.offsamples = 0
    world = spec.worldbody
    primitive = {
        int(mujoco.mjtGeom.mjGEOM_PLANE),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_BOX),
    }
    for geom in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[geom]] != 0:
            continue  # the car
        kind = int(model.geom_type[geom])
        position = np.asarray(model.geom_pos[geom])  # world body: world frame
        if kind == int(mujoco.mjtGeom.mjGEOM_HFIELD):
            field = int(model.geom_dataid[geom])
            rows, columns = int(model.hfield_nrow[field]), int(model.hfield_ncol[field])
            size = np.asarray(model.hfield_size[field], dtype=np.float64)
            start = int(model.hfield_adr[field])
            elevation = (
                np.asarray(
                    model.hfield_data[start : start + rows * columns], np.float64
                ).reshape(rows, columns)
                * size[2]
            )
            floor = ndimage.minimum_filter(elevation, size=3, mode="nearest")
            steep = elevation - floor > wall_rise
            ground = np.where(steep, floor, elevation)
            low, high = float(ground.min()), float(ground.max())
            span = max(high - low, 1e-3)
            spec.add_hfield(
                name=f"terrain_{field}",
                nrow=rows,
                ncol=columns,
                size=[size[0], size[1], span, size[3]],
                userdata=((ground - low) / span).ravel().tolist(),
            )
            world.add_geom(
                type=mujoco.mjtGeom.mjGEOM_HFIELD,
                hfieldname=f"terrain_{field}",
                pos=[position[0], position[1], position[2] + low],
                quat=list(model.geom_quat[geom]),
            )
            _add_columns(world, mujoco, elevation, floor, steep, size, position)
        elif kind in primitive and (
            model.geom_group[geom] < 3
            or model.geom_contype[geom]
            or model.geom_conaffinity[geom]
        ):
            world.add_geom(
                type=mujoco.mjtGeom(kind),
                size=list(model.geom_size[geom]),
                pos=list(position),
                quat=list(model.geom_quat[geom]),
            )
    eye = world.add_body(name="eye", mocap=True)
    eye.add_camera(name="eye")
    # Other cars sharing the world: solid car-sized boxes moved to their poses.
    center, half = _car_box(model)
    for index in range(others):
        car = world.add_body(name=f"other{index}", mocap=True, pos=[0.0, 0.0, -1000.0])
        car.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(center))
    return spec.compile()


def _car_box(model: Any) -> tuple[np.ndarray, np.ndarray]:
    """The car's collision footprint in its chassis frame: centre and half sizes."""

    import mujoco

    chassis = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    origin = data.xpos[chassis]
    rotation = data.xmat[chassis].reshape(3, 3)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for geom in range(model.ngeom):
        if model.body_rootid[model.geom_bodyid[geom]] != chassis:
            continue
        if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        local = rotation.T @ (data.geom_xpos[geom] - origin)
        size = np.asarray(model.geom_size[geom], dtype=np.float64)
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            extent = size
        elif kind == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            extent = np.array((size[0], size[0], size[1]))  # radius, radius, half length
        elif kind == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            extent = np.array((size[0], size[0], size[1] + size[0]))
        else:
            extent = np.full(3, float(model.geom_rbound[geom]))
        orientation = rotation.T @ data.geom_xmat[geom].reshape(3, 3)
        reach_xyz = np.abs(orientation @ np.diag(extent)).sum(axis=1)
        low = np.minimum(low, local - reach_xyz)
        high = np.maximum(high, local + reach_xyz)
    if not np.isfinite(low).all():
        return np.zeros(3), np.array((0.25, 0.12, 0.08))
    return 0.5 * (low + high), 0.5 * (high - low)


def _add_columns(
    world: Any,
    mujoco: Any,
    elevation: np.ndarray,
    floor: np.ndarray,
    steep: np.ndarray,
    size: np.ndarray,
    origin: np.ndarray,
    *,
    tolerance: float = 0.03,
) -> None:
    """Solid boxes for steep heightfield cells, merged along rows of equal height."""

    rows, columns = elevation.shape
    dx = 2.0 * size[0] / max(columns - 1, 1)
    dy = 2.0 * size[1] / max(rows - 1, 1)
    # A little wider than a cell, so diagonal runs of wall leave no pinholes.
    half_y = 0.6 * dy
    for row in range(rows):
        y = origin[1] - size[1] + row * dy
        column = 0
        while column < columns:
            if not steep[row, column]:
                column += 1
                continue
            top, bottom = elevation[row, column], floor[row, column]
            end = column + 1
            while (
                end < columns
                and steep[row, end]
                and abs(elevation[row, end] - top) < tolerance
                and abs(floor[row, end] - bottom) < tolerance
            ):
                top = max(top, elevation[row, end])
                bottom = min(bottom, floor[row, end])
                end += 1
            x0 = origin[0] - size[0] + column * dx
            x1 = origin[0] - size[0] + (end - 1) * dx
            world.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.5 * (x1 - x0) + 0.6 * dx, half_y, 0.5 * (top - bottom)],
                pos=[0.5 * (x0 + x1), y, origin[2] + 0.5 * (top + bottom)],
            )
            column = end


class DepthCamera:
    """Renders normalised depth from one chassis camera for given joint positions.

    The car model only places the camera; the image is rendered from
    :func:`depth_scene`, the static world without the car (the real camera,
    mounted on top, does not see its own car either).

    Not thread-safe: create, use, and close it on one thread (the OpenGL
    context belongs to the thread that made it).
    """

    def __init__(
        self, model: Any, config: DepthCameraConfig | None = None, *, others: int = 0
    ) -> None:
        import mujoco

        self.config = config or DepthCameraConfig()
        self._mujoco = mujoco
        camera = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.config.camera))
        if camera < 0:
            raise ValueError(f"the vehicle model has no camera named {self.config.camera!r}")
        self._camera = camera
        self._model = model
        self._data = mujoco.MjData(model)
        self._scene = depth_scene(model, others=others)
        self._others = [
            int(self._scene.body(f"other{index}").mocapid[0]) for index in range(others)
        ]
        self._eye = int(self._scene.body("eye").mocapid[0])
        self._scene.cam_fovy[0] = float(model.cam_fovy[camera])
        self._scene_data = mujoco.MjData(self._scene)
        self._quaternion = np.zeros(4)
        self._renderer = _offscreen_renderer(
            mujoco, self._scene, self.config.height, self.config.width
        )
        self._renderer.enable_depth_rendering()

    def render(self, qpos: Any, others: Sequence[tuple[Any, Any]] = ()) -> np.ndarray:
        """Depth for this pose as ``float16`` ``(height, width)`` in ``[0, 1]``.

        Values are metric depth along the optical axis divided by
        ``depth_max``; nothing within range (sky, open space) reads 1.
        ``others`` gives other cars' chassis poses (position, wxyz quaternion)
        when several share the world.
        """

        mujoco = self._mujoco
        qpos = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if qpos.shape[0] != self._model.nq:
            raise ValueError(
                f"qpos has {qpos.shape[0]} values; the model needs {self._model.nq}"
            )
        self._data.qpos[:] = qpos
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_camlight(self._model, self._data)
        mujoco.mju_mat2Quat(self._quaternion, self._data.cam_xmat[self._camera])
        self._scene_data.mocap_pos[self._eye] = self._data.cam_xpos[self._camera]
        self._scene_data.mocap_quat[self._eye] = self._quaternion
        for slot, mocap in enumerate(self._others):
            if slot < len(others):
                position, orientation = others[slot]
                self._scene_data.mocap_pos[mocap] = np.asarray(position, dtype=np.float64)
                self._scene_data.mocap_quat[mocap] = np.asarray(orientation, dtype=np.float64)
            else:
                self._scene_data.mocap_pos[mocap] = (0.0, 0.0, -1000.0)
        mujoco.mj_kinematics(self._scene, self._scene_data)
        mujoco.mj_camlight(self._scene, self._scene_data)
        self._renderer.update_scene(self._scene_data, camera=0)
        depth = np.asarray(self._renderer.render(), dtype=np.float32)
        normalised = np.nan_to_num(depth / self.config.depth_max, nan=1.0, posinf=1.0)
        # Quantise to millimetres-at-10-m steps so chunks compress well.
        return np.clip(np.round(normalised * 2048.0) / 2048.0, 0.0, 1.0).astype(np.float16)

    def close(self) -> None:
        renderer = getattr(self, "_renderer", None)
        if renderer is not None:
            self._renderer = None
            renderer.close()

    def __enter__(self) -> DepthCamera:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown order
        try:
            self.close()
        except Exception:
            pass


def open_depth_camera(
    model: Any, config: DepthCameraConfig | None = None
) -> DepthCamera | None:
    """A :class:`DepthCamera`, or ``None`` with a warning if it cannot render here."""

    try:
        camera = DepthCamera(model, config)
        camera.render(model.qpos0)
    except Exception as exc:  # no GL context, missing camera, ...
        warnings.warn(
            f"depth recording is off: could not render the car camera ({exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    return camera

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

import math
import os
import sys
import threading
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..car_shapes import car_part_bodies, car_parts

__all__ = ["DepthCamera", "DepthCameraConfig", "open_depth_camera"]


_BACKEND_LOCK = threading.Lock()


def _offscreen_renderer(mujoco: Any, model: Any, height: int, width: int) -> Any:
    """A ``mujoco.Renderer``, on EGL on Linux unless ``MUJOCO_GL`` says otherwise.

    MuJoCo picks its GL backend once, on import, and defaults to GLFW, which
    needs a display and the main thread. EGL needs neither, so the physics
    thread of a live session can render too. The scene buffer holds every geom
    in the model (MuJoCo drops whatever does not fit, and with it parts of the
    image: a hallway's wall columns alone run past MuJoCo's default 10 000).
    """

    max_geom = max(10_000, int(model.ngeom) + 1_000)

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
                    return mujoco.Renderer(model, height, width, max_geom=max_geom)
                except Exception:
                    pass
                finally:
                    gl_context.GLContext = default
    return mujoco.Renderer(model, height, width, max_geom=max_geom)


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

    return _build_scene(model, wall_rise=wall_rise, others=others)[0]


def _build_scene(
    model: Any,
    *,
    wall_rise: float = 0.15,
    others: int = 0,
    window: float | None = None,
) -> tuple[Any, _TerrainTiles | None]:
    """:func:`depth_scene`, and with ``window`` (metres) its terrain windowed.

    The camera sees only ``depth_max`` metres ahead, yet drawing a big
    track's whole heightfield (a million triangles and thousands of wall
    columns) took most of each image. With ``window`` set and a terrain much
    larger than that, the terrain is cut into tiles, and
    :class:`_TerrainTiles` shows only those the camera can see.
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
    terrain: _TerrainTiles | None = None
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
            normalised = (ground - low) / span
            centres, halves = _column_boxes(elevation, floor, steep, size, position)
            dx = 2.0 * size[0] / max(columns - 1, 1)
            dy = 2.0 * size[1] / max(rows - 1, 1)
            wx = min(columns, math.ceil(2.0 * window / dx) + 1) if window else columns
            wy = min(rows, math.ceil(2.0 * window / dy) + 1) if window else rows
            upright = np.allclose(model.geom_quat[geom], (1.0, 0.0, 0.0, 0.0))
            if terrain is None and upright and 2 * wx * wy <= rows * columns:
                origin = position[:2] - size[:2]
                terrain = _TerrainTiles(normalised.astype(np.float32), origin, (dx, dy))
                z = position[2] + low
                for index, (r0, r1, c0, c1) in enumerate(terrain.ranges):
                    nrow, ncol = r1 - r0 + 1, c1 - c0 + 1
                    name = f"terrain_{field}_{index}"
                    spec.add_hfield(
                        name=name,
                        nrow=nrow,
                        ncol=ncol,
                        size=[0.5 * (ncol - 1) * dx, 0.5 * (nrow - 1) * dy, span, size[3]],
                        userdata=[0.0] * (nrow * ncol),  # heights filled in by bind()
                    )
                    centre = origin + (dx * 0.5 * (c0 + c1), dy * 0.5 * (r0 + r1))
                    world.add_geom(
                        name=name,
                        type=mujoco.mjtGeom.mjGEOM_HFIELD,
                        hfieldname=name,
                        pos=[centre[0], centre[1], z],
                        rgba=[0.5, 0.5, 0.5, 0.0],
                    )
                for index, (centre, half) in enumerate(zip(centres, halves, strict=True)):
                    world.add_geom(
                        name=f"wall_{index}",
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=list(half),
                        pos=list(centre),
                        rgba=[0.5, 0.5, 0.5, 0.0],
                    )
                terrain.walls = (centres, halves)
                terrain.field = field
                continue
            spec.add_hfield(
                name=f"terrain_{field}",
                nrow=rows,
                ncol=columns,
                size=[size[0], size[1], span, size[3]],
                userdata=normalised.ravel().tolist(),
            )
            world.add_geom(
                type=mujoco.mjtGeom.mjGEOM_HFIELD,
                hfieldname=f"terrain_{field}",
                pos=[position[0], position[1], position[2] + low],
                quat=list(model.geom_quat[geom]),
            )
            for centre, half in zip(centres, halves, strict=True):
                world.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX, size=list(half), pos=list(centre)
                )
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
    # Other cars sharing the world, as the car itself: one mocap body per car
    # part (chassis, uprights, wheels) carrying that part's own meshes, posed
    # every frame from that car's joints (DepthCamera.render).
    if others:
        parts = car_parts(model, spec)
        for index in range(others):
            for body, geoms in parts:
                part = world.add_body(
                    name=f"other{index}_part{body}", mocap=True, pos=[0.0, 0.0, -1000.0]
                )
                for geom in geoms:
                    part.add_geom(**geom)
    scene = spec.compile()
    if terrain is not None:
        terrain.bind(scene)
    return scene, terrain


def _column_boxes(
    elevation: np.ndarray,
    floor: np.ndarray,
    steep: np.ndarray,
    size: np.ndarray,
    origin: np.ndarray,
    *,
    tolerance: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Solid boxes for steep heightfield cells, merged along rows of equal height.

    Returns their centres and half sizes, ``(n, 3)`` each.
    """

    rows, columns = elevation.shape
    dx = 2.0 * size[0] / max(columns - 1, 1)
    dy = 2.0 * size[1] / max(rows - 1, 1)
    # A little wider than a cell, so diagonal runs of wall leave no pinholes.
    half_y = 0.6 * dy
    centres: list[tuple[float, float, float]] = []
    halves: list[tuple[float, float, float]] = []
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
            halves.append((0.5 * (x1 - x0) + 0.6 * dx, half_y, 0.5 * (top - bottom)))
            centres.append((0.5 * (x0 + x1), y, origin[2] + 0.5 * (top + bottom)))
            column = end
    return np.asarray(centres, np.float64).reshape(-1, 3), np.asarray(
        halves, np.float64
    ).reshape(-1, 3)


class _TerrainTiles:
    """A big terrain drawn as tiles, showing only those the camera can see.

    The track's own heightfield cells, cut into ``TILE`` x ``TILE`` tiles that
    share their edge rows (so the triangles are exactly the whole field's),
    plus the wall columns, all uploaded to the GPU once. Each image shows
    only the tiles and columns overlapping the camera's view out to
    ``depth_max`` (a fully transparent geom is left out of MuJoCo's scene):
    beyond that the image reads "far" anyway. Moving the view uploads
    nothing, so it never stalls the simulation.
    """

    TILE = 32

    def __init__(
        self, ground: np.ndarray, origin: np.ndarray, cell: tuple[float, float]
    ) -> None:
        self.ground = ground
        self.origin = np.asarray(origin, np.float64)
        self.cell = np.asarray(cell, np.float64)
        rows, columns = ground.shape
        step = self.TILE
        self.ranges = [
            (r0, min(r0 + step, rows - 1), c0, min(c0 + step, columns - 1))
            for r0 in range(0, max(rows - 1, 1), step)
            for c0 in range(0, max(columns - 1, 1), step)
        ]
        self.walls: tuple[np.ndarray, np.ndarray] = (np.zeros((0, 3)), np.zeros((0, 3)))
        self.field = 0
        self._view: np.ndarray | None = None
        self._shown: np.ndarray | None = None

    def bind(self, scene: Any) -> None:
        """Fill the tiles' heights and note their geoms; before the renderer uploads them."""

        import mujoco

        geoms, boxes = [], []
        for index, (r0, r1, c0, c1) in enumerate(self.ranges):
            name = f"terrain_{self.field}_{index}"
            hfield = int(mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_HFIELD, name))
            start = int(scene.hfield_adr[hfield])
            patch = self.ground[r0 : r1 + 1, c0 : c1 + 1]
            scene.hfield_data[start : start + patch.size] = patch.ravel()
            geoms.append(int(mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, name)))
            low = self.origin + self.cell * (c0, r0)
            high = self.origin + self.cell * (c1, r1)
            boxes.append((*low, *high))
        centres, halves = self.walls
        for index in range(len(centres)):
            name = f"wall_{index}"
            geoms.append(int(mujoco.mj_name2id(scene, mujoco.mjtObj.mjOBJ_GEOM, name)))
        wall_boxes = np.column_stack(
            (centres[:, :2] - halves[:, :2], centres[:, :2] + halves[:, :2])
        ).reshape(-1, 4)
        self.geoms = np.asarray(geoms, dtype=np.int64)
        self.boxes = np.vstack((np.asarray(boxes, np.float64).reshape(-1, 4), wall_boxes))

    def set_view(self, depth_max: float, fovy_degrees: float, aspect: float) -> None:
        """The camera frustum out to ``depth_max``: its apex and far corners, camera frame."""

        b = depth_max * math.tan(math.radians(fovy_degrees) / 2.0)
        a = b * aspect
        # MuJoCo cameras look along -z, with x right and y up.
        corners = [(sx * a, sy * b, -depth_max) for sx in (-1, 1) for sy in (-1, 1)]
        self._view = np.array([(0.0, 0.0, 0.0), *corners])

    def update(self, scene: Any, position: np.ndarray, rotation: np.ndarray) -> None:
        """Show what overlaps the view from this camera pose, hide the rest."""

        view = self._view @ np.asarray(rotation).reshape(3, 3).T + position
        low, high = view[:, :2].min(axis=0), view[:, :2].max(axis=0)
        boxes = self.boxes
        shown = (
            (boxes[:, 2] >= low[0])
            & (boxes[:, 0] <= high[0])
            & (boxes[:, 3] >= low[1])
            & (boxes[:, 1] <= high[1])
        )
        if self._shown is not None and np.array_equal(shown, self._shown):
            return
        self._shown = shown
        scene.geom_rgba[self.geoms, 3] = shown.astype(np.float32)


class DepthCamera:
    """Renders normalised depth from one chassis camera for given joint positions.

    The car model only places the camera; the image is rendered from
    :func:`depth_scene`, the static world without the car (the real camera,
    mounted on top, does not see its own car either).

    Not thread-safe: create, use, and close it on one thread (the OpenGL
    context belongs to the thread that made it), or :meth:`detach` it there
    and carry on with it on one other.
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
        # Big terrains are tiled, showing only the tiles in view: worth it
        # when the terrain is much larger than the view (half its widest span).
        tan_v = math.tan(math.radians(float(model.cam_fovy[camera])) / 2.0)
        aspect = self.config.width / self.config.height
        far = self.config.depth_max
        corner = far * math.sqrt(1.0 + tan_v**2 * (1.0 + aspect**2))
        diagonal = 2.0 * far * tan_v * math.sqrt(1.0 + aspect**2)
        self._scene, self._terrain = _build_scene(
            model, others=others, window=0.5 * max(corner, diagonal)
        )
        self._parts = car_part_bodies(model) if others else []
        self._others = [
            [
                int(self._scene.body(f"other{index}_part{body}").mocapid[0])
                for body in self._parts
            ]
            for index in range(others)
        ]
        self._other_data = mujoco.MjData(model)
        self._eye = int(self._scene.body("eye").mocapid[0])
        self._scene.cam_fovy[0] = float(model.cam_fovy[camera])
        self._scene_data = mujoco.MjData(self._scene)
        self._quaternion = np.zeros(4)
        self._renderer = _offscreen_renderer(
            mujoco, self._scene, self.config.height, self.config.width
        )
        self._renderer.enable_depth_rendering()
        if self._terrain is not None:
            self._terrain.set_view(far, float(model.cam_fovy[camera]), aspect)

    def render(self, qpos: Any, others: Sequence[tuple[Any, Any]] = ()) -> np.ndarray:
        """Depth for this pose as ``float16`` ``(height, width)`` in ``[0, 1]``.

        Values are metric depth along the optical axis divided by
        ``depth_max``; nothing within range (sky, open space) reads 1.
        ``others`` gives the other cars sharing the world, each as its joint
        positions (this model's ``qpos`` layout: steering, suspension, and
        wheels as they are) or as a chassis pose ``(position, wxyz quaternion)``
        with the joints at rest.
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
        for slot, mocaps in enumerate(self._others):
            if slot >= len(others):
                self._scene_data.mocap_pos[mocaps] = (0.0, 0.0, -1000.0)
                continue
            other = others[slot]
            if isinstance(other, tuple) and len(other) == 2:
                position, orientation = other
                car = np.array(self._model.qpos0, dtype=np.float64)
                car[:3], car[3:7] = position, orientation  # the free joint
            else:
                car = np.asarray(other, dtype=np.float64).reshape(-1)
            self._other_data.qpos[:] = car
            mujoco.mj_kinematics(self._model, self._other_data)
            self._scene_data.mocap_pos[mocaps] = self._other_data.xpos[self._parts]
            self._scene_data.mocap_quat[mocaps] = self._other_data.xquat[self._parts]
        if self._terrain is not None:
            camera = self._camera
            self._terrain.update(
                self._scene, self._data.cam_xpos[camera], self._data.cam_xmat[camera]
            )
        mujoco.mj_kinematics(self._scene, self._scene_data)
        mujoco.mj_camlight(self._scene, self._scene_data)
        self._renderer.update_scene(self._scene_data, camera=0)
        depth = np.asarray(self._renderer.render(), dtype=np.float32)
        normalised = np.nan_to_num(depth / self.config.depth_max, nan=1.0, posinf=1.0)
        # Quantise to millimetres-at-10-m steps so chunks compress well.
        return np.clip(np.round(normalised * 2048.0) / 2048.0, 0.0, 1.0).astype(np.float16)

    def detach(self) -> bool:
        """Let go of the OpenGL context on this thread, for another to render with.

        Only EGL contexts move between threads; returns False for any other
        backend (keep using the camera on this thread, or close it).
        """

        context = getattr(self._renderer, "_gl_context", None)
        try:
            from mujoco import egl
        except Exception:
            return False
        if not isinstance(context, egl.GLContext):
            return False
        api = egl.EGL
        released = api.eglMakeCurrent(
            egl.EGL_DISPLAY, api.EGL_NO_SURFACE, api.EGL_NO_SURFACE, api.EGL_NO_CONTEXT
        )
        return bool(released)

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

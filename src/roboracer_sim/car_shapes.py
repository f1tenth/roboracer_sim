"""The car's own shape, for sensors that should see other cars as cars.

:func:`car_parts` gives each car body's geoms in that body's frame (its
meshes, or its collision geoms when it has none), so a scene can carry a
copy of the car whose every part is posed from the real car's bodies: the
depth camera renders other cars this way, and :class:`CarShapes` lets the
lidar's beams meet them, with MuJoCo's own ray casting.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["CarShapes", "car_part_bodies", "car_parts"]


def car_part_bodies(model: Any) -> list[int]:
    """The car's bodies that carry geoms the depth image shows (see :func:`car_parts`)."""

    return [body for body, _ in car_parts(model, None)]


def car_parts(model: Any, spec: Any | None) -> list[tuple[int, list[dict[str, Any]]]]:
    """Each car body with geoms, and those geoms in its frame, for a depth scene.

    The car's visual geoms (its meshes; groups 0-2), or its collision geoms
    when it has none. Meshes are added to ``spec`` (when given) once, already
    placed in their body's frame, so a part needs only the body's pose.
    """

    import mujoco

    car = [g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] != 0]
    visual = [g for g in car if model.geom_group[g] <= 2 and model.geom_rgba[g][3] > 0]
    chosen = visual or [g for g in car if model.geom_contype[g] or model.geom_conaffinity[g]]
    parts: dict[int, list[dict[str, Any]]] = {}
    for geom in chosen:
        body = int(model.geom_bodyid[geom])
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            name = f"car_mesh_{geom}"
            if spec is not None:
                start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
                vertices = (
                    np.asarray(model.mesh_vert[start : start + count], np.float64)
                    @ rotation.reshape(3, 3).T
                    + model.geom_pos[geom]
                )
                face_start = int(model.mesh_faceadr[mesh])
                faces = model.mesh_face[face_start : face_start + int(model.mesh_facenum[mesh])]
                spec.add_mesh(
                    name=name,
                    uservert=vertices.ravel().tolist(),
                    userface=np.asarray(faces).ravel().tolist(),
                )
            parts.setdefault(body, []).append(
                {"type": mujoco.mjtGeom.mjGEOM_MESH, "meshname": name}
            )
        elif kind != int(mujoco.mjtGeom.mjGEOM_HFIELD):
            parts.setdefault(body, []).append(
                {
                    "type": mujoco.mjtGeom(kind),
                    "size": list(model.geom_size[geom]),
                    "pos": list(model.geom_pos[geom]),
                    "quat": list(model.geom_quat[geom]),
                }
            )
    return sorted(parts.items())


class CarShapes:
    """``count`` copies of the car, posed each step, for lidar beams to meet.

    The planar beam at the scanner's height meets each other car where the
    car really is at that height (its meshes as they are posed), rather than
    the gym's footprint rectangle. Only the parts that come within ``margin``
    of the beam's height above the chassis (``height``) are kept, each car
    sits in its own geom group, and only beams that can reach a car are cast
    against it (``mj_multiRay``, MuJoCo's C ray casting with each mesh's
    bounding-volume tree).
    """

    def __init__(
        self, model: Any, count: int, *, height: float = 0.12, margin: float = 0.06
    ) -> None:
        import mujoco

        self._mujoco = mujoco
        rest = mujoco.MjData(model)
        mujoco.mj_kinematics(model, rest)
        chassis = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis"))
        up = rest.xmat[chassis].reshape(3, 3)[:, 2]
        spec = mujoco.MjSpec()
        parts = car_parts(model, spec)
        # Which part geoms reach the beam's height band (at rest, chassis frame),
        # and how far the kept ones reach from the chassis origin.
        kept: list[tuple[int, list[dict[str, Any]]]] = []
        self.radius = 0.0
        for body, geoms in parts:
            chosen = []
            for geom in geoms:
                low, high, reach = _extent(mujoco, model, rest, body, geom, chassis, up)
                if high >= height - margin and low <= height + margin:
                    chosen.append(geom)
                    self.radius = max(self.radius, reach)
            if chosen:
                kept.append((body, chosen))
        if not kept:  # nothing at that height: keep the whole car
            kept = parts
            self.radius = 0.5
        self.part_bodies = np.asarray([body for body, _ in kept], dtype=np.int64)
        # The visual meshes are dense (the chassis alone ~100k triangles);
        # merging vertices on a 4 mm grid keeps every beam's hit to within a
        # few millimetres at a fraction of the ray-casting cost.
        used = {geom["meshname"] for _, geoms in kept for geom in geoms if "meshname" in geom}
        for mesh in spec.meshes:
            if mesh.name in used:
                vertices, faces = _decimate(
                    np.asarray(mesh.uservert, np.float64).reshape(-1, 3),
                    np.asarray(mesh.userface, np.int64).reshape(-1, 3),
                    0.004,
                )
                if len(faces) >= 4:
                    mesh.uservert = vertices.ravel().tolist()
                    mesh.userface = faces.ravel().tolist()
        self._grouped = count <= 6
        for car in range(count):
            for body, geoms in kept:
                part = spec.worldbody.add_body(
                    name=f"car{car}_part{body}", mocap=True, pos=[0.0, 0.0, -1000.0]
                )
                for geom in geoms:
                    part.add_geom(group=car if self._grouped else 0, **geom)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._mocap = [
            np.asarray(
                [int(self.model.body(f"car{car}_part{body}").mocapid[0]) for body, _ in kept]
            )
            for car in range(count)
        ]
        self._ids = np.zeros(0, np.int32)
        self._dist = np.zeros(0)

    def pose(self, car: int, xpos: np.ndarray, xquat: np.ndarray) -> None:
        """Place car ``car``'s copy: its part bodies' world positions and quaternions."""

        self.data.mocap_pos[self._mocap[car]] = xpos
        self.data.mocap_quat[self._mocap[car]] = xquat

    def cast(
        self,
        scanner: int,
        origin: Sequence[float],
        angles: np.ndarray,
        scan: np.ndarray,
        centres: Sequence[np.ndarray],
        max_range: float,
    ) -> np.ndarray:
        """``scan`` with each beam cut short where it meets another car first.

        ``origin`` is the scanner's world ``(x, y, z)``, ``angles`` the beams'
        world angles (horizontal), ``centres`` every car's chassis xy (car
        ``scanner`` itself is skipped).
        """

        mujoco = self._mujoco
        origin = np.asarray(origin, dtype=np.float64)
        scan = np.array(scan, dtype=np.float64)
        targets = []
        for car, centre in enumerate(centres):
            if car == scanner:
                continue
            offset = np.asarray(centre[:2], dtype=np.float64) - origin[:2]
            distance = float(np.hypot(*offset))
            if distance - self.radius > float(np.max(scan)):
                continue  # beyond every beam
            half = math.pi if distance <= self.radius else math.asin(self.radius / distance)
            bearing = math.atan2(offset[1], offset[0])
            gap = np.abs((angles - bearing + math.pi) % (2.0 * math.pi) - math.pi)
            beams = np.flatnonzero(gap <= half + 1e-3)
            if beams.size:
                targets.append((car, beams))
        if not targets:
            return scan
        if not self._grouped:
            # One cast against every car (their own copy moved out of the way).
            own = self._mocap[scanner]
            kept = self.data.mocap_pos[own].copy()
            self.data.mocap_pos[own] = (0.0, 0.0, -1000.0)
            beams = np.unique(np.concatenate([b for _, b in targets]))
            targets = [(-1, beams)]
        mujoco.mj_kinematics(self.model, self.data)
        for car, beams in targets:
            group = None
            if car >= 0:
                group = np.zeros(6, np.uint8)
                group[car] = 1
            directions = np.zeros((beams.size, 3))
            directions[:, 0] = np.cos(angles[beams])
            directions[:, 1] = np.sin(angles[beams])
            if self._ids.size < beams.size:
                self._ids = np.zeros(beams.size, np.int32)
                self._dist = np.zeros(beams.size)
            ids, dist = self._ids[: beams.size], self._dist[: beams.size]
            mujoco.mj_multiRay(
                self.model,
                self.data,
                origin,
                directions.ravel(),
                group,
                1,
                -1,
                ids,
                dist,
                None,
                beams.size,
                max_range,
            )
            hit = dist >= 0.0
            scan[beams[hit]] = np.minimum(scan[beams[hit]], dist[hit])
        if not self._grouped:
            self.data.mocap_pos[self._mocap[scanner]] = kept
        return scan


def _extent(
    mujoco: Any,
    model: Any,
    data: Any,
    body: int,
    geom_spec: dict[str, Any],
    chassis: int,
    up: np.ndarray,
) -> tuple[float, float, float]:
    """A part geom's height range above the chassis origin and its reach from it (at rest)."""

    rotation = data.xmat[body].reshape(3, 3)
    if geom_spec.get("type") == mujoco.mjtGeom.mjGEOM_MESH:
        geom = int(geom_spec["meshname"].rsplit("_", 1)[1])
        mesh = int(model.geom_dataid[geom])
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        local = np.zeros(9)
        mujoco.mju_quat2Mat(local, model.geom_quat[geom])
        points = (
            np.asarray(model.mesh_vert[start : start + count], np.float64)
            @ local.reshape(3, 3).T
            + model.geom_pos[geom]
        )
    else:
        size = float(np.max(geom_spec["size"]))
        points = np.asarray(geom_spec["pos"], np.float64)[None, :] + size * np.vstack(
            (np.eye(3), -np.eye(3))
        )
    world = points @ rotation.T + data.xpos[body] - data.xpos[chassis]
    heights = world @ up
    return (
        float(heights.min()),
        float(heights.max()),
        float(np.linalg.norm(world, axis=1).max()),
    )


def _decimate(
    vertices: np.ndarray, faces: np.ndarray, cell: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vertex clustering: merge vertices sharing a ``cell``-sized grid cell, drop
    the triangles that collapse."""

    key = np.round(vertices / cell).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    merged = np.zeros((len(first), 3))
    np.add.at(merged, inverse, vertices)
    merged /= np.bincount(inverse)[:, None]
    remapped = inverse[faces]
    keep = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 0] != remapped[:, 2])
    )
    remapped = remapped[keep]
    _, unique = np.unique(np.sort(remapped, axis=1), axis=0, return_index=True)
    return merged, remapped[np.sort(unique)]

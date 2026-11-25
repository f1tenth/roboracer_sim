"""Export the compiled MuJoCo vehicle visuals into portable replay assets.

The exporter intentionally consumes :class:`mujoco.MjModel` arrays instead of
re-parsing the source MJCF.  MuJoCo recenters and reorients imported mesh data
during compilation, and compensates for that preprocessing in ``geom_pos`` and
``geom_quat``.  Serializing both sets of compiled values therefore reproduces
the exact geometry seen by the simulator, including generated vehicle sizes.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Any

import numpy as np

from ..model import MODEL_NAMES
from .schema import AssetDescriptor, ensure_json_value, validate_asset_path
from .store import RolloutWriter


@dataclass(frozen=True, slots=True)
class VehicleReplaySnapshot:
    """Vehicle asset and viewer metadata added to one rollout."""

    vehicle: AssetDescriptor
    viewer_config: Mapping[str, Any]


def _configured_observation(config: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the serialized observation config, if a replay recorded one.

    A recorded depth camera (``sensor_observation``) is the camera the replay
    actually shows, so it takes precedence over the environment's own.
    """

    sensor = config.get("sensor_observation")
    if isinstance(sensor, Mapping) and isinstance(sensor.get("camera"), str):
        return sensor
    direct = config.get("observation")
    if isinstance(direct, Mapping):
        return direct
    environment = config.get("environment")
    if isinstance(environment, Mapping):
        nested = environment.get("observation")
        if isinstance(nested, Mapping):
            return nested
    return {}


def _camera_viewer_config(model: Any, config: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the selected fixed MJCF camera in chassis-local coordinates."""

    observation = _configured_observation(config)
    camera_name = observation.get("camera")
    if not isinstance(camera_name, str) or not camera_name:
        return {}
    mujoco = _mujoco()
    camera_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name))
    if camera_id < 0:
        return {}
    chassis_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MODEL_NAMES.chassis_body)
    )
    if chassis_id < 0 or int(model.cam_bodyid[camera_id]) != chassis_id:
        # Replay vehicle poses are chassis poses. A camera below another moving
        # body would require its articulation to be recorded separately.
        return {}
    quaternion = np.asarray(model.cam_quat[camera_id], dtype=np.float64)
    rotation = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rotation, quaternion)
    rotation = rotation.reshape(3, 3)
    forward = -rotation[:, 2]
    up = rotation[:, 1]
    try:
        near = float(observation.get("depth_min", 0.1))
    except (TypeError, ValueError):
        near = 0.1
    try:
        far = float(observation.get("depth_max", 2.2))
    except (TypeError, ValueError):
        far = 2.2
    if not math.isfinite(near) or near <= 0.0:
        near = 0.1
    if not math.isfinite(far) or far <= near:
        far = max(near + 0.01, 2.2)
    return {
        "sensor_camera": {
            "name": camera_name,
            "position": _finite_vector(
                model.cam_pos[camera_id],
                length=3,
                label=f"camera {camera_name!r} position",
            ),
            "forward": _finite_vector(
                forward,
                length=3,
                label=f"camera {camera_name!r} forward",
            ),
            "up": _finite_vector(
                up,
                length=3,
                label=f"camera {camera_name!r} up",
            ),
            "fovy": float(model.cam_fovy[camera_id]),
            "near": near,
            "far": far,
        }
    }


def _mujoco() -> Any:
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - MuJoCo is a core dependency
        raise ImportError("MuJoCo is required to export a vehicle replay asset") from exc
    return mujoco


def _name(model: Any, object_type: Any, identifier: int, fallback: str) -> str:
    value = _mujoco().mj_id2name(model, object_type, identifier)
    return value or fallback


def _finite_vector(value: Any, *, length: int, label: str) -> list[float]:
    result = np.asarray(value, dtype=np.float64).reshape(-1)
    if result.shape != (length,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {length} finite values")
    return [float(item) for item in result]


def _gltf_quaternion(wxyz: Any, *, label: str) -> list[float]:
    values = np.asarray(wxyz, dtype=np.float64).reshape(-1)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError(f"{label} must contain four finite values")
    norm = float(np.linalg.norm(values))
    if norm <= 1.0e-12:
        raise ValueError(f"{label} must be non-zero")
    w, x, y, z = values / norm
    return [float(x), float(y), float(z), float(w)]


class _GlbBuilder:
    """Small dependency-free glTF 2.0 binary encoder for vehicle visuals."""

    def __init__(self) -> None:
        self.binary = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []
        self.materials: list[dict[str, Any]] = []
        self.meshes: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []
        self._material_cache: dict[tuple[float, float, float, float], int] = {}

    def _append_array(self, value: np.ndarray, *, target: int) -> int:
        while len(self.binary) % 4:
            self.binary.append(0)
        offset = len(self.binary)
        payload = np.ascontiguousarray(value).tobytes()
        self.binary.extend(payload)
        result = len(self.buffer_views)
        self.buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": offset,
                "byteLength": len(payload),
                "target": target,
            }
        )
        return result

    def add_accessor(
        self,
        value: np.ndarray,
        *,
        accessor_type: str,
        target: int,
        include_bounds: bool = False,
    ) -> int:
        array = np.ascontiguousarray(value)
        if array.shape[0] == 0:
            raise ValueError("vehicle GLB accessors cannot be empty")
        component_types = {
            np.dtype("<f4"): 5126,
            np.dtype("<u2"): 5123,
            np.dtype("<u4"): 5125,
        }
        component_type = component_types.get(array.dtype)
        if component_type is None:
            raise TypeError(f"unsupported vehicle GLB accessor dtype {array.dtype}")
        accessor: dict[str, Any] = {
            "bufferView": self._append_array(array, target=target),
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": accessor_type,
        }
        if include_bounds:
            if not np.isfinite(array).all():
                raise ValueError("vehicle GLB accessor bounds must be finite")
            minimum = np.min(array, axis=0)
            maximum = np.max(array, axis=0)
            accessor["min"] = np.asarray(minimum).reshape(-1).tolist()
            accessor["max"] = np.asarray(maximum).reshape(-1).tolist()
        result = len(self.accessors)
        self.accessors.append(accessor)
        return result

    def material(self, rgba: Any) -> int:
        values = np.asarray(rgba, dtype=np.float64).reshape(-1)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("vehicle geom RGBA must contain four finite values")
        values = np.clip(values, 0.0, 1.0)
        key = tuple(float(item) for item in values)
        cached = self._material_cache.get(key)
        if cached is not None:
            return cached
        index = len(self.materials)
        material: dict[str, Any] = {
            "name": f"vehicle_material_{index:02d}",
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": list(key),
                "metallicFactor": 0.0,
                "roughnessFactor": 0.78,
            },
        }
        if key[3] < 1.0:
            material["alphaMode"] = "BLEND"
        self.materials.append(material)
        self._material_cache[key] = index
        return index

    def triangle_mesh(
        self,
        *,
        name: str,
        positions: np.ndarray,
        normals: np.ndarray,
        indices: np.ndarray,
        material: int,
    ) -> int:
        positions = np.ascontiguousarray(positions, dtype="<f4")
        normals = np.ascontiguousarray(normals, dtype="<f4")
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"vehicle mesh {name!r} positions must have shape (n, 3)")
        if normals.shape != positions.shape:
            raise ValueError(f"vehicle mesh {name!r} normals must match its positions")
        if not np.isfinite(positions).all() or not np.isfinite(normals).all():
            raise ValueError(f"vehicle mesh {name!r} contains non-finite vertices or normals")
        flat_indices = np.asarray(indices).reshape(-1)
        if flat_indices.size == 0 or int(flat_indices.min()) < 0:
            raise ValueError(f"vehicle mesh {name!r} has invalid triangle indices")
        if int(flat_indices.max()) >= positions.shape[0]:
            raise ValueError(f"vehicle mesh {name!r} indexes beyond its vertices")
        if positions.shape[0] <= np.iinfo(np.uint16).max:
            flat_indices = np.ascontiguousarray(flat_indices, dtype="<u2")
        else:
            flat_indices = np.ascontiguousarray(flat_indices, dtype="<u4")
        position_accessor = self.add_accessor(
            positions,
            accessor_type="VEC3",
            target=34962,
            include_bounds=True,
        )
        normal_accessor = self.add_accessor(
            normals,
            accessor_type="VEC3",
            target=34962,
        )
        index_accessor = self.add_accessor(
            flat_indices,
            accessor_type="SCALAR",
            target=34963,
            include_bounds=True,
        )
        result = len(self.meshes)
        self.meshes.append(
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": position_accessor,
                            "NORMAL": normal_accessor,
                        },
                        "indices": index_accessor,
                        "material": material,
                        "mode": 4,
                    }
                ],
            }
        )
        return result

    def pack(self, *, root_node: int) -> bytes:
        while len(self.binary) % 4:
            self.binary.append(0)
        document = {
            "asset": {"version": "2.0", "generator": "roboracer_sim.replay.vehicle"},
            "scene": 0,
            "scenes": [{"name": "RoboRacer vehicle", "nodes": [root_node]}],
            "nodes": self.nodes,
            "meshes": self.meshes,
            "materials": self.materials,
            "buffers": [{"byteLength": len(self.binary)}],
            "bufferViews": self.buffer_views,
            "accessors": self.accessors,
            "extras": {
                "coordinateConvention": "right-handed-z-up",
                "quaternionEncoding": "glTF-xyzw",
                "source": "compiled-mujoco-model",
                "visualGeomGroup": 2,
            },
        }
        json_bytes = json.dumps(
            document,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        json_bytes += b" " * (-len(json_bytes) % 4)
        total_length = 12 + 8 + len(json_bytes) + 8 + len(self.binary)
        return (
            struct.pack("<4sII", b"glTF", 2, total_length)
            + struct.pack("<I4s", len(json_bytes), b"JSON")
            + json_bytes
            + struct.pack("<II", len(self.binary), 0x004E4942)
            + bytes(self.binary)
        )


def _mesh_arrays(model: Any, mesh_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vertex_start = int(model.mesh_vertadr[mesh_id])
    vertex_count = int(model.mesh_vertnum[mesh_id])
    normal_start = int(model.mesh_normaladr[mesh_id])
    normal_count = int(model.mesh_normalnum[mesh_id])
    face_start = int(model.mesh_faceadr[mesh_id])
    face_count = int(model.mesh_facenum[mesh_id])
    positions = np.asarray(
        model.mesh_vert[vertex_start : vertex_start + vertex_count],
        dtype=np.float32,
    )
    normals = np.asarray(
        model.mesh_normal[normal_start : normal_start + normal_count],
        dtype=np.float32,
    )
    faces = np.asarray(model.mesh_face[face_start : face_start + face_count], dtype=np.int64)
    face_normals = np.asarray(
        model.mesh_facenormal[face_start : face_start + face_count], dtype=np.int64
    )
    if faces.ndim != 2 or faces.shape[1] != 3 or face_normals.shape != faces.shape:
        raise ValueError(f"compiled MuJoCo mesh {mesh_id} does not contain triangles")
    if normal_count == vertex_count and np.array_equal(face_normals, faces):
        return positions, normals, faces

    # glTF uses one index stream for all vertex attributes.  MuJoCo permits
    # independent face indices for positions and normals, so expand corners in
    # the uncommon case where those streams differ.
    position_indices = faces.reshape(-1)
    normal_indices = face_normals.reshape(-1)
    if (
        position_indices.size == 0
        or int(position_indices.min()) < 0
        or int(position_indices.max()) >= vertex_count
        or int(normal_indices.min()) < 0
        or int(normal_indices.max()) >= normal_count
    ):
        raise ValueError(f"compiled MuJoCo mesh {mesh_id} has invalid face indices")
    expanded_positions = positions[position_indices]
    expanded_normals = normals[normal_indices]
    expanded_faces = np.arange(position_indices.size, dtype=np.uint32).reshape(-1, 3)
    return expanded_positions, expanded_normals, expanded_faces


def _cylinder_arrays(
    radius: float,
    half_length: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not math.isfinite(radius) or not math.isfinite(half_length):
        raise ValueError("compiled MuJoCo cylinder size must be finite")
    if radius <= 0.0 or half_length <= 0.0:
        raise ValueError("compiled MuJoCo cylinder radius and half-length must be positive")
    segments = 32
    angles = np.arange(segments, dtype=np.float64) * (2.0 * math.pi / segments)
    circle = np.column_stack((np.cos(angles), np.sin(angles)))

    side_bottom = np.column_stack(
        (radius * circle, np.full(segments, -half_length, dtype=np.float64))
    )
    side_top = np.column_stack(
        (radius * circle, np.full(segments, half_length, dtype=np.float64))
    )
    side_normals = np.column_stack((circle, np.zeros(segments, dtype=np.float64)))
    bottom_rim = side_bottom.copy()
    top_rim = side_top.copy()
    positions = np.vstack(
        (
            side_bottom,
            side_top,
            np.asarray(((0.0, 0.0, -half_length),)),
            bottom_rim,
            np.asarray(((0.0, 0.0, half_length),)),
            top_rim,
        )
    ).astype(np.float32)
    normals = np.vstack(
        (
            side_normals,
            side_normals,
            np.asarray(((0.0, 0.0, -1.0),)),
            np.tile((0.0, 0.0, -1.0), (segments, 1)),
            np.asarray(((0.0, 0.0, 1.0),)),
            np.tile((0.0, 0.0, 1.0), (segments, 1)),
        )
    ).astype(np.float32)

    triangles: list[tuple[int, int, int]] = []
    bottom_center = 2 * segments
    bottom_start = bottom_center + 1
    top_center = bottom_start + segments
    top_start = top_center + 1
    for index in range(segments):
        following = (index + 1) % segments
        triangles.extend(
            (
                (index, following, segments + following),
                (index, segments + following, segments + index),
                (bottom_center, bottom_start + following, bottom_start + index),
                (top_center, top_start + index, top_start + following),
            )
        )
    return positions, normals, np.asarray(triangles, dtype=np.uint16)


def _joint_type_names(mujoco: Any) -> dict[int, str]:
    return {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }


def _is_vehicle_visual_geom(model: Any, geom_id: int, geom_name: str) -> bool:
    """Select authored render geometry and reject every collision-proxy signal.

    Group 2 is the model's public visual contract.  The additional collision,
    alpha, and name checks deliberately overlap: a future MJCF edit that
    accidentally assigns a proxy to group 2 must not make physics geometry
    visible in immutable browser snapshots.
    """

    if int(model.geom_group[geom_id]) != 2:
        return False
    if int(model.geom_contype[geom_id]) != 0 or int(model.geom_conaffinity[geom_id]) != 0:
        return False
    rgba = np.asarray(model.geom_rgba[geom_id], dtype=np.float64)
    if rgba.shape != (4,) or not np.isfinite(rgba).all() or float(rgba[3]) <= 0.0:
        return False
    collision_names = {
        MODEL_NAMES.chassis_collision_geom,
        *MODEL_NAMES.wheel_collision_geoms,
    }
    return geom_name not in collision_names and not geom_name.endswith("_collision")


def vehicle_glb_bytes(model: Any) -> bytes:
    """Encode the compiled chassis visual hierarchy as a MuJoCo Z-up GLB.

    Only visible, non-colliding group-2 mesh and cylinder geoms below the named
    chassis body are exported.  Collision proxies are excluded independently
    by group, contact flags, alpha, and name.  The chassis node itself is placed
    at the origin because replay frames supply its world pose; descendant body
    and geom transforms remain the compiled MuJoCo local transforms.
    """

    mujoco = _mujoco()
    chassis_id = int(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, MODEL_NAMES.chassis_body)
    )
    if chassis_id < 0:
        raise ValueError(f"compiled model has no body {MODEL_NAMES.chassis_body!r}")

    vehicle_bodies: list[int] = []
    for body_id in range(int(model.nbody)):
        ancestor = body_id
        while ancestor != 0 and ancestor != chassis_id:
            ancestor = int(model.body_parentid[ancestor])
        if body_id == chassis_id or ancestor == chassis_id:
            vehicle_bodies.append(body_id)
    vehicle_body_set = set(vehicle_bodies)
    builder = _GlbBuilder()
    body_nodes: dict[int, int] = {}
    joint_types = _joint_type_names(mujoco)
    free_type = int(mujoco.mjtJoint.mjJNT_FREE)

    for body_id in vehicle_bodies:
        body_name = _name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
            f"body_{body_id}",
        )
        joint_start = int(model.body_jntadr[body_id])
        joint_count = int(model.body_jntnum[body_id])
        joint_ids = list(range(joint_start, joint_start + joint_count))
        non_free = [joint for joint in joint_ids if int(model.jnt_type[joint]) != free_type]
        if len(non_free) > 1:
            raise ValueError(
                f"vehicle body {body_name!r} has multiple non-free joints; "
                "the replay hierarchy requires one joint per body"
            )
        joint_id = non_free[0] if non_free else (joint_ids[0] if joint_ids else None)
        if joint_id is None:
            node_name = body_name
            extras: dict[str, Any] = {
                "mujocoBody": body_name,
                "mujocoJoint": "",
                "jointType": "fixed",
                "jointAxis": [0.0, 0.0, 0.0],
            }
        else:
            joint_name = _name(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_id,
                f"joint_{joint_id}",
            )
            joint_type = int(model.jnt_type[joint_id])
            node_name = joint_name if joint_type != free_type else body_name
            extras = {
                "mujocoBody": body_name,
                "mujocoJoint": joint_name,
                "jointType": joint_types.get(joint_type, f"unknown-{joint_type}"),
                "jointAxis": _finite_vector(
                    model.jnt_axis[joint_id],
                    length=3,
                    label=f"joint {joint_name!r} axis",
                ),
                "qposAddress": int(model.jnt_qposadr[joint_id]),
            }
        if body_id == chassis_id:
            translation = [0.0, 0.0, 0.0]
            rotation = [0.0, 0.0, 0.0, 1.0]
        else:
            translation = _finite_vector(
                model.body_pos[body_id],
                length=3,
                label=f"body {body_name!r} position",
            )
            rotation = _gltf_quaternion(
                model.body_quat[body_id],
                label=f"body {body_name!r} quaternion",
            )
        body_nodes[body_id] = len(builder.nodes)
        builder.nodes.append(
            {
                "name": node_name,
                "translation": translation,
                "rotation": rotation,
                "children": [],
                "extras": extras,
            }
        )

    for body_id in vehicle_bodies:
        if body_id == chassis_id:
            continue
        parent_id = int(model.body_parentid[body_id])
        if parent_id not in vehicle_body_set:
            raise ValueError("compiled vehicle body hierarchy escapes the chassis subtree")
        builder.nodes[body_nodes[parent_id]]["children"].append(body_nodes[body_id])

    mesh_cache: dict[tuple[int, int], int] = {}
    cylinder_cache: dict[tuple[float, float, int], int] = {}
    body_geom_ordinals: dict[int, int] = {}
    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    cylinder_type = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    for geom_id in range(int(model.ngeom)):
        body_id = int(model.geom_bodyid[geom_id])
        if body_id not in vehicle_body_set:
            continue
        geom_name = _name(
            model,
            mujoco.mjtObj.mjOBJ_GEOM,
            geom_id,
            "",
        )
        if not _is_vehicle_visual_geom(model, geom_id, geom_name):
            continue
        geom_type = int(model.geom_type[geom_id])
        ordinal = body_geom_ordinals.get(body_id, 0)
        body_geom_ordinals[body_id] = ordinal + 1
        body_name = builder.nodes[body_nodes[body_id]]["extras"]["mujocoBody"]
        node_name = geom_name or f"{body_name}_visual_{ordinal:02d}"
        material_id = builder.material(model.geom_rgba[geom_id])
        if geom_type == mesh_type:
            mesh_id = int(model.geom_dataid[geom_id])
            if mesh_id < 0 or mesh_id >= int(model.nmesh):
                raise ValueError(f"vehicle geom {node_name!r} references an invalid mesh")
            cache_key = (mesh_id, material_id)
            gltf_mesh = mesh_cache.get(cache_key)
            if gltf_mesh is None:
                positions, normals, faces = _mesh_arrays(model, mesh_id)
                mesh_name = _name(
                    model,
                    mujoco.mjtObj.mjOBJ_MESH,
                    mesh_id,
                    f"mesh_{mesh_id}",
                )
                gltf_mesh = builder.triangle_mesh(
                    name=mesh_name,
                    positions=positions,
                    normals=normals,
                    indices=faces,
                    material=material_id,
                )
                mesh_cache[cache_key] = gltf_mesh
            geom_kind = "mesh"
        elif geom_type == cylinder_type:
            radius = float(model.geom_size[geom_id, 0])
            half_length = float(model.geom_size[geom_id, 1])
            cache_key = (radius, half_length, material_id)
            gltf_mesh = cylinder_cache.get(cache_key)
            if gltf_mesh is None:
                positions, normals, faces = _cylinder_arrays(radius, half_length)
                gltf_mesh = builder.triangle_mesh(
                    name=f"wheel_cylinder_r{radius:.6g}_h{half_length:.6g}",
                    positions=positions,
                    normals=normals,
                    indices=faces,
                    material=material_id,
                )
                cylinder_cache[cache_key] = gltf_mesh
            geom_kind = "cylinder"
        else:
            try:
                kind = mujoco.mjtGeom(geom_type).name
            except ValueError:  # pragma: no cover - invalid models do not compile
                kind = str(geom_type)
            raise ValueError(
                f"unsupported group-2 vehicle geom {node_name!r} of type {kind}; "
                "only mesh and cylinder visuals are portable"
            )
        geom_node = len(builder.nodes)
        builder.nodes.append(
            {
                "name": node_name,
                "mesh": gltf_mesh,
                "translation": _finite_vector(
                    model.geom_pos[geom_id],
                    length=3,
                    label=f"geom {node_name!r} position",
                ),
                "rotation": _gltf_quaternion(
                    model.geom_quat[geom_id],
                    label=f"geom {node_name!r} quaternion",
                ),
                "extras": {
                    "mujocoGeom": geom_name,
                    "mujocoBody": body_name,
                    "geomType": geom_kind,
                },
            }
        )
        builder.nodes[body_nodes[body_id]]["children"].append(geom_node)

    if not builder.meshes:
        raise ValueError("compiled chassis subtree has no group-2 mesh or cylinder visuals")
    return builder.pack(root_node=body_nodes[chassis_id])


def snapshot_vehicle_asset(
    writer: RolloutWriter,
    model: Any,
    *,
    prefix: str = "vehicle",
) -> VehicleReplaySnapshot:
    """Snapshot one compiled vehicle GLB and advertise it to the web viewer."""

    prefix = validate_asset_path(prefix).rstrip("/")
    vehicle_path = f"{prefix}/vehicle.glb"
    with TemporaryDirectory(prefix="roboracer-vehicle-replay-") as temporary:
        source = Path(temporary) / "vehicle.glb"
        source.write_bytes(vehicle_glb_bytes(model))
        vehicle = writer.add_asset(source, vehicle_path)

    viewer = {"vehicle_asset": vehicle_path}
    viewer.update(_camera_viewer_config(model, writer.config))
    viewer_config = MappingProxyType({"viewer": viewer})
    merged_config = dict(writer.config)
    merged_viewer = dict(merged_config.get("viewer", {}))
    merged_viewer.update(viewer_config["viewer"])
    merged_config["viewer"] = merged_viewer
    writer.config = ensure_json_value(merged_config, where="config")
    return VehicleReplaySnapshot(vehicle=vehicle, viewer_config=viewer_config)

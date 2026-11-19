from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import MODEL_NAMES, load_mujoco_model
from roboracer_sim.replay import (
    RolloutWriter,
    VehicleReplaySnapshot,
    snapshot_vehicle_asset,
    vehicle_glb_bytes,
)
from roboracer_sim.tracks import load_track

mujoco = pytest.importorskip("mujoco", reason="MuJoCo is not installed")


def _glb_parts(value: bytes) -> tuple[dict[str, object], bytes]:
    magic, version, total_length = struct.unpack("<4sII", value[:12])
    assert magic == b"glTF"
    assert version == 2
    assert total_length == len(value)
    json_length, json_kind = struct.unpack("<I4s", value[12:20])
    assert json_kind == b"JSON"
    document = json.loads(value[20 : 20 + json_length])
    binary_header = 20 + json_length
    binary_length, binary_kind = struct.unpack("<II", value[binary_header : binary_header + 8])
    assert binary_kind == 0x004E4942
    binary = value[binary_header + 8 : binary_header + 8 + binary_length]
    assert len(binary) == binary_length
    return document, binary


def _accessor_array(
    document: dict[str, object],
    binary: bytes,
    accessor_id: int,
) -> np.ndarray:
    accessors = document["accessors"]
    buffer_views = document["bufferViews"]
    assert isinstance(accessors, list) and isinstance(buffer_views, list)
    accessor = accessors[accessor_id]
    assert isinstance(accessor, dict)
    view = buffer_views[accessor["bufferView"]]
    assert isinstance(view, dict)
    dtypes = {5123: "<u2", 5125: "<u4", 5126: "<f4"}
    widths = {"SCALAR": 1, "VEC3": 3}
    dtype = np.dtype(dtypes[accessor["componentType"]])
    width = widths[accessor["type"]]
    offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    return np.frombuffer(binary, dtype=dtype, count=count * width, offset=offset).reshape(
        count, width
    )


def _node_by_extra(document: dict[str, object], key: str, value: str) -> dict[str, object]:
    nodes = document["nodes"]
    assert isinstance(nodes, list)
    matches = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("extras"), dict)
        and node["extras"].get(key) == value
    ]
    assert len(matches) == 1
    return matches[0]


def _body_node(document: dict[str, object], body_name: str) -> dict[str, object]:
    nodes = document["nodes"]
    assert isinstance(nodes, list)
    matches = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("extras"), dict)
        and node["extras"].get("mujocoBody") == body_name
        and "jointType" in node["extras"]
    ]
    assert len(matches) == 1
    return matches[0]


def _node_rotation(node: dict[str, object]) -> np.ndarray:
    x, y, z, w = node["rotation"]
    result = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(
        result,
        np.asarray((w, x, y, z), dtype=np.float64),
    )
    return result.reshape(3, 3)


def test_vehicle_glb_uses_compiled_visual_meshes_and_joint_hierarchy() -> None:
    model = load_mujoco_model(
        track=load_track("repaired_terrain"),
        spawn_position=(7.0, -3.0, 2.0),
    )
    document, binary = _glb_parts(vehicle_glb_bytes(model))

    assert document["extras"] == {
        "coordinateConvention": "right-handed-z-up",
        "quaternionEncoding": "glTF-xyzw",
        "source": "compiled-mujoco-model",
        "visualGeomGroup": 2,
    }
    nodes = document["nodes"]
    scenes = document["scenes"]
    assert isinstance(nodes, list) and isinstance(scenes, list)
    root = nodes[scenes[0]["nodes"][0]]
    assert root["name"] == "chassis"
    assert root["translation"] == [0.0, 0.0, 0.0]
    assert root["rotation"] == [0.0, 0.0, 0.0, 1.0]

    suspension = _body_node(document, "suspension_fl")
    steer_link = _body_node(document, "wheel_fl_steer_link")
    wheel = _body_node(document, "wheel_fl")
    assert suspension["name"] == "wheel_fl_suspension"
    assert suspension["extras"] == {
        "mujocoBody": "suspension_fl",
        "mujocoJoint": "wheel_fl_suspension",
        "jointType": "slide",
        "jointAxis": [0.0, 0.0, 1.0],
        "qposAddress": 8,
    }
    assert steer_link["name"] == "wheel_fl_steering"
    assert steer_link["extras"]["jointType"] == "hinge"
    assert wheel["name"] == "wheel_fl_throttle"
    assert wheel["extras"]["jointAxis"] == [0.0, 1.0, 0.0]

    geom_nodes = [
        node
        for node in nodes
        if isinstance(node, dict)
        and isinstance(node.get("extras"), dict)
        and "geomType" in node["extras"]
    ]
    expected_visuals = sum(
        int(model.geom_group[index]) == 2
        and int(model.geom_bodyid[index]) != 0
        and int(model.geom_contype[index]) == 0
        and int(model.geom_conaffinity[index]) == 0
        and float(model.geom_rgba[index, 3]) > 0.0
        for index in range(model.ngeom)
    )
    assert len(geom_nodes) == expected_visuals
    assert not any(node["extras"].get("mujocoGeom") == "terrain_visual" for node in geom_nodes)
    assert {
        node["extras"].get("mujocoGeom")
        for node in geom_nodes
        if str(node["extras"].get("mujocoGeom", "")).startswith("wheel_")
    } == set(MODEL_NAMES.wheel_visual_geoms)
    assert all(node["extras"]["geomType"] != "capsule" for node in geom_nodes)

    chassis_geom = _node_by_extra(document, "mujocoGeom", "chassis_visual")
    primitive = document["meshes"][chassis_geom["mesh"]]["primitives"][0]
    positions = _accessor_array(document, binary, primitive["attributes"]["POSITION"])
    mesh_id = int(
        model.geom_dataid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chassis_visual")]
    )
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    np.testing.assert_array_equal(positions, model.mesh_vert[start : start + count])
    np.testing.assert_allclose(
        chassis_geom["translation"],
        model.geom_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chassis_visual")],
    )


def test_vehicle_glb_uses_authored_scaled_wheel_mesh_and_mujoco_pose() -> None:
    radius = 0.125
    model = load_mujoco_model(VehicleConfig(wheel_radius=radius))
    document, binary = _glb_parts(vehicle_glb_bytes(model))
    wheel_geom = _node_by_extra(document, "mujocoGeom", "wheel_fl_visual")
    exported_mesh = document["meshes"][wheel_geom["mesh"]]
    assert exported_mesh["name"] == MODEL_NAMES.wheel_visual_mesh
    assert wheel_geom["extras"]["geomType"] == "mesh"
    primitive = exported_mesh["primitives"][0]
    positions = _accessor_array(document, binary, primitive["attributes"]["POSITION"])

    wheel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "wheel_fl_visual")
    mesh_id = int(model.geom_dataid[wheel_id])
    start = int(model.mesh_vertadr[mesh_id])
    count = int(model.mesh_vertnum[mesh_id])
    compiled_positions = np.asarray(model.mesh_vert[start : start + count])
    np.testing.assert_allclose(positions.min(axis=0), compiled_positions.min(axis=0))
    np.testing.assert_allclose(positions.max(axis=0), compiled_positions.max(axis=0))
    body_scale = VehicleConfig().body_scale
    np.testing.assert_allclose(model.mesh_scale[mesh_id], (1.25, body_scale, 1.25))
    w, x, y, z = np.asarray(model.geom_quat[wheel_id])
    np.testing.assert_allclose(
        wheel_geom["rotation"],
        (x, y, z, w),
    )
    material_id = primitive["material"]
    material = document["materials"][material_id]["pbrMetallicRoughness"]
    np.testing.assert_allclose(material["baseColorFactor"], model.geom_rgba[wheel_id])


def test_vehicle_glb_preserves_visual_only_left_wheel_half_turn() -> None:
    document, _ = _glb_parts(vehicle_glb_bytes(load_mujoco_model()))
    half_turn_z = np.diag((-1.0, -1.0, 1.0))

    for left_name, right_name in (
        ("wheel_fl_visual", "wheel_fr_visual"),
        ("wheel_bl_visual", "wheel_br_visual"),
    ):
        left = _node_by_extra(document, "mujocoGeom", left_name)
        right = _node_by_extra(document, "mujocoGeom", right_name)
        np.testing.assert_allclose(
            _node_rotation(left) @ _node_rotation(right).T,
            half_turn_z,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            left["translation"],
            half_turn_z @ np.asarray(right["translation"]),
            atol=1e-7,
        )


def test_vehicle_glb_excludes_collision_proxy_even_if_it_is_misgrouped() -> None:
    model = load_mujoco_model()
    collision_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        MODEL_NAMES.wheel_collision_geoms[0],
    )
    assert collision_id >= 0
    model.geom_group[collision_id] = 2

    document, _ = _glb_parts(vehicle_glb_bytes(model))
    geom_nodes = [
        node
        for node in document["nodes"]
        if isinstance(node, dict)
        and isinstance(node.get("extras"), dict)
        and "geomType" in node["extras"]
    ]
    exported_names = {node["extras"]["mujocoGeom"] for node in geom_nodes}
    assert MODEL_NAMES.wheel_visual_geoms[0] in exported_names
    assert MODEL_NAMES.wheel_collision_geoms[0] not in exported_names
    assert all(node["extras"]["geomType"] != "capsule" for node in geom_nodes)


def test_snapshot_vehicle_asset_is_self_contained_and_preserves_viewer_config(
    tmp_path: Path,
) -> None:
    writer = RolloutWriter(
        tmp_path,
        track_id="flat_debug",
        timestep=0.02,
        run_id="vehicle-snapshot",
        config={"viewer": {"track_asset": "track/terrain.glb"}},
    )
    writer.append(
        position=np.asarray((0.0, 0.0, 0.2), dtype=np.float32),
        orientation=np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
    )
    snapshot = snapshot_vehicle_asset(writer, load_mujoco_model())
    result = writer.finalize()

    assert isinstance(snapshot, VehicleReplaySnapshot)
    assert snapshot.vehicle.path == "vehicle/vehicle.glb"
    assert snapshot.viewer_config["viewer"]["vehicle_asset"] == "vehicle/vehicle.glb"
    assert result.manifest.config["viewer"] == {
        "track_asset": "track/terrain.glb",
        "vehicle_asset": "vehicle/vehicle.glb",
    }
    stored = result.path / "assets" / "vehicle" / "vehicle.glb"
    assert stored.read_bytes()[:4] == b"glTF"
    assert snapshot.vehicle.sha256 == next(
        asset.sha256 for asset in result.manifest.assets if asset.path == "vehicle/vehicle.glb"
    )


def test_snapshot_vehicle_asset_records_selected_camera_geometry(tmp_path: Path) -> None:
    writer = RolloutWriter(
        tmp_path,
        track_id="flat_debug",
        timestep=0.02,
        run_id="vehicle-camera",
        config={
            "environment": {
                "observation": {
                    "mode": "depth",
                    "camera": "terrain_depth",
                    "width": 96,
                    "height": 64,
                    "depth_max": 4.0,
                }
            }
        },
    )
    writer.append(
        position=np.asarray((0.0, 0.0, 0.2), dtype=np.float32),
        orientation=np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float32),
    )
    snapshot = snapshot_vehicle_asset(writer, load_mujoco_model())
    camera = snapshot.viewer_config["viewer"]["sensor_camera"]

    assert camera["name"] == "terrain_depth"
    body_scale = VehicleConfig().body_scale
    assert camera["position"] == pytest.approx((0.26 * body_scale, 0.0, 0.36 * body_scale))
    assert camera["fovy"] == pytest.approx(60.0)
    assert camera["near"] == pytest.approx(0.1)
    assert camera["far"] == pytest.approx(4.0)
    assert np.linalg.norm(camera["forward"]) == pytest.approx(1.0)
    assert np.linalg.norm(camera["up"]) == pytest.approx(1.0)
    assert float(np.dot(camera["forward"], camera["up"])) == pytest.approx(0.0, abs=1e-6)

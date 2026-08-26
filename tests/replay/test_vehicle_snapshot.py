from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.config import VehicleConfig
from roboracer_sim.model import load_mujoco_model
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
        int(model.geom_group[index]) == 2 and int(model.geom_bodyid[index]) != 0
        for index in range(model.ngeom)
    )
    assert len(geom_nodes) == expected_visuals
    assert not any(node["extras"].get("mujocoGeom") == "terrain_visual" for node in geom_nodes)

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


def test_vehicle_glb_cylinder_uses_configured_wheel_size_and_mujoco_pose() -> None:
    radius = 0.125
    model = load_mujoco_model(VehicleConfig(wheel_radius=radius))
    document, binary = _glb_parts(vehicle_glb_bytes(model))
    wheel_geom = _node_by_extra(document, "mujocoGeom", "wheel_fl_visual")
    primitive = document["meshes"][wheel_geom["mesh"]]["primitives"][0]
    positions = _accessor_array(document, binary, primitive["attributes"]["POSITION"])

    assert np.max(np.linalg.norm(positions[:, :2], axis=1)) == pytest.approx(radius)
    assert positions[:, 2].min() == pytest.approx(-0.05)
    assert positions[:, 2].max() == pytest.approx(0.05)
    np.testing.assert_allclose(
        wheel_geom["rotation"],
        (2**-0.5, 0.0, 0.0, 2**-0.5),
    )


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

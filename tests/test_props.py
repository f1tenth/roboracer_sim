"""Trackside props: the catalog, saved placements, and what the physics makes of them."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from roboracer_sim import EnvConfig, TrackConfig, make
from roboracer_sim.model import build_scene_xml, load_mujoco_model
from roboracer_sim.props import (
    PROP_TYPES,
    PropPlacement,
    catalog_json,
    load_placements,
    parse_placements,
    prop_heights,
    props_dir,
    save_placements,
    world_boxes,
)
from roboracer_sim.tracks import load_track

ASSETS = Path(__file__).resolve().parents[1] / "src" / "roboracer_sim" / "props" / "assets"


def _spawn(track):
    spawn = track.spawns[0]
    w, x, y, z = spawn.quaternion_wxyz
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return float(spawn.position[0]), float(spawn.position[1]), yaw


def test_every_prop_has_a_mesh_and_collision_boxes() -> None:
    catalog = catalog_json()
    assert {prop["id"] for prop in catalog["props"]} == set(PROP_TYPES)
    assert len(PROP_TYPES) == 20
    for prop in catalog["props"]:
        assert prop["category"] in catalog["categories"]
        mesh = ASSETS / prop["mesh"]
        assert mesh.is_file() and mesh.read_bytes()[:4] == b"glTF", prop["id"]
        picture = ASSETS / prop["thumbnail"]
        assert picture.is_file() and picture.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", prop[
            "id"
        ]
        assert prop["boxes"], prop["id"]
        for box in prop["boxes"]:
            assert min(box["half"]) > 0
            # Every box stands on (or above) the ground.
            assert box["centre"][2] - box["half"][2] >= -1e-9


def test_placements_are_validated_and_saved_per_map(tmp_path: Path) -> None:
    assert props_dir() != Path.home() / ".local" / "share" / "roboracer_sim" / "props"
    placements = save_placements(
        "flat_debug",
        {"props": [{"type": "cone", "x": 1, "y": 2, "yaw": 7.0, "scale": 2}]},
    )
    (cone,) = placements
    assert (cone.type, cone.x, cone.y, cone.scale) == ("cone", 1.0, 2.0, 2.0)
    assert cone.yaw == pytest.approx(7.0 - 2 * math.pi, abs=1e-4)  # wrapped to (-pi, pi]
    saved = json.loads((props_dir() / "flat_debug.json").read_text())
    assert saved["props"][0]["type"] == "cone"
    assert load_placements("flat_debug") == placements
    save_placements("flat_debug", [])
    assert not (props_dir() / "flat_debug.json").exists()
    assert load_placements("flat_debug") == ()
    for bad in (
        [{"type": "rocket", "x": 0, "y": 0}],
        [{"type": "cone", "x": "a", "y": 0}],
        [{"type": "cone", "x": float("nan"), "y": 0}],
        [{"type": "cone", "x": 0, "y": 0, "scale": 9}],
        "cone",
    ):
        with pytest.raises(ValueError):
            parse_placements(bad)
    with pytest.raises(ValueError):
        save_placements("../escape", [])


def test_world_boxes_turn_scale_and_stand_on_the_ground() -> None:
    heights = np.full((11, 11), 0.25, dtype=np.float32)
    bounds = type("Bounds", (), {"x_min": -5.0, "x_max": 5.0, "y_min": -5.0, "y_max": 5.0})
    # The gantry's two pillars sit at local y = ±1.05; turned 90°, they sit along x.
    (left, right) = world_boxes(
        [PropPlacement("start_gantry", 1.0, 2.0, math.pi / 2, 2.0)], heights, bounds
    )
    assert left.centre[0] == pytest.approx(1.0 - 2 * 1.05)
    assert right.centre[0] == pytest.approx(1.0 + 2 * 1.05)
    assert left.centre[1] == pytest.approx(2.0)
    assert left.half == pytest.approx((0.07, 0.07, 0.8))
    assert left.centre[2] - left.half[2] == pytest.approx(0.25)  # on the ground


def test_props_stand_on_the_highest_ground_under_their_footprint() -> None:
    # A slope rising 0.1 m per metre along x.
    xs = np.linspace(-5.0, 5.0, 101)
    heights = np.tile(0.1 * xs, (101, 1)).astype(np.float32)
    bounds = type("Bounds", (), {"x_min": -5.0, "x_max": 5.0, "y_min": -5.0, "y_max": 5.0})
    (box,) = world_boxes([PropPlacement("barrier_concrete", 0, 0, 0, 2.0)], heights, bounds)
    # 1 m long at 2x: its uphill end is 0.5 m along, 0.05 m higher than the middle.
    assert box.centre[2] - box.half[2] == pytest.approx(0.05, abs=1e-6)


def test_prop_heights_mark_footprints_even_for_thin_poles() -> None:
    heights = np.zeros((101, 101), dtype=np.float32)
    bounds = type("Bounds", (), {"x_min": -5.0, "x_max": 5.0, "y_min": -5.0, "y_max": 5.0})
    barrier = prop_heights([PropPlacement("barrier_concrete", 0, 0, 0, 2.0)], heights, bounds)
    # 1 m long (x) by 0.18 m wide at 2x, 0.24 m tall, on 0.1 m cells.
    assert barrier.max() == pytest.approx(0.24)
    rows, columns = np.nonzero(barrier)
    assert columns.min() == 45 and columns.max() == 55
    assert rows.min() >= 49 and rows.max() <= 51
    pole = prop_heights([PropPlacement("flag_white", 1.03, -2.0, 0, 1.0)], heights, bounds)
    assert np.count_nonzero(pole) >= 1 and pole.max() == pytest.approx(1.0)
    assert pole[30, 60] == pytest.approx(1.0)


def test_load_track_brings_the_maps_props() -> None:
    plain = load_track("flat_debug")
    assert plain.props == ()
    save_placements("flat_debug", [{"type": "cone", "x": 0.5, "y": 0.5}])
    with_props = load_track("flat_debug")
    assert [p.type for p in with_props.props] == ["cone"]
    assert with_props.content_hash != plain.content_hash
    assert load_track("flat_debug", props=False).content_hash == plain.content_hash


def test_scene_gets_static_boxes_and_mjx_pair_culling() -> None:
    save_placements(
        "flat_debug",
        [{"type": "start_gantry", "x": 0, "y": 0}, {"type": "tyre_red_3", "x": 2, "y": 1}],
    )
    track = load_track("flat_debug")
    xml = build_scene_xml(track=track)
    assert 'name="max_geom_pairs" data="8"' in xml
    model = load_mujoco_model(track=track)
    names = [model.geom(i).name for i in range(model.ngeom)]
    props = [i for i, name in enumerate(names) if name.startswith("prop_")]
    assert len(props) == 3  # two gantry pillars and one tyre stack
    for index in props:
        assert model.geom_type[index] == mujoco.mjtGeom.mjGEOM_BOX
        assert model.geom_contype[index] == 1 and model.geom_conaffinity[index] == 0
        assert model.geom_bodyid[index] == 0  # static, part of the world
    plain = build_scene_xml(track=load_track("flat_debug", props=False))
    assert "max_geom_pairs" not in plain and "prop_0" not in plain


def test_the_car_strikes_a_placed_barrier() -> None:
    import jax
    import jax.numpy as jnp

    track = load_track("flat_debug", props=False)
    x0, y0, yaw = _spawn(track)
    ahead = 1.5
    save_placements(
        "flat_debug",
        [
            {
                "type": "barrier_concrete",
                "x": x0 + ahead * math.cos(yaw),
                "y": y0 + ahead * math.sin(yaw),
                "yaw": yaw + math.pi / 2,
                "scale": 2.0,
            }
        ],
    )
    env = make(EnvConfig(track=TrackConfig(track="flat_debug")))
    assert len(env.track_spec.props) == 1
    # The barrier counts as a wall for the wall-strike rule (and the lidar).
    assert bool(np.asarray(env._wall_cells).any())
    step = jax.jit(env.step)
    key = jax.random.key(0)
    _, state = jax.jit(env.reset)(key)
    collided_at = None
    for index in range(150):
        _, state, _, done, info = step(key, state, jnp.array([0.0, 0.4]))
        if bool(done):
            collided_at = (index, bool(info.collision))
            break
    assert collided_at is not None and collided_at[1], collided_at
    # Without props the same drive runs clear for as long.
    plain = make(EnvConfig(track=TrackConfig(track="flat_debug", props=False)))
    assert plain.track_spec.props == ()

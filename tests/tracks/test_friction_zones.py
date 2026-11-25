from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from test_obj_import import write_hallway_objs  # pytest puts this folder on the path

from roboracer_sim.tracks import load_track
from roboracer_sim.tracks.friction_zones import (
    FrictionZone,
    apply_friction_zones,
    friction_colour,
    load_friction_zones,
)
from roboracer_sim.tracks.obj_import import import_obj_map

# The test hallway: a corridor ring between outer walls (0.2..10.8 x 0.2..6.8)
# and a closed room (1.6..9.4 x 1.6..5.4). This zone spans the bottom corridor
# and the room's wall at y = 1.6.
ZONE = {"x0": 3.0, "y0": 0.0, "x1": 6.0, "y1": 2.2, "friction": 0.3}
CORRIDOR = np.array([[4.5, 0.9]])
OUTSIDE = np.array([[8.0, 0.9]])
WALL = np.array([[4.5, 1.6]])


@pytest.fixture
def hall(tmp_path: Path) -> Path:
    floor, walls = write_hallway_objs(tmp_path)
    import_obj_map([floor, walls], name="hall", up="z", output_root=tmp_path / "maps")
    return tmp_path / "maps" / "hall"


def traction(track, xy: np.ndarray) -> float:
    return float(track.surfaces[int(track.sample_surface(xy)[0])].traction_scale)


def test_a_zone_sets_the_grip_of_the_track_it_covers_but_not_walls(hall: Path) -> None:
    before = load_track(hall)
    wall_surface = int(before.sample_surface(WALL)[0])
    assert before.surfaces[wall_surface].off_track
    labels_before = np.asarray(before.surface_labels).copy()

    result = apply_friction_zones(hall, [ZONE])
    assert result["zones"] == 1 and result["cells"] > 0
    track = load_track(hall)  # the manifest hashes still verify
    zone_surface = track.surfaces[int(track.sample_surface(CORRIDOR)[0])]
    assert zone_surface.traction_scale == pytest.approx(0.3)
    assert not zone_surface.off_track and zone_surface.name == "friction 0.3"
    assert tuple(zone_surface.color_rgb) == friction_colour(0.3)
    assert traction(track, OUTSIDE) == pytest.approx(traction(before, OUTSIDE))
    # The wall inside the zone stays a wall: zones never turn walls into track.
    assert int(track.sample_surface(WALL)[0]) == wall_surface
    assert load_friction_zones(hall) == [FrictionZone.parse(ZONE)]

    # Re-applying is stable, and clearing restores the map exactly.
    apply_friction_zones(hall, load_friction_zones(hall))
    assert len(load_track(hall).surfaces) == len(track.surfaces)
    apply_friction_zones(hall, [])
    cleared = load_track(hall)
    assert len(cleared.surfaces) == len(before.surfaces)
    np.testing.assert_array_equal(np.asarray(cleared.surface_labels), labels_before)


def test_zones_share_a_surface_per_friction_and_later_zones_win(hall: Path) -> None:
    second = {**ZONE, "x0": 4.0, "x1": 5.0, "friction": 1.4}
    third = {**ZONE, "x0": 7.0, "x1": 9.0}  # same friction as the first
    apply_friction_zones(hall, [ZONE, second, third])
    track = load_track(hall)
    assert traction(track, CORRIDOR) == pytest.approx(1.4)  # drawn over the first
    assert traction(track, np.array([[3.5, 0.9]])) == pytest.approx(0.3)
    assert traction(track, OUTSIDE) == pytest.approx(0.3)
    assert sum(surface.name.startswith("friction") for surface in track.surfaces) == 2


def test_bad_zones_are_refused(hall: Path) -> None:
    for zone in (
        {**ZONE, "friction": 0.0},
        {**ZONE, "friction": 9.0},
        {**ZONE, "x1": ZONE["x0"]},
        {"x0": 1.0},
        {**ZONE, "y0": float("nan")},
    ):
        with pytest.raises(ValueError):
            apply_friction_zones(hall, [zone])
    with pytest.raises(ValueError):
        apply_friction_zones(hall, [ZONE] * 65)


def test_erasing_a_zoned_map_keeps_its_zones(hall: Path) -> None:
    from roboracer_sim.tracks.terrain_edit import erase_terrain

    apply_friction_zones(hall, [ZONE])
    erase_terrain(hall, [[5.5, 1.6, 0.4]])  # a bit of the room wall, inside the zone
    track = load_track(hall)
    assert abs(track.sample_height(np.array([[5.5, 1.6]]))[0]) < 0.05
    assert traction(track, CORRIDOR) == pytest.approx(0.3)
    # The erased wall is floor now, inside the zone.
    assert traction(track, np.array([[5.5, 1.6]])) == pytest.approx(0.3)
    apply_friction_zones(hall, [])
    assert traction(load_track(hall), CORRIDOR) == pytest.approx(1.0)


def test_friction_endpoints(hall: Path, tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.server import create_app

    client = TestClient(
        create_app(tmp_path / "rollouts", allow_imports=True, track_root=hall.parent)
    )
    assert client.get("/api/maps/hall/friction").json()["zones"] == []
    saved = client.put("/api/maps/hall/friction", json={"zones": [ZONE]})
    assert saved.status_code == 200, saved.text
    assert saved.json()["zones"] == 1 and saved.json()["cells"] > 0
    runs = client.get("/api/runs").json()["runs"]
    assert saved.json()["run_id"] in [run["run_id"] for run in runs]  # a fresh preview
    assert client.get("/api/maps/hall/friction").json()["zones"] == [ZONE]
    bad = client.put("/api/maps/hall/friction", json={"zones": [{**ZONE, "friction": -1}]})
    assert bad.status_code == 422
    assert client.put("/api/maps/hall/friction", json={"zones": "x"}).status_code == 422
    assert client.get("/api/maps/nope/friction").status_code == 404
    cleared = client.put("/api/maps/hall/friction", json={"zones": []})
    assert cleared.status_code == 200 and cleared.json()["zones"] == 0


def test_the_car_gets_the_zone_friction_under_each_wheel(hall: Path) -> None:
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from roboracer_sim import ActionConfig, EnvConfig, EpisodeConfig, TrackConfig, make

    apply_friction_zones(hall, [ZONE])
    env = make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track=str(hall)),
            action=ActionConfig(mode="physical"),
            episode=EpisodeConfig(duration_seconds=3600, offroad_grace_seconds=3600),
        )
    )
    wheels = np.asarray(env.model_ids.wheel_collision_geoms)
    reset_at, controls = jax.jit(env.reset_at), jax.jit(env.control_inputs)

    def wheel_friction(x: float, y: float) -> np.ndarray:
        _, state = reset_at(jnp.asarray((x, y), jnp.float32), jnp.float32(0.0))
        _, model, _ = controls(state, jnp.zeros(2, jnp.float32))
        return np.asarray(model.geom_friction)[wheels, 0]

    np.testing.assert_allclose(wheel_friction(4.5, 0.9), 0.3, rtol=1e-6)
    np.testing.assert_allclose(wheel_friction(8.0, 0.9), 1.0, rtol=1e-6)


# A waypoint path driven through the room, off the detected track (a thin loop).
ROOM_PATH = np.array([[3.0, 3.5], [8.0, 3.5], [8.0, 3.6], [3.0, 3.6]])
ROOM_ZONE = {"x0": 4.0, "y0": 2.5, "x1": 7.0, "y1": 4.5, "friction": 0.3}


def test_zones_reach_the_ground_along_saved_waypoints(hall: Path) -> None:
    assert apply_friction_zones(hall, [ROOM_ZONE])["cells"] == 0  # the room is off the track
    result = apply_friction_zones(hall, [ROOM_ZONE], [ROOM_PATH])
    assert result["cells"] > 0
    track = load_track(hall)
    on_path = track.surfaces[int(track.sample_surface(np.array([[5.5, 3.55]]))[0])]
    assert on_path.traction_scale == pytest.approx(0.3)
    assert on_path.off_track  # a zone changes grip, never the off-track rule
    # Farther from the path than the track's half-width: untouched.
    assert traction(track, np.array([[5.5, 2.7]])) == pytest.approx(0.95)
    # Re-applying without paths reuses the ones the zones were saved with.
    apply_friction_zones(hall, load_friction_zones(hall))
    assert traction(load_track(hall), np.array([[5.5, 3.55]])) == pytest.approx(0.3)


def test_the_server_uses_the_maps_saved_paths(hall: Path, tmp_path: Path) -> None:
    from io import BytesIO

    from fastapi.testclient import TestClient
    from PIL import Image

    from roboracer_sim.replay.server import create_app

    paths = tmp_path / "paths"
    (paths / "hall").mkdir(parents=True)
    rows = "\n".join(f"{x},{y},0.0,1.0" for x, y in ROOM_PATH)
    (paths / "hall" / "through_room.csv").write_text(rows + "\n", encoding="utf-8")
    client = TestClient(
        create_app(
            tmp_path / "rollouts", allow_imports=True, track_root=hall.parent, path_root=paths
        )
    )
    info = client.get("/api/maps/hall/friction").json()
    mask = np.asarray(Image.open(BytesIO(client.get("/api/maps/hall/drivable.png").content)))
    (x0, x1), (y0, y1) = info["bounds"]["x"], info["bounds"]["y"]
    rows_count, columns = mask.shape

    def editable(x: float, y: float) -> bool:
        column = round((x - x0) / (x1 - x0) * (columns - 1))
        row = rows_count - 1 - round((y - y0) / (y1 - y0) * (rows_count - 1))  # north first
        return bool(mask[row, column])

    assert editable(5.5, 3.55) and editable(4.5, 0.9)  # the path, and the track
    assert not editable(5.5, 2.7) and not editable(4.5, 1.6)  # far ground, and a wall
    saved = client.put("/api/maps/hall/friction", json={"zones": [ROOM_ZONE]})
    assert saved.status_code == 200 and saved.json()["cells"] > 0
    assert traction(load_track(hall), np.array([[5.5, 3.55]])) == pytest.approx(0.3)

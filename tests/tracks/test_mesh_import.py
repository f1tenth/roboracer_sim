from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.tracks import load_track
from roboracer_sim.tracks.centerline_import import CenterlineImportConfig, write_bundle
from roboracer_sim.tracks.mesh_import import (
    TRACK,
    UNSCANNED,
    MeshSection,
    Pose,
    auto_loop,
    build_scan_circuit,
    fuse_heightfield,
    read_obj,
    register_sections,
)


def _height(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Gentle undulation plus a 0.8 m raised deck reached by a 45 degree bank."""

    deck = np.clip((y - 12.0) / 0.8, 0.0, 1.0) * 0.8
    return 0.25 * np.sin(x / 3.0) + 0.1 * np.cos(y / 2.5) + deck


def _texture(seed: int, shape: tuple[int, int]) -> np.ndarray:
    from scipy import ndimage

    noise = np.random.default_rng(seed).random(shape + (3,))
    blurred = np.stack([ndimage.gaussian_filter(noise[..., k], 4) for k in range(3)], axis=-1)
    # Stretch to full contrast, like painted or weathered surfaces.
    low, high = blurred.min(axis=(0, 1)), blurred.max(axis=(0, 1))
    return (blurred - low) / (high - low)


def _section(
    name: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    colors: np.ndarray,
    pose: Pose,
    spacing: float = 0.1,
) -> MeshSection:
    """A gridded mesh of the world terrain, expressed in its own local frame."""

    xs = np.arange(*x_range, spacing)
    ys = np.arange(*y_range, spacing)
    xx, yy = np.meshgrid(xs, ys)
    world = np.column_stack((xx.ravel(), yy.ravel(), _height(xx, yy).ravel()))
    # Colours are interpolated from one world texture (one texel per 0.1 m),
    # so overlapping sections agree wherever they sample the surface.
    from scipy import ndimage

    coords = (yy.ravel() / 0.1, xx.ravel() / 0.1)
    vertex_colors = 0.25 + 0.6 * np.stack(
        [ndimage.map_coordinates(colors[..., k], coords, order=1) for k in range(3)], axis=-1
    )
    rows, columns = xx.shape
    index = np.arange(rows * columns).reshape(rows, columns)
    a, b = index[:-1, :-1].ravel(), index[:-1, 1:].ravel()
    c, d = index[1:, :-1].ravel(), index[1:, 1:].ravel()
    faces = np.concatenate((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    local = pose.inverse().apply(world)
    return MeshSection(name, local, faces, vertex_colors)


@pytest.fixture(scope="module")
def sections() -> tuple[list[MeshSection], dict[str, Pose]]:
    texture = _texture(3, (200, 400))
    truth = {
        "a": Pose(),
        "b": Pose(np.radians(37.0), 3.0, -2.0, 0.4),
    }
    other = _texture(99, (200, 400))
    built = [
        _section("a", (0.0, 16.0), (0.0, 16.0), texture, truth["a"]),
        # An offset sampling lattice, as two real scans never share vertices.
        _section("b", (8.037, 24.0), (0.053, 16.0), texture, truth["b"]),
        # Unrelated scenery: different terrain texture and no shared footprint.
        _section("c", (0.0, 12.0), (0.0, 12.0), other, Pose(np.radians(-70.0), 40.0, 5.0, 1.0)),
    ]
    return built, truth


def test_registration_recovers_overlapping_pose_and_rejects_unrelated(sections) -> None:
    built, truth = sections
    registration = register_sections(built, reference="a")
    assert registration.unplaced == ("c",)
    pose = registration.poses["b"]
    expected = truth["b"]
    assert np.degrees(pose.yaw) % 360 == pytest.approx(37.0, abs=0.3)
    assert pose.tx == pytest.approx(expected.tx, abs=0.05)
    assert pose.ty == pytest.approx(expected.ty, abs=0.05)
    assert pose.tz == pytest.approx(expected.tz, abs=0.03)


def test_fusion_loop_and_bundle(sections, tmp_path: Path) -> None:
    built, truth = sections
    terrain = fuse_heightfield(built, truth, cell=0.1)
    xy = terrain.grid_xy()
    error = terrain.heights.ravel() - _height(xy[:, 0], xy[:, 1])
    inside = terrain.scanned.ravel() & (xy[:, 0] > 1) & (xy[:, 0] < 23) & (xy[:, 1] > 1)
    # Drivable ground is reproduced to about a centimetre...
    ground = inside & (xy[:, 1] < 11.5)
    assert np.percentile(np.abs(error[ground]), 95) < 0.015
    # ...while each cell keeps the top of steep surfaces such as the bank.
    bank = inside & (xy[:, 1] > 12.1) & (xy[:, 1] < 12.7)
    assert 0.0 < float(np.median(error[bank])) < 0.1

    loop = auto_loop(terrain, half_width=0.5)
    config = CenterlineImportConfig(
        track_id="synthetic_scan", display_name="Synthetic scan", scale=1.0, cell_size=0.1
    )
    circuit = build_scan_circuit(terrain, loop, config, half_width=0.5)
    track = load_track(write_bundle(circuit, config, tmp_path / "scan"))
    assert {"scanned", "custom"} <= set(track.metadata["tags"])
    assert track.reference_line.total_length > 20.0
    # The whole route sits on the track surface, below the raised deck.
    on_route = track.sample_surface(track.reference_line.points[:, :2])
    assert set(on_route.tolist()) == {TRACK}
    assert float(track.reference_line.points[:, 1].max()) < 12.0
    assert UNSCANNED in set(np.unique(track.surface_labels).tolist())


def test_read_obj_converts_y_up_and_colours(tmp_path: Path) -> None:
    path = tmp_path / "mesh.obj"
    path.write_text(
        "#Generated by the ZED SDK.\n"
        "v 1.0 2.0 3.0 1.0 0.5 0.0\n"
        "v 2.0 2.0 3.0 1.0 0.5 0.0\n"
        "v 1.0 2.0 2.0 1.0 0.5 0.0\n"
        "v 2.0 2.0 2.0 1.0 0.5 0.0\n"
        "vn 0 1 0\n"
        "f 1//1 2//1 4//1 3//1\n",
        encoding="utf-8",
    )
    section = read_obj(path)
    # Y-up (x, y, z) becomes Z-up (x, -z, y); the quad is fan-triangulated.
    np.testing.assert_allclose(section.vertices[0], (1.0, -3.0, 2.0))
    assert section.faces.tolist() == [[0, 1, 3], [0, 3, 2]]
    np.testing.assert_allclose(section.colors[0], (1.0, 0.5, 0.0))


def test_path_loop_follows_grey_ring_and_measures_width() -> None:
    from roboracer_sim.tracks.mesh_import import FusedTerrain, path_loop

    cell = 0.05
    yy, xx = np.mgrid[0:400, 0:300] * cell  # 15 x 20 m
    # Elliptical grey ring (radii 5 x 7 m, 1.4 m wide) through warm green ground.
    radius = np.hypot((xx - 7.5) / 5.0, (yy - 10.0) / 7.0)
    ring = np.abs(radius - 1.0) * 6.0 < 0.7
    colors = np.where(ring[..., None], (0.42, 0.44, 0.47), (0.35, 0.48, 0.22))
    terrain = FusedTerrain(
        np.zeros(ring.shape, dtype=np.float32),
        colors,
        np.ones(ring.shape, bool),
        np.zeros(2),
        cell,
    )
    loop, widths = path_loop(terrain)
    on_ellipse = np.hypot((loop[:, 0] - 7.5) / 5.0, (loop[:, 1] - 10.0) / 7.0)
    np.testing.assert_allclose(on_ellipse, 1.0, atol=0.03)
    # The ring is about 1.4 m wide; half width minus the 0.1 m edge margin.
    assert float(np.median(widths)) == pytest.approx(0.6, abs=0.1)
    signed_area = np.sum(
        loop[:, 0] * np.roll(loop[:, 1], -1) - np.roll(loop[:, 0], -1) * loop[:, 1]
    )
    assert signed_area > 0

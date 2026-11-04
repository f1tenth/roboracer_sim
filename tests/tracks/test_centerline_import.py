from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.tracks import load_track
from roboracer_sim.tracks.centerline_import import (
    ASPHALT,
    GRASS,
    KERB,
    CenterlineImportConfig,
    build_circuit,
    main,
    read_centerline_csv,
    write_bundle,
)


def _stadium_csv(path: Path, *, straight: float = 200.0, radius: float = 50.0) -> Path:
    """Counter-clockwise real-scale stadium starting mid bottom straight."""

    spacing = 5.0
    half = straight / 2.0
    points: list[tuple[float, float]] = []
    points += [(x, -radius) for x in np.arange(0.0, half, spacing)]
    for angle in np.arange(-np.pi / 2, np.pi / 2, spacing / radius):
        points.append((half + radius * np.cos(angle), radius * np.sin(angle)))
    points += [(x, radius) for x in np.arange(half, -half, -spacing)]
    for angle in np.arange(np.pi / 2, 3 * np.pi / 2, spacing / radius):
        points.append((-half + radius * np.cos(angle), radius * np.sin(angle)))
    points += [(x, -radius) for x in np.arange(-half, 0.0, spacing)]
    # Asymmetric widths check the right/left column order: 8 m right, 4 m left.
    rows = [f"{x:.6f},{y:.6f},8.0,4.0" for x, y in points]
    path.write_text("# x_m,y_m,w_tr_right_m,w_tr_left_m\n" + "\n".join(rows) + "\n")
    return path


def test_imported_bundle_loads_with_scaled_geometry_and_surfaces(tmp_path: Path) -> None:
    config = CenterlineImportConfig(track_id="stadium", display_name="Stadium")
    circuit = build_circuit(read_centerline_csv(_stadium_csv(tmp_path / "s.csv")), config)
    track = load_track(write_bundle(circuit, config, tmp_path / "stadium"))

    expected_length = 0.1 * (2 * 200.0 + 2 * np.pi * 50.0)
    assert track.track_id == "stadium"
    assert track.reference_line.total_length == pytest.approx(expected_length, rel=0.02)
    np.testing.assert_allclose(track.reference_line.widths.mean(axis=0), (0.4, 0.8), atol=0.02)
    assert float(np.abs(track.heightfield_m).max()) == 0.0

    # The import recentres the circuit, so the bottom straight lies at y = -5 m.
    # Counter-clockwise travel puts track-left (+y) toward the infield.
    offsets = np.arange(-1.5, 1.5, 0.01)
    probes = np.column_stack((np.zeros_like(offsets), -5.0 + offsets))
    surfaces = track.sample_surface(probes)
    asphalt = offsets[surfaces == ASPHALT]
    cell = float(track.cell_size_xy.max())
    assert asphalt.max() == pytest.approx(0.4, abs=cell)
    assert asphalt.min() == pytest.approx(-0.8, abs=cell)
    assert KERB in surfaces[offsets > asphalt.max()]
    assert KERB in surfaces[offsets < asphalt.min()]
    assert track.sample_surface(np.array([[0.0, 0.0]])).item() == GRASS

    speeds = track.reference_line.target_speeds
    assert speeds.max() == pytest.approx(config.maximum_speed)
    # The 5 m scaled bends limit speed near sqrt(a_lat * r) = sqrt(15) m/s.
    assert speeds.min() < 4.2
    assert len(track.checkpoints) == config.checkpoints


def test_cli_refuses_to_overwrite(tmp_path: Path) -> None:
    source = _stadium_csv(tmp_path / "s.csv")
    main([str(source), str(tmp_path / "out")])
    assert load_track(tmp_path / "out").track_id == "out"
    with pytest.raises(FileExistsError):
        main([str(source), str(tmp_path / "out")])


def test_terrain_sampler_sets_road_profile_and_hillside(tmp_path: Path) -> None:
    table = read_centerline_csv(_stadium_csv(tmp_path / "s.csv"))
    config = CenterlineImportConfig(track_id="hill", display_name="Hill")

    # A real-scale 5% slope rising toward +x plus a ripple across +y.
    def terrain(xy: np.ndarray) -> np.ndarray:
        return 0.05 * xy[:, 0] + 2.0 * np.sin(xy[:, 1] / 20.0)

    circuit = build_circuit(table, config, terrain)
    track = load_track(write_bundle(circuit, config, tmp_path / "hill", provenance={"t": 1}))
    assert (tmp_path / "hill" / "source.json").is_file()

    z = track.reference_line.points[:, 2]
    assert float(z.min()) == pytest.approx(0.0, abs=1e-5)
    # Grades are preserved at scale: 0.05 slope over the 30 m scaled span.
    assert float(np.ptp(z)) == pytest.approx(0.05 * 300.0 * 0.1, rel=0.2)

    # The road is level across its width on the bottom straight (y = -5 m).
    across = np.array([[3.0, -5.0 - 0.6], [3.0, -5.0], [3.0, -5.0 + 0.3]])
    heights = track.sample_height(across)
    assert float(np.ptp(heights)) < 0.01
    # Far from the road the field follows the hillside, not the road profile.
    far = track.sample_height(np.array([[0.0, 0.0], [12.0, 0.0]]))
    assert float(far[1] - far[0]) == pytest.approx(0.05 * 120.0 * 0.1, rel=0.25)


def test_alignment_recovers_rigid_transform_despite_distractor_ways(tmp_path: Path) -> None:
    from roboracer_sim.tracks.georeference import _rotation, align_centerline

    table = read_centerline_csv(_stadium_csv(tmp_path / "s.csv"))
    source = table[:, :2]
    rotation = _rotation(37.0)
    translation = np.array([120.0, -80.0])
    mapped = source @ rotation.T + translation
    # Split the mapped circuit into ways and add a nearby kart track.
    ways = [mapped[:40], mapped[39:], np.vstack((mapped[-1], mapped[0]))]
    angle = np.linspace(0.0, 2.0 * np.pi, 80)
    ways.append(np.column_stack((60.0 * np.cos(angle), 30.0 * np.sin(angle))) + [300.0, 200.0])

    alignment = align_centerline(source, ways, search_radius_m=250.0)
    assert alignment.rotation_degrees == pytest.approx(37.0, abs=0.5)
    np.testing.assert_allclose(alignment.translation, translation, atol=1.5)
    assert alignment.median_residual_m < 1.0


def test_land_cover_replaces_only_grass_and_display_stride_applies(tmp_path: Path) -> None:
    from roboracer_sim.tracks.centerline_import import BUILDING, FOREST, RUNOFF
    from roboracer_sim.tracks.georeference import LAND_COVER_CLASSES

    table = read_centerline_csv(_stadium_csv(tmp_path / "s.csv"))
    config = CenterlineImportConfig(track_id="cover", display_name="Cover")
    forest, building = LAND_COVER_CLASSES.index("forest"), LAND_COVER_CLASSES.index("building")

    # Source-frame x > 0 is forest, everything else a building.
    def land_cover(xy: np.ndarray) -> np.ndarray:
        return np.where(xy[:, 0] > 0.0, forest, building)

    circuit = build_circuit(table, config, land_cover=land_cover)
    track = load_track(write_bundle(circuit, config, tmp_path / "cover"))
    labels = set(np.unique(track.surface_labels).tolist())
    assert {ASPHALT, KERB, RUNOFF, FOREST, BUILDING} <= labels
    assert GRASS not in labels
    # The infield at the map centre is classified, the road is not.
    assert track.sample_surface(np.array([[5.0, 0.0], [-5.0, 0.0], [0.0, -5.0]])).tolist() == [
        FOREST,
        BUILDING,
        ASPHALT,
    ]

    assert track.metadata["browser_grid_stride"] == config.browser_grid_stride
    rows, columns = track.shape
    stride = config.browser_grid_stride
    expected = (-(-(rows - 1) // stride) + 1, -(-(columns - 1) // stride) + 1)
    assert track._browser_grid_limits(None, None) == expected


def _write_worldcover_cache(cache: Path, codes: tuple[int, int, int, int]) -> None:
    """A 2x2-tile WorldCover-style GeoTIFF split into the reader's cache files."""

    import struct
    import zlib

    width, tile = 2048, 1024
    compressed = [zlib.compress(bytes([code]) * tile * tile) for code in codes]
    data_offset = 512
    offsets = struct.pack("<4I", *([0] * 4))
    counts = struct.pack("<4I", *(len(blob) for blob in compressed))
    scale = struct.pack("<3d", 3.0 / width, 3.0 / width, 0.0)
    tiepoint = struct.pack("<6d", 0.0, 0.0, 0.0, 12.0, 48.0, 0.0)
    blobs, entries, cursor = b"", [], data_offset
    for tag, kind, count, payload in (
        (324, 4, 4, offsets),
        (325, 4, 4, counts),
        (33550, 12, 3, scale),
        (33922, 12, 6, tiepoint),
    ):
        entries.append((tag, kind, count, cursor))
        blobs += payload
        cursor += len(payload)
    shorts = (
        (256, width),
        (257, width),
        (258, 8),
        (259, 8),
        (317, 1),
        (322, tile),
        (323, tile),
    )
    entries += [(tag, 3, 1, value) for tag, value in shorts]
    entries.sort()
    ifd = struct.pack("<H", len(entries)) + b"".join(
        struct.pack("<HHII", *entry) for entry in entries
    )
    header = b"II*\x00" + struct.pack("<I", 8) + ifd + struct.pack("<I", 0)
    header = header.ljust(data_offset, b"\x00") + blobs
    folder = cache / "worldcover"
    folder.mkdir(parents=True)
    (folder / "N45E012.header").write_bytes(header)
    for index, blob in enumerate(compressed):
        (folder / f"N45E012.tile{index}").write_bytes(blob)


def test_worldcover_reader_samples_tiles_from_cached_geotiff(tmp_path: Path) -> None:
    from roboracer_sim.tracks.georeference import WorldCover

    _write_worldcover_cache(tmp_path, (10, 30, 50, 80))
    reader = WorldCover(tmp_path)
    # Tile order is row-major from the north-west corner (48 N, 12 E).
    latitude = np.array([47.5, 47.5, 45.5, 45.5])
    longitude = np.array([12.5, 14.5, 12.5, 14.5])
    assert reader.sample(latitude, longitude).tolist() == [10, 30, 50, 80]


def test_progressive_banking_tilts_turns_toward_the_infield(tmp_path: Path) -> None:
    from roboracer_sim.tracks.centerline_import import loop_table

    # A counter-clockwise real-scale stadium loop given as bare points.
    loop = read_centerline_csv(_stadium_csv(tmp_path / "s.csv"))[:, :2]
    table = loop_table(loop, track_width=12.0)
    # The start lies mid-straight: on the bottom (y = -50 m) or top straight.
    assert abs(abs(table[0, 1]) - 50.0) < 1e-6
    assert abs(table[0, 0]) < 15.0

    config = CenterlineImportConfig(
        track_id="oval",
        display_name="Oval",
        turn_banking=(24.0, 28.0),
        straight_banking=7.0,
    )
    track = load_track(write_bundle(build_circuit(table, config), config, tmp_path / "oval"))
    assert "banked" in track.metadata["tags"]
    line = track.reference_line
    points, lateral = line.points[:, :2], line.lateral_axes[:, :2]

    def slope_degrees(index: int, offset: float) -> float:
        # Track-left is the infield on a counter-clockwise loop, so the
        # surface must fall toward +lateral (positive angle = falls left).
        direction = lateral[index] / np.linalg.norm(lateral[index])
        a, b = (
            points[index] + (offset - 0.1) * direction,
            points[index] + (offset + 0.1) * direction,
        )
        heights = track.sample_height(np.stack((a, b)))
        return float(np.degrees(np.arctan((heights[0] - heights[1]) / 0.2)))

    straight = int(np.argmin(np.abs(points[:, 0]) + 100 * (points[:, 1] > 0)))
    corner = int(np.argmax(points[:, 0]))
    assert slope_degrees(straight, 0.0) == pytest.approx(7.0, abs=0.7)
    inner, outer = slope_degrees(corner, 0.4), slope_degrees(corner, -0.4)
    assert 23.0 < inner < outer < 29.0
    # The centerline itself stays at the base elevation.
    assert float(np.abs(line.points[:, 2]).max()) < 1e-6


def test_photo_texture_paints_sim_road_over_imagery(tmp_path: Path) -> None:
    table = read_centerline_csv(_stadium_csv(tmp_path / "s.csv"))
    config = CenterlineImportConfig(track_id="photo", display_name="Photo")
    calls: list[float] = []

    # A "photo" that is pure green west of x = 0 and pure blue east of it.
    def imagery(source_xy: np.ndarray, ground_resolution: float) -> np.ndarray:
        calls.append(ground_resolution)
        east = (source_xy[:, 0] > 0.0)[:, None]
        return np.where(east, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0))

    circuit = build_circuit(table, config, imagery=imagery, texture_size=512)
    texture = circuit.browser_albedo
    assert texture is not None and texture.dtype == np.uint8
    assert max(texture.shape[:2]) == 512
    # Real metres per pixel: map span / 511 pixels, divided by the 1:10 scale.
    span = float(np.ptp(circuit.bounds_xy, axis=1).max())
    assert calls[-1] == pytest.approx(span / 511 / config.scale)

    track = load_track(write_bundle(circuit, config, tmp_path / "photo"))
    from PIL import Image

    stored = np.flipud(np.asarray(Image.open(tmp_path / "photo" / "albedo.png")))
    np.testing.assert_array_equal(stored, texture)
    assert track.shape != stored.shape[:2]

    def pixel(x: float, y: float) -> np.ndarray:
        (x0, x1), (y0, y1) = circuit.bounds_xy
        column = round((x - x0) / (x1 - x0) * (texture.shape[1] - 1))
        row = round((y - y0) / (y1 - y0) * (texture.shape[0] - 1))
        return texture[row, column].astype(int)

    # The sim road (bottom straight at y = -5 m) is painted asphalt grey...
    road = pixel(3.0, -5.0)
    assert abs(road[0] - road[2]) < 20 and road[1] < 120
    # ...while the infield keeps the photo, east blue and west green.
    assert pixel(4.0, 0.0)[2] > 150 and pixel(-4.0, 0.0)[1] > 150


def test_mosaic_sampling_uses_pixel_centres() -> None:
    from roboracer_sim.tracks.georeference import _Mosaic

    pixels = np.zeros((2, 2, 3), dtype=np.float32)
    pixels[0, 1] = (1.0, 0.0, 0.0)  # north-east pixel
    mosaic = _Mosaic(pixels, left=100.0, top=50.0, pixel=10.0)
    # Pixel (row 0, column 1) is centred at x = 115, y = 45.
    np.testing.assert_allclose(mosaic.sample(np.array([[115.0, 45.0]]))[0], (1.0, 0.0, 0.0))
    np.testing.assert_allclose(mosaic.sample(np.array([[110.0, 45.0]]))[0], (0.5, 0.0, 0.0))

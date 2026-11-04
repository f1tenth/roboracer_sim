"""Import a real-world circuit centerline as a portable, asset-backed bundle.

The input is a closed centerline with per-point track widths in the TUMFTM
racetrack-database CSV layout (``x_m,y_m,w_tr_right_m,w_tr_left_m``), given in
metres and ordered in the racing direction with the first row on the start line.
The importer scales the circuit to vehicle scale, smooths it, rasterizes road,
kerb, run-off, and grass surfaces, derives a curvature-limited speed profile,
and writes a schema-v1 bundle that ``load_track()`` validates like any other.

Without a terrain source the circuit is flat. With ``--elevation srtm`` and an
``--anchor LAT,LON`` near the real circuit, the centerline is georeferenced
against OpenStreetMap and real SRTM elevation is sampled for the road profile
and the surrounding hillside (see ``georeference``). Vertical distances use the
same scale as horizontal ones, so real gradients are preserved.

Examples:
    python -m roboracer_sim.tracks.centerline_import --tumftm Spielberg \\
        --id red_bull_ring --display-name "Red Bull Ring (1:10)" \\
        --width-scale 1.5 --elevation srtm --anchor 47.2197,14.7647 \\
        external_tracks/red_bull_ring
    python -m roboracer_sim.tracks.centerline_import my_track.csv /tmp/my_track
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .generators import _closed_arc_length_resample, _closed_catmull_rom
from .loader import load_track

TUMFTM_URL = (
    "https://raw.githubusercontent.com/TUMFTM/racetrack-database/master/tracks/{name}.csv"
)

ASPHALT, KERB, RUNOFF, GRASS = 0, 1, 2, 3
FOREST, SHRUB, FARMLAND, PAVED, BUILDING, GRAVEL, WATER = 4, 5, 6, 7, 8, 9, 10
_SURFACES = (
    # id, name, traction_scale, rolling_resistance, off_track, color_rgb
    (ASPHALT, "asphalt", 1.0, 0.015, False, (72, 76, 82)),
    (KERB, "kerb", 0.9, 0.03, False, (196, 48, 42)),
    (RUNOFF, "gravel_runoff", 0.55, 0.08, True, (166, 152, 124)),
    (GRASS, "grass", 0.40, 0.12, True, (78, 122, 58)),
    (FOREST, "forest", 0.35, 0.20, True, (36, 70, 38)),
    (SHRUB, "shrub", 0.40, 0.16, True, (102, 110, 56)),
    (FARMLAND, "farmland", 0.45, 0.14, True, (158, 148, 82)),
    (PAVED, "paved_area", 0.95, 0.02, True, (116, 116, 120)),
    (BUILDING, "building", 0.90, 0.02, True, (150, 98, 86)),
    (GRAVEL, "gravel", 0.50, 0.10, True, (178, 166, 140)),
    (WATER, "water", 0.30, 0.30, True, (62, 102, 140)),
)
# Surface IDs for georeference.LAND_COVER_CLASSES, in the same order.
_LAND_COVER_SURFACES = (GRASS, FOREST, SHRUB, FARMLAND, PAVED, BUILDING, GRAVEL, WATER)
_VEGETATION = (GRASS, FOREST, SHRUB, FARMLAND)
_KERB_STRIPE_RGB = (232, 232, 228)


@dataclass(frozen=True, slots=True)
class CenterlineImportConfig:
    """Scaling, rasterization, and pace parameters for an imported circuit."""

    track_id: str
    display_name: str
    description: str = ""
    license: str = ""
    scale: float = 0.1
    width_scale: float = 1.0
    cell_size: float = 0.15
    reference_spacing: float = 0.15
    smoothing_samples: float = 1.0
    kerb_width: float = 0.15
    kerb_stripe_length: float = 0.30
    runoff_width: float = 0.45
    margin: float = 1.5
    maximum_speed: float = 5.0
    minimum_speed: float = 1.5
    lateral_acceleration: float = 3.0
    longitudinal_acceleration: float = 2.0
    checkpoints: int = 8
    vertical_scale: float = 1.0
    road_elevation_smoothing: float = 30.0
    terrain_smoothing: float = 20.0
    road_blend: float = 1.5
    contour_interval: float = 0.5
    hillshade_relief: float = 4.0
    browser_grid_stride: int = 2
    turn_banking: tuple[float, float] = (0.0, 0.0)
    straight_banking: float = 0.0

    @property
    def banked(self) -> bool:
        return max(*self.turn_banking, self.straight_banking) > 0.0

    def __post_init__(self) -> None:
        positive = (
            "scale",
            "width_scale",
            "cell_size",
            "reference_spacing",
            "kerb_width",
            "kerb_stripe_length",
            "maximum_speed",
            "minimum_speed",
            "lateral_acceleration",
            "longitudinal_acceleration",
            "vertical_scale",
        )
        for name in positive:
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        nonnegative = (
            "smoothing_samples",
            "runoff_width",
            "margin",
            "road_elevation_smoothing",
            "terrain_smoothing",
            "road_blend",
            "contour_interval",
            "hillshade_relief",
        )
        for name in nonnegative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.minimum_speed > self.maximum_speed:
            raise ValueError("minimum_speed cannot exceed maximum_speed")
        for angle in (*self.turn_banking, self.straight_banking):
            if not 0.0 <= angle < 45.0:
                raise ValueError("banking angles must lie in [0, 45) degrees")
        if self.browser_grid_stride < 1:
            raise ValueError("browser_grid_stride must be at least one")
        if self.checkpoints < 1:
            raise ValueError("checkpoints must be at least one")


@dataclass(frozen=True, slots=True)
class ImportedCircuit:
    """Rasterized circuit arrays before they are written as a bundle."""

    bounds_xy: np.ndarray
    heightfield_m: np.ndarray
    albedo_rgb: np.ndarray
    surface_labels: np.ndarray
    reference_points: np.ndarray
    reference_widths: np.ndarray
    target_speeds: np.ndarray
    # (id, name, traction_scale, rolling_resistance, off_track, color_rgb) rows.
    surfaces: tuple[tuple[int, str, float, float, bool, tuple[int, int, int]], ...] = _SURFACES
    extra_tags: tuple[str, ...] = ()
    # Optional display texture covering the bounds at a finer resolution than
    # the grid (row zero at y_min, like albedo_rgb). Physics never reads it.
    browser_albedo: np.ndarray | None = None

    @property
    def length(self) -> float:
        closed = np.vstack((self.reference_points, self.reference_points[:1]))
        return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def read_centerline_csv(source: str | Path) -> np.ndarray:
    """Read ``x,y,right_width,left_width`` rows from a local path or URL."""

    text = str(source)
    if "://" in text:
        with urllib.request.urlopen(text, timeout=30) as response:  # noqa: S310
            lines = response.read().decode("utf-8").splitlines()
        table = np.loadtxt(lines, delimiter=",", comments="#", ndmin=2)
    else:
        table = np.loadtxt(Path(text).expanduser(), delimiter=",", comments="#", ndmin=2)
    if table.shape[1] != 4 or table.shape[0] < 4:
        raise ValueError("centerline CSV must contain at least four x,y,w_right,w_left rows")
    if not np.all(np.isfinite(table)) or np.any(table[:, 2:] <= 0):
        raise ValueError("centerline CSV must contain finite positions and positive widths")
    # A duplicated closing row would create a zero-length seam segment.
    if np.allclose(table[0, :2], table[-1, :2]):
        table = table[:-1]
    return table


def _periodic_smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    """Circular Gaussian smoothing along the first axis."""

    if sigma <= 0:
        return np.asarray(values, dtype=np.float64)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    return sum(
        weight * np.roll(values, -offset, axis=0)
        for offset, weight in zip(offsets, kernel, strict=True)
    )


def _closed_interp(
    source_s: np.ndarray, total: float, values: np.ndarray, target_s: np.ndarray
):
    closed_s = np.append(source_s, total)
    closed_values = np.vstack((values, values[:1]))
    return np.column_stack(
        [np.interp(target_s, closed_s, closed_values[:, i]) for i in range(values.shape[1])]
    )


def _speed_profile(xy: np.ndarray, config: CenterlineImportConfig) -> np.ndarray:
    """Curvature-limited speeds with periodic acceleration and braking passes."""

    forward = np.roll(xy, -1, axis=0) - xy
    spacing = np.linalg.norm(forward, axis=1)
    incoming = np.roll(forward, 1, axis=0)
    cross = incoming[:, 0] * forward[:, 1] - incoming[:, 1] * forward[:, 0]
    turn = np.arctan2(cross, np.sum(incoming * forward, axis=1))
    # Curvature over roughly one metre suppresses residual spline ripple.
    window = max(1.0, 1.0 / max(float(np.mean(spacing)), 1e-6))
    curvature = np.abs(_periodic_smooth(turn / np.maximum(spacing, 1e-9), window / 3.0))
    speed = np.sqrt(config.lateral_acceleration / np.maximum(curvature, 1e-9))
    speed = np.clip(speed, config.minimum_speed, config.maximum_speed)
    count = speed.shape[0]
    two_a = 2.0 * config.longitudinal_acceleration
    # Two laps of each pass make the closed-loop limits consistent at the seam.
    for _ in range(2):
        for index in range(count):
            previous = (index - 1) % count
            speed[index] = min(
                speed[index], np.sqrt(speed[previous] ** 2 + two_a * spacing[previous])
            )
        for index in range(count - 1, -1, -1):
            following = (index + 1) % count
            speed[index] = min(
                speed[index], np.sqrt(speed[following] ** 2 + two_a * spacing[index])
            )
    return speed.astype(np.float32)


def _banded_nearest(
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    reference_xy: np.ndarray,
    band: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Nearest closed-polyline segment for every cell within ``band`` metres.

    Returns distance (``inf`` outside the band), segment index, fraction along
    that segment, and signed lateral offset (positive to the track's left).
    Each segment only visits the cells inside its padded bounding box.
    """

    shape = (y_axis.shape[0], x_axis.shape[0])
    best = np.full(shape, np.inf)
    index_grid = np.zeros(shape, dtype=np.int64)
    fraction_grid = np.zeros(shape)
    signed_grid = np.zeros(shape)
    cell_x = float(x_axis[1] - x_axis[0])
    cell_y = float(y_axis[1] - y_axis[0])
    for index in range(reference_xy.shape[0]):
        start = reference_xy[index]
        end = reference_xy[(index + 1) % reference_xy.shape[0]]
        lower = np.minimum(start, end) - band
        upper = np.maximum(start, end) + band
        c0 = max(0, int(np.floor((lower[0] - x_axis[0]) / cell_x)))
        c1 = min(shape[1], int(np.ceil((upper[0] - x_axis[0]) / cell_x)) + 1)
        r0 = max(0, int(np.floor((lower[1] - y_axis[0]) / cell_y)))
        r1 = min(shape[0], int(np.ceil((upper[1] - y_axis[0]) / cell_y)) + 1)
        if c0 >= c1 or r0 >= r1:
            continue
        px, py = np.meshgrid(x_axis[c0:c1] - start[0], y_axis[r0:r1] - start[1])
        segment = end - start
        squared_length = float(segment @ segment)
        fraction = np.clip((px * segment[0] + py * segment[1]) / squared_length, 0.0, 1.0)
        rx = px - fraction * segment[0]
        ry = py - fraction * segment[1]
        distance = np.hypot(rx, ry)
        tangent = segment / np.sqrt(squared_length)
        window = (slice(r0, r1), slice(c0, c1))
        update = distance < best[window]
        best[window] = np.where(update, distance, best[window])
        index_grid[window] = np.where(update, index, index_grid[window])
        fraction_grid[window] = np.where(update, fraction, fraction_grid[window])
        signed_grid[window] = np.where(
            update, -rx * tangent[1] + ry * tangent[0], signed_grid[window]
        )
    best[best > band] = np.inf
    return best, index_grid, fraction_grid, signed_grid


TerrainSampler = Callable[[np.ndarray], np.ndarray]
"""Maps ``[N, 2]`` positions in the CSV's own unscaled frame to elevation metres."""

LandCoverSampler = Callable[[np.ndarray], np.ndarray]
"""Maps ``[N, 2]`` source-frame positions to ``georeference.LAND_COVER_CLASSES`` indices."""


def _terrain_albedo(
    heightfield: np.ndarray,
    labels: np.ndarray,
    cell_size: float,
    config: CenterlineImportConfig,
) -> np.ndarray:
    """Surface colors with hillshade, elevation tint, and contour lines.

    These cues only change appearance; physics reads the heightfield and labels.
    """

    palette = np.asarray([surface[5] for surface in _SURFACES], dtype=np.float64)
    albedo = palette[labels]
    road = (labels == ASPHALT) | (labels == KERB)

    # Lambertian hillshade from the north-west at 45 degrees, with exaggerated
    # relief so real-world gradients are visible, normalized to flat ground.
    gradient_y, gradient_x = np.gradient(heightfield.astype(np.float64), cell_size)
    relief = config.hillshade_relief
    normal = np.stack((-relief * gradient_x, -relief * gradient_y, np.ones_like(gradient_x)))
    normal /= np.linalg.norm(normal, axis=0)
    altitude, azimuth = np.radians(45.0), np.radians(315.0)
    light = np.array(
        (
            np.sin(azimuth) * np.cos(altitude),
            np.cos(azimuth) * np.cos(altitude),
            np.sin(altitude),
        )
    )
    shade = np.clip(np.einsum("k,kij->ij", light, normal) / np.sin(altitude), 0.45, 1.3)
    # Keep the road readable: half-strength shading on asphalt and kerbs.
    shade = np.where(road, 0.5 + 0.5 * shade, shade)
    albedo *= shade[..., None]

    span = float(np.ptp(heightfield))
    if span > 1e-6:
        # Valleys darker and bluer-green, hilltops lighter and yellower.
        height = (heightfield - heightfield.min()) / span
        vegetation = np.isin(labels, _VEGETATION)
        tint = (0.78 + 0.42 * height)[..., None] * albedo
        tint += (height[..., None] - 0.5) * np.array((26.0, 14.0, -18.0))
        albedo = np.where(vegetation[..., None], tint, albedo)

    if config.contour_interval > 0 and span > config.contour_interval:
        level = np.floor(heightfield / config.contour_interval).astype(np.int64)
        edge = np.zeros(level.shape, dtype=bool)
        edge[:, 1:] |= level[:, 1:] != level[:, :-1]
        edge[1:, :] |= level[1:, :] != level[:-1, :]
        # Widen lines to the browser display stride so decimation keeps them.
        for _ in range(max(1, config.browser_grid_stride) - 1):
            grown = edge.copy()
            grown[:, 1:] |= edge[:, :-1]
            grown[1:, :] |= edge[:-1, :]
            edge = grown
        major = edge & (level % 5 == 0)
        albedo[edge & ~road] *= 0.68
        albedo[major & ~road] *= 0.75
    return np.clip(albedo, 0, 255).astype(np.uint8)


def _smoothstep(value: np.ndarray) -> np.ndarray:
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3.0 - 2.0 * value)


def _banking_profile(
    points_xy: np.ndarray, config: CenterlineImportConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample inner/outer edge bank angles (radians) and the inside side.

    Corners blend from ``straight_banking`` to ``turn_banking`` with curvature,
    measured over about 20 real metres. The inside is +1 when it is the
    track-left side; it follows the loop's overall turning direction so ovals
    keep their straights tilted toward the infield.
    """

    forward = np.roll(points_xy, -1, axis=0) - points_xy
    spacing = np.linalg.norm(forward, axis=1)
    incoming = np.roll(forward, 1, axis=0)
    cross = incoming[:, 0] * forward[:, 1] - incoming[:, 1] * forward[:, 0]
    turn = np.arctan2(cross, np.sum(incoming * forward, axis=1))
    window = 20.0 * config.scale / float(np.mean(spacing))
    curvature = _periodic_smooth(turn / np.maximum(spacing, 1e-9), window / 3.0)
    lap_window = points_xy.shape[0] / 6.0
    overall = _periodic_smooth(curvature, lap_window / 3.0)
    inside = np.where(np.abs(overall) > 1e-9, np.sign(overall), np.sign(curvature))
    inside[inside == 0] = 1.0
    peak = float(np.abs(curvature).max())
    weight = _smoothstep(np.abs(curvature) / max(0.5 * peak, 1e-9))
    straight = np.radians(config.straight_banking)
    inner = straight + weight * (np.radians(config.turn_banking[0]) - straight)
    outer = straight + weight * (np.radians(config.turn_banking[1]) - straight)
    return inner, outer, inside


def _bank_rise(
    outward: np.ndarray,
    inner_width: np.ndarray,
    outer_width: np.ndarray,
    inner_angle: np.ndarray,
    outer_angle: np.ndarray,
) -> np.ndarray:
    """Height above the centerline across a progressively banked section.

    The bank angle varies linearly from the inner to the outer edge; beyond
    the edges the surface stays level at the edge height.
    """

    clipped = np.clip(outward, -inner_width, outer_width)
    span = np.maximum(inner_width + outer_width, 1e-9)

    def angle(offset: np.ndarray) -> np.ndarray:
        return inner_angle + (outer_angle - inner_angle) * (offset + inner_width) / span

    # Trapezoidal integral of the slope; exact for a linear tangent profile.
    return clipped * 0.5 * (np.tan(angle(np.zeros_like(clipped))) + np.tan(angle(clipped)))


ImagerySampler = Callable[[np.ndarray, float], np.ndarray]
"""Maps source-frame positions and a ground resolution (m) to RGB in [0, 1]."""


def _photo_texture(
    imagery: ImagerySampler,
    to_source: Callable[[np.ndarray], np.ndarray],
    points_xy: np.ndarray,
    reference_widths: np.ndarray,
    heightfield: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    config: CenterlineImportConfig,
    max_size: int,
) -> np.ndarray:
    """A viewer texture finer than the grid: aerial photo plus the sim road.

    The photo shows everything around the track. The sim's own asphalt and
    striped kerbs are painted on top at the sim road width (which may be wider
    than the real road), so the drawn road always matches physics. A light
    hillshade from the sim heightfield keeps relief readable.
    """

    from scipy import ndimage

    span_x, span_y = float(x_axis[-1] - x_axis[0]), float(y_axis[-1] - y_axis[0])
    step = max(span_x, span_y) / (max_size - 1)
    # No finer than half the source's native pixel: more pixels add no detail.
    native = getattr(getattr(imagery, "provider", None), "native_m", None)
    if native:
        step = max(step, 0.5 * native * config.scale)
    columns, rows = int(round(span_x / step)) + 1, int(round(span_y / step)) + 1
    xs = np.linspace(x_axis[0], x_axis[-1], columns)
    ys = np.linspace(y_axis[0], y_axis[-1], rows)
    ground_resolution = step / config.scale
    # Fetch once for the whole texture (its border bounds the area), then sample in blocks.
    border = np.concatenate(
        (
            np.column_stack((xs, np.full(columns, ys[0]))),
            np.column_stack((xs, np.full(columns, ys[-1]))),
            np.column_stack((np.full(rows, xs[0]), ys)),
            np.column_stack((np.full(rows, xs[-1]), ys)),
        )
    )
    imagery(to_source(border), ground_resolution)
    photo = np.empty((rows, columns, 3), dtype=np.float32)
    for start in range(0, rows, 256):
        yy, xx = np.meshgrid(ys[start : start + 256], xs, indexing="ij")
        block = np.column_stack((xx.ravel(), yy.ravel()))
        photo[start : start + 256] = imagery(to_source(block), ground_resolution).reshape(
            yy.shape + (3,)
        )

    cell = config.cell_size
    grid_rows = (ys - y_axis[0]) / cell
    grid_cols = (xs - x_axis[0]) / cell
    rr, cc = np.meshgrid(grid_rows, grid_cols, indexing="ij")
    fine_height = ndimage.map_coordinates(heightfield, (rr, cc), order=1, mode="nearest")
    gradient_y, gradient_x = np.gradient(fine_height.astype(np.float64), step)
    relief = config.hillshade_relief
    normal = np.stack((-relief * gradient_x, -relief * gradient_y, np.ones_like(gradient_x)))
    normal /= np.linalg.norm(normal, axis=0)
    altitude, azimuth = np.radians(45.0), np.radians(315.0)
    light = np.array(
        (
            np.sin(azimuth) * np.cos(altitude),
            np.cos(azimuth) * np.cos(altitude),
            np.sin(altitude),
        )
    )
    shade = np.clip(np.einsum("k,kij->ij", light, normal) / np.sin(altitude), 0.7, 1.2)
    image = photo * shade[..., None]

    samples = points_xy.shape[0]
    outer = float(reference_widths.max()) + config.kerb_width
    distance, index, fraction, signed = _banded_nearest(xs, ys, points_xy, outer + 0.1)
    following = (index + 1) % samples
    left = (
        reference_widths[index, 0] * (1 - fraction) + reference_widths[following, 0] * fraction
    )
    right = (
        reference_widths[index, 1] * (1 - fraction) + reference_widths[following, 1] * fraction
    )
    beyond = np.where(
        np.isfinite(distance), np.abs(signed) - np.where(signed >= 0.0, left, right), np.inf
    )
    road = beyond <= 0.0
    kerb = (beyond > 0.0) & (beyond <= config.kerb_width)
    palette = {
        surface[0]: np.asarray(surface[5], dtype=np.float32) / 255.0 for surface in _SURFACES
    }
    image[road] = palette[ASPHALT] * shade[road][:, None]
    arc = config.reference_spacing * (index + fraction)
    white = kerb & (np.floor(arc / config.kerb_stripe_length) % 2 == 1)
    image[kerb & ~white] = palette[KERB]
    image[white] = np.asarray(_KERB_STRIPE_RGB, dtype=np.float32) / 255.0
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def build_circuit(
    table: np.ndarray,
    config: CenterlineImportConfig,
    terrain: TerrainSampler | None = None,
    land_cover: LandCoverSampler | None = None,
    imagery: ImagerySampler | None = None,
    texture_size: int = 4096,
) -> ImportedCircuit:
    """Scale, smooth, resample, and rasterize a closed centerline table.

    ``terrain`` supplies real elevation. The road follows a smoothed elevation
    profile sampled along the centerline and stays level across its width; its
    run-off blends over ``road_blend`` metres into the smoothed hillside.
    ``imagery`` (aerial photos) adds a viewer texture up to ``texture_size``
    pixels per side. ``land_cover`` replaces the default grass beyond the run-off with real
    land-cover surfaces; the road, kerbs, and run-off always come from the
    centerline.
    """

    xy = _periodic_smooth(table[:, :2] * config.scale, config.smoothing_samples)
    # Bundle widths are [left, right]; the TUMFTM columns are right then left.
    widths = _periodic_smooth(
        table[:, [3, 2]] * config.scale * config.width_scale, config.smoothing_samples
    )

    source_closed = np.vstack((xy, xy[:1]))
    source_s = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(source_closed, axis=0), axis=1)))
    )
    approximate_length = float(source_s[-1])
    samples = max(64, int(round(approximate_length / config.reference_spacing)))
    dense = _closed_catmull_rom(xy, samples * 4)
    points_xy = _closed_arc_length_resample(dense, samples)
    for _ in range(2):
        points_xy = _closed_arc_length_resample(points_xy, samples)

    # Map smoothed source widths onto the resampled line by nearest source
    # arc length, which stays aligned because the spline passes through xy.
    nearest = np.argmin(np.linalg.norm(points_xy[:, None, :] - xy[None, :, :], axis=2), axis=1)
    reference_widths = _closed_interp(
        source_s[:-1], approximate_length, widths, source_s[nearest]
    ).astype(np.float32)

    # Centre the map so world coordinates stay small and symmetric.
    centre = 0.5 * (points_xy.min(axis=0) + points_xy.max(axis=0))
    points_xy = points_xy - centre
    outer = float(reference_widths.max()) + config.kerb_width + config.runoff_width
    lower = points_xy.min(axis=0) - outer - config.margin
    upper = points_xy.max(axis=0) + outer + config.margin
    columns = int(np.ceil((upper[0] - lower[0]) / config.cell_size)) + 1
    rows = int(np.ceil((upper[1] - lower[1]) / config.cell_size)) + 1
    x_axis = lower[0] + config.cell_size * np.arange(columns)
    y_axis = lower[1] + config.cell_size * np.arange(rows)

    blend = config.road_blend if terrain is not None or config.banked else 0.0
    distance, index, fraction, signed = _banded_nearest(
        x_axis, y_axis, points_xy, outer + blend + 0.5
    )
    following = (index + 1) % samples
    left = (
        reference_widths[index, 0] * (1 - fraction) + reference_widths[following, 0] * fraction
    )
    right = (
        reference_widths[index, 1] * (1 - fraction) + reference_widths[following, 1] * fraction
    )
    edge = np.where(signed >= 0.0, left, right)
    beyond_edge = np.where(np.isfinite(distance), np.abs(signed) - edge, np.inf)
    labels = np.full((rows, columns), GRASS, dtype=np.uint8)
    labels[beyond_edge <= config.kerb_width + config.runoff_width] = RUNOFF
    kerb = beyond_edge <= config.kerb_width
    labels[kerb] = KERB
    labels[beyond_edge <= 0.0] = ASPHALT

    def to_source(scaled_xy: np.ndarray) -> np.ndarray:
        return (scaled_xy + centre) / config.scale

    grid_xy = np.stack(np.meshgrid(x_axis, y_axis), axis=-1).reshape(-1, 2)
    if land_cover is not None:
        cover = np.asarray(_LAND_COVER_SURFACES, dtype=np.uint8)[
            land_cover(to_source(grid_xy)).reshape(rows, columns)
        ]
        outside = labels == GRASS
        labels[outside] = cover[outside]

    road_z = np.zeros(samples)
    hill_z = np.zeros((rows, columns))
    if terrain is not None:
        from scipy import ndimage

        real_spacing = config.reference_spacing / config.scale
        road_real = _periodic_smooth(
            terrain(to_source(points_xy)), config.road_elevation_smoothing / real_spacing
        )
        baseline = float(road_real.min())
        vertical = config.scale * config.vertical_scale
        road_z = (road_real - baseline) * vertical
        hill_real = terrain(to_source(grid_xy)).reshape(rows, columns)
        hill_real = ndimage.gaussian_filter(
            hill_real,
            config.terrain_smoothing * config.scale / config.cell_size,
            mode="nearest",
        )
        hill_z = (hill_real - baseline) * vertical
    heightfield = hill_z.astype(np.float32)
    if terrain is not None or config.banked:
        road_cell = road_z[index] * (1 - fraction) + road_z[following] * fraction
        if config.banked:
            inner_angle, outer_angle, inside = _banking_profile(points_xy, config)
            side = inside[index]
            outward = -side * signed
            inner_width = np.where(side > 0, left, right)
            outer_width = np.where(side > 0, right, left)
            road_cell = road_cell + _bank_rise(
                outward,
                inner_width,
                outer_width,
                inner_angle[index] * (1 - fraction) + inner_angle[following] * fraction,
                outer_angle[index] * (1 - fraction) + outer_angle[following] * fraction,
            )
        platform = config.kerb_width + config.runoff_width
        weight = 1.0 - _smoothstep((beyond_edge - platform) / max(blend, 1e-9))
        weight[~np.isfinite(beyond_edge)] = 0.0
        heightfield = (weight * road_cell + (1.0 - weight) * hill_z).astype(np.float32)
    albedo = _terrain_albedo(heightfield, labels, config.cell_size, config)
    arc = config.reference_spacing * (index + fraction)
    white = kerb & (labels == KERB) & (np.floor(arc / config.kerb_stripe_length) % 2 == 1)
    albedo[white] = _KERB_STRIPE_RGB

    points = np.column_stack((points_xy, road_z)).astype(np.float32)
    browser_albedo = None
    if imagery is not None:
        browser_albedo = _photo_texture(
            imagery,
            to_source,
            points_xy,
            reference_widths,
            heightfield,
            x_axis,
            y_axis,
            config,
            texture_size,
        )
    return ImportedCircuit(
        bounds_xy=np.array([[x_axis[0], x_axis[-1]], [y_axis[0], y_axis[-1]]]),
        heightfield_m=heightfield,
        albedo_rgb=albedo,
        surface_labels=labels,
        reference_points=points,
        reference_widths=reference_widths,
        target_speeds=_speed_profile(points_xy, config),
        browser_albedo=browser_albedo,
    )


def _tags(circuit: ImportedCircuit, config: CenterlineImportConfig) -> list[str]:
    tags = ["imported", "real_world"]
    tags.append("elevation" if float(np.ptp(circuit.reference_points[:, 2])) > 0 else "flat")
    if config.banked:
        tags.append("banked")
    tags.extend(tag for tag in circuit.extra_tags if tag not in tags)
    return tags


def _render_manifest(
    circuit: ImportedCircuit,
    config: CenterlineImportConfig,
    *,
    hashes: dict[str, str] | None = None,
) -> str:
    def value(item: object) -> str:
        return json.dumps(item)

    gate_half_width = round(float(circuit.reference_widths.max()) + config.kerb_width + 0.1, 4)
    spawn_fraction = round(min(0.02, 1.0 / circuit.length), 6)
    (x_min, x_max), (y_min, y_max) = circuit.bounds_xy.tolist()
    z_min = float(circuit.heightfield_m.min())
    z_max = float(circuit.heightfield_m.max())
    lines = [
        "schema_version = 1",
        f"id = {value(config.track_id)}",
        'version = "1.0.0"',
        f"display_name = {value(config.display_name)}",
        f"description = {value(config.description)}",
        f"license = {value(config.license)}",
        f"tags = {value(_tags(circuit, config))}",
        "",
        "[coordinate]",
        'handedness = "right"',
        'up_axis = "+z"',
        'forward_axis = "+x"',
        'quaternion_order = "wxyz"',
        'grid_origin = "lower_left"',
        'row_axis = "+y"',
        'column_axis = "+x"',
        'length_unit = "m"',
        "",
        "[bounds]",
        f"x = [{x_min!r}, {x_max!r}]",
        f"y = [{y_min!r}, {y_max!r}]",
        f"z = [{z_min!r}, {z_max!r}]",
        "",
        "[grid]",
        f"shape = [{circuit.heightfield_m.shape[0]}, {circuit.heightfield_m.shape[1]}]",
        "",
        "[generator]",
        'kind = "assets"',
        f"browser_grid_stride = {config.browser_grid_stride}",
        "",
        "[assets]",
        'heightfield = "heightfield.npy"',
        'albedo = "albedo.npy"',
        'surface_labels = "surface_labels.npy"',
        'reference_line = "reference_line.npz"',
        "",
        "[start_gate]",
        'name = "start_finish"',
        "reference_fraction = 0.0",
        f"half_width = {gate_half_width!r}",
        "half_height = 1.0",
    ]
    for number in range(1, config.checkpoints + 1):
        fraction = round(number / (config.checkpoints + 1), 6)
        lines += [
            "",
            "[[checkpoints]]",
            f'name = "sector_{number}"',
            f"reference_fraction = {fraction!r}",
            f"half_width = {gate_half_width!r}",
            "half_height = 1.0",
        ]
    lines += [
        "",
        "[[spawns]]",
        'name = "grid"',
        f"reference_fraction = {spawn_fraction!r}",
        "clearance = 0.12",
    ]
    for surface_id, name, traction, rolling, off_track, color in circuit.surfaces:
        lines += [
            "",
            "[[surfaces]]",
            f"id = {surface_id}",
            f"name = {value(name)}",
            f"traction_scale = {traction!r}",
            f"rolling_resistance = {rolling!r}",
            f"off_track = {'true' if off_track else 'false'}",
            f"color_rgb = {list(color)}",
        ]
    if hashes is not None:
        lines += ["", "[browser]"]
        if "browser.terrain_glb" in hashes:
            lines.append('terrain_glb = "terrain.glb"')
        lines.append('albedo_texture = "albedo.png"')
        lines += ["", "[hashes]"]
        lines += [f"{value(name)} = {value(digest)}" for name, digest in sorted(hashes.items())]
    lines.append("")
    return "\n".join(lines)


def write_bundle(
    circuit: ImportedCircuit,
    config: CenterlineImportConfig,
    destination: str | Path,
    *,
    provenance: dict[str, object] | None = None,
    browser_mesh: bool = True,
) -> Path:
    """Write a new bundle directory and validate it with ``load_track()``.

    ``provenance`` is written to ``source.json`` for reproducibility; the loader
    ignores it.
    """

    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / "heightfield.npy", circuit.heightfield_m, allow_pickle=False)
    np.save(destination / "albedo.npy", circuit.albedo_rgb, allow_pickle=False)
    np.save(destination / "surface_labels.npy", circuit.surface_labels, allow_pickle=False)
    np.savez_compressed(
        destination / "reference_line.npz",
        points=circuit.reference_points,
        widths=circuit.reference_widths,
        target_speeds=circuit.target_speeds,
    )
    if provenance is not None:
        (destination / "source.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    manifest = destination / "manifest.toml"
    # The first load validates the arrays and produces the browser assets; the
    # final manifest then pins every file by hash.
    manifest.write_text(_render_manifest(circuit, config), encoding="utf-8")
    track = load_track(manifest)
    # Without a stored mesh, replay snapshots generate it from the heightfield.
    if browser_mesh:
        (destination / "terrain.glb").write_bytes(track.terrain_glb_bytes())
    if circuit.browser_albedo is None:
        (destination / "albedo.png").write_bytes(track.albedo_png_bytes())
    else:
        from PIL import Image

        Image.fromarray(np.flipud(circuit.browser_albedo)).save(destination / "albedo.png")
    hashes = {
        name: sha256((destination / filename).read_bytes()).hexdigest()
        for name, filename in (
            ("heightfield", "heightfield.npy"),
            ("albedo", "albedo.npy"),
            ("surface_labels", "surface_labels.npy"),
            ("reference_line", "reference_line.npz"),
            ("browser.terrain_glb", "terrain.glb"),
            ("browser.albedo_texture", "albedo.png"),
        )
        if (destination / filename).is_file()
    }
    manifest.write_text(_render_manifest(circuit, config, hashes=hashes), encoding="utf-8")
    load_track(manifest)
    return destination


def loop_table(loop_xy: np.ndarray, track_width: float, *, spacing: float = 5.0) -> np.ndarray:
    """A centerline table for a closed polyline with constant width.

    The loop is densified to ``spacing`` metres and rotated so the first row
    lies mid-way along its straightest section, a sensible start/finish line.
    """

    if track_width <= 0:
        raise ValueError("track_width must be positive")
    closed = np.vstack((loop_xy, loop_xy[:1]))
    dense = []
    for start, end in zip(closed[:-1], closed[1:], strict=True):
        count = max(1, int(np.ceil(np.linalg.norm(end - start) / spacing)))
        dense.append(
            start + np.linspace(0.0, 1.0, count, endpoint=False)[:, None] * (end - start)
        )
    xy = np.vstack(dense)
    forward = np.roll(xy, -1, axis=0) - xy
    incoming = np.roll(forward, 1, axis=0)
    cross = incoming[:, 0] * forward[:, 1] - incoming[:, 1] * forward[:, 0]
    turn = np.abs(np.arctan2(cross, np.sum(incoming * forward, axis=1)))
    straightest = int(np.argmin(_periodic_smooth(turn, xy.shape[0] / 30.0)))
    xy = np.roll(xy, -straightest, axis=0)
    half = np.full((xy.shape[0], 1), track_width / 2.0)
    return np.hstack((xy, half, half))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", nargs="?", help="centerline CSV path or URL")
    parser.add_argument("output", type=Path, help="new output bundle directory")
    parser.add_argument("--tumftm", metavar="NAME", help="TUMFTM racetrack-database track name")
    parser.add_argument(
        "--osm-centerline",
        action="store_true",
        help="use the longest closed OpenStreetMap raceway near --anchor as the centerline",
    )
    parser.add_argument(
        "--osm-name", help="only consider OpenStreetMap raceways with this name"
    )
    parser.add_argument(
        "--track-width", type=float, help="real track width in metres for --osm-centerline"
    )
    parser.add_argument(
        "--turn-banking",
        metavar="INNER,OUTER",
        default="0,0",
        help="corner bank angles in degrees at the inner and outer track edge",
    )
    parser.add_argument("--straight-banking", type=float, default=0.0, help="degrees")
    parser.add_argument(
        "--imagery",
        choices=("basemap-at", "wallonia", "usgs-naip"),
        help="open aerial orthophotos for a sharp viewer texture (requires --anchor)",
    )
    parser.add_argument(
        "--texture-size", type=int, default=4096, help="max viewer texture pixels per side"
    )
    parser.add_argument(
        "--no-browser-mesh",
        action="store_true",
        help="omit terrain.glb (replays regenerate it); keeps shared bundles small",
    )
    parser.add_argument(
        "--id", dest="track_id", help="track ID (default: output directory name)"
    )
    parser.add_argument("--display-name")
    parser.add_argument("--scale", type=float, default=0.1)
    parser.add_argument("--width-scale", type=float, default=1.0)
    parser.add_argument("--cell-size", type=float, default=0.15)
    parser.add_argument("--maximum-speed", type=float, default=5.0)
    parser.add_argument("--checkpoints", type=int, default=8)
    parser.add_argument(
        "--elevation",
        choices=("flat", "srtm"),
        default="flat",
        help="terrain source; srtm georeferences the line via OpenStreetMap",
    )
    parser.add_argument("--anchor", metavar="LAT,LON", help="approximate circuit location")
    parser.add_argument("--vertical-scale", type=float, default=1.0)
    parser.add_argument(
        "--land-cover",
        action="store_true",
        help="real land cover beyond the run-off (OpenStreetMap + ESA WorldCover)",
    )
    parser.add_argument(
        "--contour-interval", type=float, default=0.5, help="metres; 0 disables contours"
    )
    parser.add_argument(
        "--display-stride", type=int, default=2, help="browser mesh uses every Nth grid sample"
    )
    args = parser.parse_args(argv)
    if sum((args.source is not None, args.tumftm is not None, args.osm_centerline)) != 1:
        parser.error("provide exactly one of a source CSV, --tumftm NAME, or --osm-centerline")
    needs_anchor = (
        args.elevation == "srtm" or args.land_cover or args.osm_centerline or args.imagery
    )
    if needs_anchor and args.anchor is None:
        parser.error(
            "--elevation srtm, --land-cover, --osm-centerline, and --imagery require --anchor"
        )
    if args.osm_centerline and args.track_width is None:
        parser.error("--osm-centerline requires --track-width METRES")
    turn_banking = tuple(float(part) for part in args.turn_banking.split(","))
    if len(turn_banking) != 2:
        parser.error("--turn-banking takes INNER,OUTER degrees")

    if args.osm_centerline:
        from .georeference import LocalProjection, fetch_osm_centerline

        latitude, longitude = (float(part) for part in args.anchor.split(","))
        loop = fetch_osm_centerline(LocalProjection(latitude, longitude), name=args.osm_name)
        table = loop_table(loop, args.track_width)
        source = "OpenStreetMap highway=raceway" + (
            f" '{args.osm_name}'" if args.osm_name else ""
        )
    else:
        source = TUMFTM_URL.format(name=args.tumftm) if args.tumftm else args.source
        table = read_centerline_csv(source)
    terrain = land_cover = alignment = imagery = None
    provenance: dict[str, object] = {"centerline": str(source)}
    if args.anchor is not None:
        from .georeference import georeference_centerline

        latitude, longitude = (float(part) for part in args.anchor.split(","))
        georeferenced, real_cover = georeference_centerline(
            table[:, :2], latitude, longitude, already_local=args.osm_centerline
        )
        alignment = None if args.osm_centerline else georeferenced.alignment
        provenance["georeference"] = georeferenced.describe()
        if args.elevation == "srtm":
            terrain = georeferenced
        else:
            provenance["georeference"].pop("elevation_source")  # type: ignore[union-attr]
        if args.imagery:
            from .georeference import IMAGERY_PROVIDERS, AerialImagery

            imagery = AerialImagery(
                georeferenced.projection,
                georeferenced.alignment,
                IMAGERY_PROVIDERS[args.imagery],
            )
            provenance["imagery"] = imagery.describe()
        if args.land_cover:
            land_cover = real_cover
            provenance["land_cover_sources"] = [
                "OpenStreetMap area polygons, (c) OpenStreetMap contributors, ODbL",
                "ESA WorldCover 10 m 2021 v200, (c) ESA WorldCover project, CC BY 4.0; "
                "contains modified Copernicus Sentinel data (2021)",
            ]
    relief = "SRTM elevation" if terrain is not None else "flat"
    if land_cover is not None:
        relief += ", real land cover"
    if imagery is not None:
        relief += (
            f", aerial imagery: {imagery.provider.attribution} ({imagery.provider.license})"
        )
    if max(*turn_banking, args.straight_banking) > 0:
        relief += (
            f", banking {turn_banking[0]:g}-{turn_banking[1]:g} deg in turns"
            f" and {args.straight_banking:g} deg on straights"
        )
    track_id = args.track_id or args.output.name
    if args.tumftm:
        description = (
            f"{args.tumftm} centerline and widths from the TUMFTM racetrack-database, "
            f"scaled 1:{1 / args.scale:g} (widths x{args.width_scale:g}); {relief}."
        )
        license_name = "LGPL-3.0 (TUMFTM racetrack-database derived data)"
    elif args.osm_centerline:
        description = (
            f"Centerline from OpenStreetMap, {args.track_width:g} m wide, scaled "
            f"1:{1 / args.scale:g} (widths x{args.width_scale:g}); {relief}."
        )
        license_name = "ODbL (OpenStreetMap derived data)"
    else:
        description = f"Imported from {Path(str(source)).name}; {relief}."
        license_name = ""
    config = CenterlineImportConfig(
        track_id=track_id,
        display_name=args.display_name or track_id,
        description=description,
        license=license_name,
        scale=args.scale,
        width_scale=args.width_scale,
        cell_size=args.cell_size,
        maximum_speed=args.maximum_speed,
        checkpoints=args.checkpoints,
        vertical_scale=args.vertical_scale,
        contour_interval=args.contour_interval,
        browser_grid_stride=args.display_stride,
        turn_banking=turn_banking,  # type: ignore[arg-type]
        straight_banking=args.straight_banking,
    )
    circuit = build_circuit(
        table, config, terrain, land_cover, imagery=imagery, texture_size=args.texture_size
    )
    if imagery is not None:
        provenance["imagery"] = imagery.describe()
    destination = write_bundle(
        circuit,
        config,
        args.output,
        provenance=provenance,
        browser_mesh=not args.no_browser_mesh,
    )
    rows, columns = circuit.heightfield_m.shape
    road = circuit.reference_points
    closed = np.vstack((road, road[:1]))
    step = np.diff(closed, axis=0)
    grade = np.abs(step[:, 2]) / np.maximum(np.linalg.norm(step[:, :2], axis=1), 1e-9)
    print(
        f"{destination}\n  length {circuit.length:.1f} m, grid {rows}x{columns}, "
        f"{road.shape[0]} reference samples, "
        f"speed {circuit.target_speeds.min():.2f}-{circuit.target_speeds.max():.2f} m/s\n"
        f"  road elevation span {np.ptp(road[:, 2]):.2f} m, max grade {100 * grade.max():.1f}%"
    )
    if alignment is not None:
        print(
            f"  alignment: rotation {alignment.rotation_degrees:.2f} deg, residual median "
            f"{alignment.median_residual_m:.2f} m / p95 {alignment.p95_residual_m:.2f} m, "
            f"inliers {100 * alignment.inlier_fraction:.1f}%"
        )


if __name__ == "__main__":  # pragma: no cover - exercised as a CLI
    main()

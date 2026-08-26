"""Deterministic, cache-free generators used by the packaged track manifests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model import TrackBounds


@dataclass(frozen=True, slots=True)
class GeneratedData:
    heightfield_m: np.ndarray
    albedo_rgb: np.ndarray
    surface_labels: np.ndarray
    reference_points: np.ndarray
    reference_widths: np.ndarray
    target_speeds: np.ndarray


def _grid(bounds: TrackBounds, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    y = np.linspace(bounds.y_min, bounds.y_max, shape[0], dtype=np.float32)
    x = np.linspace(bounds.x_min, bounds.x_max, shape[1], dtype=np.float32)
    return np.meshgrid(x, y)


def _sample_height(heightfield: np.ndarray, bounds: TrackBounds, xy: np.ndarray) -> np.ndarray:
    rows, columns = heightfield.shape
    column = (xy[:, 0] - bounds.x_min) * (columns - 1) / (bounds.x_max - bounds.x_min)
    row = (xy[:, 1] - bounds.y_min) * (rows - 1) / (bounds.y_max - bounds.y_min)
    column = np.clip(column, 0, columns - 1)
    row = np.clip(row, 0, rows - 1)
    c0 = np.floor(column).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    c1 = np.minimum(c0 + 1, columns - 1)
    r1 = np.minimum(r0 + 1, rows - 1)
    wc = column - c0
    wr = row - r0
    return (
        heightfield[r0, c0] * (1 - wr) * (1 - wc)
        + heightfield[r1, c0] * wr * (1 - wc)
        + heightfield[r0, c1] * (1 - wr) * wc
        + heightfield[r1, c1] * wr * wc
    )


def _polyline_distance(
    x: np.ndarray, y: np.ndarray, reference_xy: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance, nearest segment, and signed lateral displacement."""

    flat_points = np.stack((x.ravel(), y.ravel()), axis=1)
    best_squared = np.full(flat_points.shape[0], np.inf, dtype=np.float64)
    best_index = np.zeros(flat_points.shape[0], dtype=np.int32)
    best_signed = np.zeros(flat_points.shape[0], dtype=np.float64)
    for index in range(reference_xy.shape[0]):
        start = reference_xy[index].astype(np.float64)
        segment = reference_xy[(index + 1) % reference_xy.shape[0]].astype(np.float64) - start
        squared_length = float(np.dot(segment, segment))
        fraction = np.clip(
            np.einsum("ij,j->i", flat_points - start, segment) / squared_length,
            0.0,
            1.0,
        )
        residual = flat_points - (start + fraction[:, None] * segment)
        squared = np.einsum("ij,ij->i", residual, residual)
        update = squared < best_squared
        tangent = segment / np.sqrt(squared_length)
        signed = residual[:, 0] * -tangent[1] + residual[:, 1] * tangent[0]
        best_squared[update] = squared[update]
        best_index[update] = index
        best_signed[update] = signed[update]
    shape = x.shape
    return (
        np.sqrt(best_squared).reshape(shape),
        best_index.reshape(shape),
        best_signed.reshape(shape),
    )


def _surface_and_albedo(
    heightfield: np.ndarray,
    distance: np.ndarray,
    *,
    road_half_width: float,
    shoulder_width: float,
    road_surface_id: int,
    shoulder_surface_id: int,
    outside_surface_id: int,
    colors: Sequence[tuple[int, int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.full(heightfield.shape, outside_surface_id, dtype=np.uint8)
    labels[distance <= road_half_width + shoulder_width] = shoulder_surface_id
    labels[distance <= road_half_width] = road_surface_id
    palette = np.asarray(colors, dtype=np.float32)
    albedo = palette[labels]
    # Subtle deterministic relief shading makes the generated texture useful in
    # the browser without changing surface identity.
    gradient_y, gradient_x = np.gradient(heightfield.astype(np.float64))
    shade = np.clip(1.0 - 0.30 * gradient_x - 0.22 * gradient_y, 0.72, 1.18)
    albedo = np.clip(albedo * shade[..., None], 0, 255).astype(np.uint8)
    return labels, albedo


def _reference_fields(
    xy: np.ndarray,
    heightfield: np.ndarray,
    bounds: TrackBounds,
    reference_config: Mapping[str, Any],
    *,
    varying_speed: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = _sample_height(heightfield, bounds, xy)
    points = np.column_stack((xy, z)).astype(np.float32)
    widths_value = reference_config.get("half_width", 1.4)
    if isinstance(widths_value, (int, float)):
        widths = np.full((xy.shape[0], 2), float(widths_value), dtype=np.float32)
    else:
        widths_array = np.asarray(widths_value, dtype=np.float32)
        if widths_array.shape != (2,):
            raise ValueError("reference.half_width must be a scalar or [left, right]")
        widths = np.broadcast_to(widths_array, (xy.shape[0], 2)).copy()
    speed = float(reference_config.get("target_speed", 6.0))
    if varying_speed is None:
        target_speeds = np.full(xy.shape[0], speed, dtype=np.float32)
    else:
        target_speeds = np.asarray(speed * varying_speed, dtype=np.float32)
    return points, widths, target_speeds


def _flat_oval(
    config: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    bounds: TrackBounds,
    shape: tuple[int, int],
    colors: Sequence[tuple[int, int, int]],
) -> GeneratedData:
    samples = int(reference_config.get("samples", 256))
    radii = np.asarray(config.get("radii", (8.0, 4.0)), dtype=np.float64)
    if radii.shape != (2,) or np.any(radii <= 0):
        raise ValueError("generator.radii must contain two positive values")
    angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    xy = np.column_stack((radii[0] * np.cos(angle), radii[1] * np.sin(angle)))
    heightfield = np.zeros(shape, dtype=np.float32)
    x, y = _grid(bounds, shape)
    distance, _, _ = _polyline_distance(x, y, xy)
    labels, albedo = _surface_and_albedo(
        heightfield,
        distance,
        road_half_width=float(reference_config.get("half_width", 1.4)),
        shoulder_width=float(config.get("shoulder_width", 0.75)),
        road_surface_id=int(config.get("road_surface_id", 0)),
        shoulder_surface_id=int(config.get("shoulder_surface_id", 2)),
        outside_surface_id=int(config.get("outside_surface_id", 3)),
        colors=colors,
    )
    points, widths, speeds = _reference_fields(xy, heightfield, bounds, reference_config)
    return GeneratedData(heightfield, albedo, labels, points, widths, speeds)


def _fill_missing_heights(heightfield: np.ndarray) -> np.ndarray:
    """Fill holes by deterministic four-neighbour propagation."""

    result = np.asarray(heightfield, dtype=np.float64).copy()
    missing = ~np.isfinite(result)
    while missing.any():
        total = np.zeros_like(result)
        count = np.zeros(result.shape, dtype=np.uint8)
        valid = ~missing
        total[1:, :] += np.where(valid[:-1, :], result[:-1, :], 0.0)
        count[1:, :] += valid[:-1, :]
        total[:-1, :] += np.where(valid[1:, :], result[1:, :], 0.0)
        count[:-1, :] += valid[1:, :]
        total[:, 1:] += np.where(valid[:, :-1], result[:, :-1], 0.0)
        count[:, 1:] += valid[:, :-1]
        total[:, :-1] += np.where(valid[:, 1:], result[:, 1:], 0.0)
        count[:, :-1] += valid[:, 1:]
        fillable = missing & (count > 0)
        if not fillable.any():
            raise ValueError("legacy heightfield contains an unfillable missing region")
        result[fillable] = total[fillable] / count[fillable]
        missing = ~np.isfinite(result)
    return result.astype(np.float32)


def _closed_catmull_rom(
    waypoints: np.ndarray,
    samples: int,
) -> np.ndarray:
    """Smooth and arc-length-resample a closed, explicitly authored route."""

    points = np.asarray(waypoints, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 4 or points.shape[1] != 2:
        raise ValueError(
            "generator.reference_grid_waypoints must contain at least four [row, column] pairs"
        )
    if samples < 8:
        raise ValueError("reference.samples must be at least eight")
    subdivisions = max(16, int(np.ceil(samples / points.shape[0])) * 4)
    dense: list[np.ndarray] = []
    for index in range(points.shape[0]):
        p0 = points[(index - 1) % points.shape[0]]
        p1 = points[index]
        p2 = points[(index + 1) % points.shape[0]]
        p3 = points[(index + 2) % points.shape[0]]
        for fraction in np.linspace(0.0, 1.0, subdivisions, endpoint=False):
            squared = fraction * fraction
            cubed = squared * fraction
            dense.append(
                0.5
                * (
                    2.0 * p1
                    + (-p0 + p2) * fraction
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * squared
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * cubed
                )
            )
    curve = np.asarray(dense, dtype=np.float64)
    closed = np.vstack((curve, curve[0]))
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(segment_lengths <= 1e-9):
        raise ValueError("generator.reference_grid_waypoints create a degenerate curve")
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    targets = np.linspace(0.0, cumulative[-1], samples, endpoint=False)
    indices = np.searchsorted(cumulative, targets, side="right") - 1
    fractions = (targets - cumulative[indices]) / segment_lengths[indices]
    return closed[indices] + fractions[:, None] * (closed[indices + 1] - closed[indices])


def _curvature_speed_scale(xy: np.ndarray) -> np.ndarray:
    """Reduce target speed at tight turns without assigning a map-specific profile."""

    incoming = xy - np.roll(xy, 1, axis=0)
    outgoing = np.roll(xy, -1, axis=0) - xy
    incoming /= np.maximum(np.linalg.norm(incoming, axis=1, keepdims=True), 1e-9)
    outgoing /= np.maximum(np.linalg.norm(outgoing, axis=1, keepdims=True), 1e-9)
    turn = np.arccos(np.clip(np.sum(incoming * outgoing, axis=1), -1.0, 1.0))
    # Smooth over a short fixed window so isolated spline samples do not create
    # abrupt target-speed changes.
    turn = sum(np.roll(turn, offset) for offset in range(-3, 4)) / 7.0
    return np.clip(1.0 - 5.0 * turn, 0.58, 1.0)


def _periodic_profile_resample(values: np.ndarray, samples: int) -> np.ndarray:
    """Resample a closed profile at uniform normalized arc-length positions."""

    profile = np.asarray(values, dtype=np.float64)
    if profile.ndim != 1 or profile.shape[0] < 2:
        raise ValueError("closed reference profile must contain at least two samples")
    if samples < 2:
        raise ValueError("closed reference profile target must contain at least two samples")
    source_s = np.linspace(0.0, 1.0, profile.shape[0], endpoint=False)
    target_s = np.linspace(0.0, 1.0, samples, endpoint=False)
    return np.interp(
        target_s,
        np.append(source_s, 1.0),
        np.append(profile, profile[0]),
    )


def _binary_dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    result = np.asarray(mask, dtype=np.bool_).copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.logical_or.reduce(
            tuple(
                padded[row : row + result.shape[0], column : column + result.shape[1]]
                for row in range(3)
                for column in range(3)
            )
        )
    return result


def _legacy_albedo(
    config: Mapping[str, Any],
    shape: tuple[int, int],
    bundle_dir: Path,
    allowed_root: Path,
) -> np.ndarray | None:
    source_value = config.get("albedo_source")
    if source_value is None:
        return None
    source = (bundle_dir / str(source_value)).resolve()
    try:
        source.relative_to(allowed_root.resolve())
    except ValueError as error:
        raise ValueError("legacy albedo source escapes its allowed package root") from error
    try:
        from PIL import Image
    except ImportError as error:  # pragma: no cover - Pillow is a core dependency
        raise ImportError("legacy albedo loading requires Pillow") from error
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        if rgb.size != (shape[1], shape[0]):
            rgb = rgb.resize((shape[1], shape[0]), Image.Resampling.LANCZOS)
        # The legacy image was authored directly from the raw scan array, so
        # image row zero and heightfield row zero intentionally correspond.
        return np.asarray(rgb, dtype=np.uint8).copy()


def _legacy_terrain(
    config: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    bounds: TrackBounds,
    colors: Sequence[tuple[int, int, int]],
    bundle_dir: Path,
    allowed_root: Path,
) -> GeneratedData:
    source_value = str(config.get("source", ""))
    if not source_value:
        raise ValueError("legacy_heightfield generator requires source")
    source = (bundle_dir / source_value).resolve()
    try:
        source.relative_to(allowed_root.resolve())
    except ValueError as error:
        raise ValueError(
            "legacy heightfield source escapes its allowed package root"
        ) from error
    raw = np.load(source, allow_pickle=False)
    if raw.ndim == 3 and raw.shape[-1] >= 3:
        raw = raw[..., 2]
    if raw.ndim != 2:
        raise ValueError("legacy heightfield must be 2D or have xyz in its final axis")
    heightfield = _fill_missing_heights(raw)
    samples = int(reference_config.get("samples", 256))
    grid_waypoints = config.get("reference_grid_waypoints")
    if grid_waypoints is None:
        radii = np.asarray(config.get("radii", (8.2, 6.5)), dtype=np.float64)
        angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        xy = np.column_stack((radii[0] * np.cos(angle), radii[1] * np.sin(angle)))
        varying_speed = 0.88 + 0.12 * np.cos(2.0 * angle) ** 2
    else:
        waypoints = np.asarray(grid_waypoints, dtype=np.float64)
        if (
            waypoints.ndim != 2
            or waypoints.shape[1] != 2
            or np.any(waypoints < 0)
            or np.any(waypoints[:, 0] > heightfield.shape[0] - 1)
            or np.any(waypoints[:, 1] > heightfield.shape[1] - 1)
        ):
            raise ValueError(
                "generator.reference_grid_waypoints must stay inside [row, column] grid bounds"
            )
        waypoints_xy = np.column_stack(
            (
                bounds.x_min
                + waypoints[:, 1] * (bounds.x_max - bounds.x_min) / (heightfield.shape[1] - 1),
                bounds.y_min
                + waypoints[:, 0] * (bounds.y_max - bounds.y_min) / (heightfield.shape[0] - 1),
            )
        )
        xy = _closed_catmull_rom(waypoints_xy, samples)
        profile_samples = int(reference_config.get("target_speed_profile_samples", samples))
        if profile_samples < 8:
            raise ValueError("reference.target_speed_profile_samples must be at least eight")
        profile_xy = _closed_catmull_rom(waypoints_xy, profile_samples)
        varying_speed = _periodic_profile_resample(_curvature_speed_scale(profile_xy), samples)
    x, y = _grid(bounds, heightfield.shape)
    distance, _, _ = _polyline_distance(x, y, xy)
    road_surface_id = int(config.get("road_surface_id", 1))
    shoulder_surface_id = int(config.get("shoulder_surface_id", 2))
    outside_surface_id = int(config.get("outside_surface_id", 3))
    surface_height_fraction = config.get("surface_height_fraction")
    if surface_height_fraction is None:
        labels, generated_albedo = _surface_and_albedo(
            heightfield,
            distance,
            road_half_width=float(reference_config.get("half_width", 1.5)),
            shoulder_width=float(config.get("shoulder_width", 0.9)),
            road_surface_id=road_surface_id,
            shoulder_surface_id=shoulder_surface_id,
            outside_surface_id=outside_surface_id,
            colors=colors,
        )
    else:
        elevation = float(np.ptp(heightfield))
        if elevation <= 1e-9:
            raise ValueError("legacy heightfield must have relief for surface classification")
        normalized = (heightfield - float(heightfield.min())) / elevation
        road = normalized > float(surface_height_fraction)
        cell_size = min(
            (bounds.x_max - bounds.x_min) / (heightfield.shape[1] - 1),
            (bounds.y_max - bounds.y_min) / (heightfield.shape[0] - 1),
        )
        shoulder_pixels = max(
            1,
            int(np.ceil(float(config.get("shoulder_width", 0.9)) / cell_size)),
        )
        shoulder = _binary_dilate(road, shoulder_pixels)
        labels = np.full(heightfield.shape, outside_surface_id, dtype=np.uint8)
        labels[shoulder] = shoulder_surface_id
        labels[road] = road_surface_id
        palette = np.asarray(colors, dtype=np.float32)
        generated_albedo = palette[labels].astype(np.uint8)
    albedo = _legacy_albedo(config, heightfield.shape, bundle_dir, allowed_root)
    if albedo is None:
        albedo = generated_albedo
    points, widths, speeds = _reference_fields(
        xy,
        heightfield,
        bounds,
        reference_config,
        varying_speed=varying_speed,
    )
    return GeneratedData(heightfield, albedo, labels, points, widths, speeds)


def _offroad_loop(
    config: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    bounds: TrackBounds,
    shape: tuple[int, int],
    colors: Sequence[tuple[int, int, int]],
) -> GeneratedData:
    samples = int(reference_config.get("samples", 320))
    angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    xy = np.column_stack(
        (
            9.0 * np.cos(angle) + 1.25 * np.cos(3.0 * angle),
            6.2 * np.sin(angle) + 0.75 * np.sin(2.0 * angle),
        )
    )
    x, y = _grid(bounds, shape)
    distance, nearest, signed = _polyline_distance(x, y, xy)
    seed = int(config.get("seed", 7401))
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, size=4)
    heightfield = (
        0.55
        + 0.42 * np.sin(0.20 * x + phases[0]) * np.cos(0.17 * y + phases[1])
        + 0.22 * np.sin(0.38 * x - 0.13 * y + phases[2])
        + 0.12 * np.cos(0.55 * y + phases[3])
    )
    half_width = float(reference_config.get("half_width", 1.55))
    nearest_angle = angle[nearest]
    banking = np.deg2rad(float(config.get("bank_degrees", 8.0))) * np.sin(2.0 * nearest_angle)
    track_influence = np.exp(-((distance / (half_width * 1.8)) ** 2))
    heightfield += np.tan(banking) * signed * track_influence
    roughness = float(config.get("roughness", 0.06))
    heightfield += (
        roughness
        * (np.sin(2.1 * x + 1.3 * y) + 0.5 * np.cos(3.7 * x - 0.8 * y))
        * np.clip(distance / (half_width + 0.01), 0.2, 1.0)
    )
    heightfield = heightfield.astype(np.float32)
    labels, albedo = _surface_and_albedo(
        heightfield,
        distance,
        road_half_width=half_width,
        shoulder_width=float(config.get("shoulder_width", 1.0)),
        road_surface_id=int(config.get("road_surface_id", 1)),
        shoulder_surface_id=int(config.get("shoulder_surface_id", 2)),
        outside_surface_id=int(config.get("outside_surface_id", 3)),
        colors=colors,
    )
    varying_speed = 0.78 + 0.18 * (0.5 + 0.5 * np.cos(3.0 * angle))
    points, widths, speeds = _reference_fields(
        xy,
        heightfield,
        bounds,
        reference_config,
        varying_speed=varying_speed,
    )
    return GeneratedData(heightfield, albedo, labels, points, widths, speeds)


def generate(
    generator_config: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    bounds: TrackBounds,
    shape: tuple[int, int],
    colors: Sequence[tuple[int, int, int]],
    *,
    bundle_dir: Path,
    allowed_root: Path,
) -> GeneratedData:
    """Dispatch a deterministic generator declared by a bundle manifest."""

    kind = str(generator_config.get("kind", ""))
    if kind == "flat_oval":
        return _flat_oval(generator_config, reference_config, bounds, shape, colors)
    if kind == "legacy_heightfield":
        return _legacy_terrain(
            generator_config,
            reference_config,
            bounds,
            colors,
            bundle_dir,
            allowed_root,
        )
    if kind == "offroad_loop":
        return _offroad_loop(generator_config, reference_config, bounds, shape, colors)
    raise ValueError(f"unknown procedural track generator {kind!r}")

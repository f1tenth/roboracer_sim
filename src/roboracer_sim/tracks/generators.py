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
    return labels, _albedo_from_labels(heightfield, labels, colors)


def _albedo_from_labels(
    heightfield: np.ndarray,
    labels: np.ndarray,
    colors: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """Color categorical surfaces with deterministic relief shading."""

    palette = np.asarray(colors, dtype=np.float32)
    albedo = palette[labels]
    # Subtle deterministic relief shading makes the generated texture useful in
    # the browser without changing surface identity.
    gradient_y, gradient_x = np.gradient(heightfield.astype(np.float64))
    shade = np.clip(1.0 - 0.30 * gradient_x - 0.22 * gradient_y, 0.72, 1.18)
    return np.clip(albedo * shade[..., None], 0, 255).astype(np.uint8)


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


def _closed_arc_length_resample(points: np.ndarray, samples: int) -> np.ndarray:
    """Resample a dense closed curve at uniform physical distances."""

    curve = np.asarray(points, dtype=np.float64)
    if curve.ndim != 2 or curve.shape[0] < 4 or curve.shape[1] not in {2, 3}:
        raise ValueError("closed curve must contain at least four 2-D or 3-D points")
    if samples < 8:
        raise ValueError("reference.samples must be at least eight")
    closed = np.vstack((curve, curve[0]))
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    if np.any(segment_lengths <= 1e-9):
        raise ValueError("closed curve contains a degenerate segment")
    cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    targets = np.linspace(0.0, cumulative[-1], samples, endpoint=False)
    indices = np.searchsorted(cumulative, targets, side="right") - 1
    fractions = (targets - cumulative[indices]) / segment_lengths[indices]
    return closed[indices] + fractions[:, None] * (closed[indices + 1] - closed[indices])


def _circular_gaussian(phase: np.ndarray, center: float, width: float) -> np.ndarray:
    """Periodic Gaussian profile over normalized closed-loop phase."""

    delta = np.abs(np.asarray(phase, dtype=np.float64) - float(center))
    delta = np.minimum(delta, 1.0 - delta)
    return np.exp(-0.5 * (delta / float(width)) ** 2)


def _periodic_cosine_profile(
    phase: np.ndarray,
    knot_phase: Sequence[float],
    knot_values: Sequence[float],
) -> np.ndarray:
    """Interpolate a closed scalar profile with zero-slope knot transitions."""

    knots = np.asarray(knot_phase, dtype=np.float64)
    values = np.asarray(knot_values, dtype=np.float64)
    if (
        knots.ndim != 1
        or values.shape != knots.shape
        or knots.size < 3
        or knots[0] != 0.0
        or knots[-1] != 1.0
        or np.any(np.diff(knots) <= 0.0)
        or not np.isclose(values[0], values[-1])
    ):
        raise ValueError(
            "periodic cosine profile requires increasing [0, ..., 1] knots "
            "with matching endpoint values"
        )
    query = np.mod(np.asarray(phase, dtype=np.float64), 1.0)
    indices = np.searchsorted(knots, query, side="right") - 1
    indices = np.clip(indices, 0, knots.size - 2)
    fraction = (query - knots[indices]) / (knots[indices + 1] - knots[indices])
    blend = 0.5 - 0.5 * np.cos(np.pi * fraction)
    return values[indices] + blend * (values[indices + 1] - values[indices])


def _rock_garden_safe_lateral(phase: np.ndarray) -> np.ndarray:
    """Known connected avoidance line used to validate the generated course."""

    phase = np.asarray(phase, dtype=np.float64)
    rock_zone = _circular_gaussian(phase, 0.15, 0.065)
    slalom_zone = _circular_gaussian(phase, 0.875, 0.050)
    rock_weave = 0.38 * np.sin(2.0 * np.pi * (phase - 0.08) / 0.14)
    slalom_weave = 0.42 * np.sin(5.0 * np.pi * (phase - 0.835) / 0.10)
    return rock_zone * rock_weave + slalom_zone * slalom_weave


def _rock_garden_v2_safe_lateral(phase: np.ndarray) -> np.ndarray:
    """Connected vehicle-width avoidance line through the v2 boulders.

    The taller v2 rocks exceed the vehicle's tire diameter, so they are line-
    choice obstacles rather than compulsory square-edge steps. This authored
    line is used both when placing rocks and by geometry acceptance tests.
    """

    phase = np.mod(np.asarray(phase, dtype=np.float64), 1.0)

    def compact_s_curve(start: float, end: float, scale: float) -> np.ndarray:
        unit = (phase - start) / (end - start)
        active = (unit >= 0.0) & (unit <= 1.0)
        clipped = np.clip(unit, 0.0, 1.0)
        # One S-cycle with zero value, slope, and curvature at both joins.
        value = scale * np.sin(2.0 * np.pi * clipped) * np.sin(np.pi * clipped) ** 2
        return np.where(active, value, 0.0)

    # Both sectors span roughly nine metres. The resulting 0.36 m maximum
    # offset has a sampled turning radius above the vehicle's 1.5 m limit.
    return compact_s_curve(0.075, 0.225, 0.55) + compact_s_curve(0.80, 0.95, 0.55)


def _periodic_cubic_profile(
    phase: np.ndarray,
    knot_phase: Sequence[float],
    knot_values: Sequence[float],
) -> np.ndarray:
    """Interpolate a closed profile without forcing a plateau at every knot."""

    knots = np.asarray(knot_phase, dtype=np.float64)
    values = np.asarray(knot_values, dtype=np.float64)
    if (
        knots.ndim != 1
        or values.shape != knots.shape
        or knots.size < 4
        or knots[0] != 0.0
        or knots[-1] != 1.0
        or np.any(np.diff(knots) <= 0.0)
        or not np.isclose(values[0], values[-1])
    ):
        raise ValueError(
            "periodic cubic profile requires increasing [0, ..., 1] knots "
            "with matching endpoint values"
        )

    unique_knots = knots[:-1]
    unique_values = values[:-1]
    count = len(unique_knots)
    slopes = np.empty(count, dtype=np.float64)
    for index in range(count):
        previous = (index - 1) % count
        following = (index + 1) % count
        previous_phase = unique_knots[previous]
        following_phase = unique_knots[following]
        if previous >= index:
            previous_phase -= 1.0
        if following <= index:
            following_phase += 1.0
        slopes[index] = (unique_values[following] - unique_values[previous]) / (
            following_phase - previous_phase
        )

    query = np.mod(np.asarray(phase, dtype=np.float64), 1.0)
    indices = np.searchsorted(knots, query, side="right") - 1
    indices = np.clip(indices, 0, count - 1)
    following = (indices + 1) % count
    segment_end = np.where(following == 0, 1.0, unique_knots[following])
    duration = segment_end - unique_knots[indices]
    fraction = (query - unique_knots[indices]) / duration
    squared = fraction * fraction
    cubed = squared * fraction
    return (
        (2.0 * cubed - 3.0 * squared + 1.0) * unique_values[indices]
        + (cubed - 2.0 * squared + fraction) * duration * slopes[indices]
        + (-2.0 * cubed + 3.0 * squared) * unique_values[following]
        + (cubed - squared) * duration * slopes[following]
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


def _rock_garden(
    config: Mapping[str, Any],
    reference_config: Mapping[str, Any],
    bounds: TrackBounds,
    shape: tuple[int, int],
    colors: Sequence[tuple[int, int, int]],
) -> GeneratedData:
    """Generate a technical, non-oval rock-garden course.

    Every obstacle is part of the shared heightfield.  Smooth, broad profiles
    preserve MJX/Warp collision parity while remaining resolvable by the
    downward-facing depth camera and the browser terrain mesh.
    """

    samples = int(reference_config.get("samples", 512))
    variant = str(config.get("variant", "v1"))
    if variant not in {"v1", "v2"}:
        raise ValueError("rock_garden variant must be 'v1' or 'v2'")
    is_v2 = variant == "v2"
    if samples < 128:
        raise ValueError("rock_garden requires at least 128 reference samples")
    half_width = float(reference_config.get("half_width", 1.2))
    shoulder_width = float(config.get("shoulder_width", 0.7))
    if half_width <= 0.8:
        raise ValueError("rock_garden reference.half_width must exceed 0.8 m")
    if shoulder_width <= 0.0:
        raise ValueError("rock_garden shoulder_width must be positive")

    # A three-lobed kidney curve creates real steering reversals rather than an
    # oval with varying radius. ``start_parameter_fraction`` is a normalized
    # analytic phase: 0.125 corresponds to pi/4, the nearest clear low-curvature
    # sector. Clockwise traversal places the broad right hairpin at progress
    # 0.50--0.64, matching the authored off-camber sector.
    start_fraction = float(config.get("start_parameter_fraction", 0.125)) % 1.0
    direction = int(config.get("direction", -1))
    if direction not in {-1, 1}:
        raise ValueError("rock_garden direction must be -1 or 1")
    start_parameter = 2.0 * np.pi * start_fraction
    dense_count = max(4096, samples * 8)
    angle = (
        start_parameter
        + direction
        * np.linspace(0.0, 2.0 * np.pi, dense_count, endpoint=False, dtype=np.float64)
    ) % (2.0 * np.pi)
    dense_xy = np.column_stack(
        (
            (9.0 + 2.5 * np.cos(3.0 * angle)) * np.cos(angle) - 1.8,
            (7.0 + 2.0 * np.cos(3.0 * angle)) * np.sin(angle),
        )
    )
    xy = _closed_arc_length_resample(dense_xy, samples)
    if (
        np.any(xy[:, 0] <= bounds.x_min + half_width + shoulder_width)
        or np.any(xy[:, 0] >= bounds.x_max - half_width - shoulder_width)
        or np.any(xy[:, 1] <= bounds.y_min + half_width + shoulder_width)
        or np.any(xy[:, 1] >= bounds.y_max - half_width - shoulder_width)
    ):
        raise ValueError("rock_garden route and shoulder must stay inside XY bounds")

    closed_xy = np.vstack((xy, xy[0]))
    segment_lengths = np.linalg.norm(np.diff(closed_xy, axis=0), axis=1)
    total_length = float(np.sum(segment_lengths))
    route_tangents = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
    route_tangents /= np.maximum(np.linalg.norm(route_tangents, axis=1, keepdims=True), 1e-9)
    route_laterals = np.column_stack((-route_tangents[:, 1], route_tangents[:, 0]))

    x, y = _grid(bounds, shape)
    distance, nearest, signed = _polyline_distance(x, y, xy)
    if is_v2:
        # Continuous along-track coordinates avoid transverse steps at the
        # v2 grid's roughly 19 cm mean sampling resolution.
        segment_start = xy[nearest]
        segment_end = xy[(nearest + 1) % samples]
        segment = segment_end - segment_start
        segment_squared = np.sum(segment * segment, axis=-1)
        fraction = np.clip(
            (
                (x - segment_start[..., 0]) * segment[..., 0]
                + (y - segment_start[..., 1]) * segment[..., 1]
            )
            / np.maximum(segment_squared, 1e-12),
            0.0,
            1.0,
        )
        segment_cumulative = np.concatenate(([0.0], np.cumsum(segment_lengths[:-1])))
        along_s = segment_cumulative[nearest] + fraction * np.sqrt(segment_squared)
        route_phase = np.mod(along_s / total_length, 1.0)
    else:
        route_phase = nearest.astype(np.float64) / samples
        along_s = route_phase * total_length
    road_influence = np.exp(-((distance / max(half_width + shoulder_width + 0.2, 1e-6)) ** 6))

    def gaussian(
        center_x: float,
        center_y: float,
        scale_x: float,
        scale_y: float,
    ) -> np.ndarray:
        return np.exp(
            -0.5 * (((x - center_x) / scale_x) ** 2 + ((y - center_y) / scale_y) ** 2)
        )

    # Broad ridges and basins create repeated climbing and descending sectors.
    macro_scale = float(config.get("macro_relief_scale", 1.7))
    heightfield = (
        0.15 * np.sin(0.35 * x + 0.20 * y)
        + 0.12 * np.cos(0.28 * y - 0.10 * x)
        + macro_scale
        * (
            1.05 * gaussian(-5.0, 4.0, 4.5, 3.2)
            - 0.70 * gaussian(5.0, -2.0, 3.8, 3.0)
            + 0.80 * gaussian(-5.0, -6.0, 3.8, 2.8)
        )
    )
    # Keep the drivable ribbon on a smooth, explicit elevation profile while
    # retaining the broader ridges and basins away from the course. The minimum
    # at phase 0.34 starts the loose-gravel climb; its broad sinusoid provides
    # more than 1.8 m of centerline relief without exceeding racing-safe grades.
    profile_interpolator = _periodic_cubic_profile if is_v2 else _periodic_cosine_profile
    route_height = profile_interpolator(
        route_phase,
        config.get(
            "route_elevation_phase",
            (0.0, 0.08, 0.22, 0.34, 0.50, 0.62, 0.80, 0.94, 1.0),
        ),
        config.get(
            "route_elevation_m",
            (0.60, 0.45, -0.50, -0.80, 0.20, 1.10, -0.15, 0.45, 0.60),
        ),
    )
    heightfield += road_influence * (route_height - heightfield)
    # V2's public Frenet reference follows the nominal macro ribbon. Obstacle-
    # scale relief remains entirely physical and visible to the depth policy,
    # but cannot inject 20--30 degree spikes into reference heading/lookahead.
    nominal_reference_heightfield = heightfield.copy() if is_v2 else heightfield
    route_public_phase = route_phase
    route_public_cumulative: np.ndarray | None = None
    route_public_lengths: np.ndarray | None = None
    route_public_total = total_length
    if is_v2:
        nominal_route_z = _sample_height(nominal_reference_heightfield, bounds, xy)
        nominal_route_points = np.column_stack((xy, nominal_route_z))
        route_public_lengths = np.linalg.norm(
            np.roll(nominal_route_points, -1, axis=0) - nominal_route_points,
            axis=1,
        )
        route_public_cumulative = np.concatenate(([0.0], np.cumsum(route_public_lengths[:-1])))
        route_public_total = float(np.sum(route_public_lengths))
        route_public_phase = np.mod(
            (route_public_cumulative[nearest] + fraction * route_public_lengths[nearest])
            / route_public_total,
            1.0,
        )
        # Multi-band, route-aligned relief reaches every drivable sector. Most
        # variation is longitudinal, preventing an unavoidable cross-axle trap.
        # Only the immediate spawn/start-gate pad is smoothly protected.
        start_distance = np.minimum(route_phase, 1.0 - route_phase) * total_length
        start_envelope = np.clip((start_distance - 0.65) / 0.90, 0.0, 1.0)
        start_envelope = start_envelope * start_envelope * (3.0 - 2.0 * start_envelope)
        long_amplitude = float(config.get("road_long_relief_amplitude", 0.080))
        medium_amplitude = float(config.get("road_medium_relief_amplitude", 0.035))
        fine_amplitude = float(config.get("road_fine_relief_amplitude", 0.015))
        long_wavelength = float(config.get("road_long_relief_wavelength", 4.8))
        medium_wavelength = float(config.get("road_medium_relief_wavelength", 2.4))
        fine_wavelength = float(config.get("road_fine_relief_wavelength", 0.95))
        if min(long_wavelength, medium_wavelength, fine_wavelength) <= 0.0:
            raise ValueError("rock_garden v2 road-relief wavelengths must be positive")
        if min(long_amplitude, medium_amplitude, fine_amplitude) < 0.0:
            raise ValueError("rock_garden v2 road-relief amplitudes must be nonnegative")
        rolling_relief = (
            long_amplitude
            * (
                0.70 * np.sin(2.0 * np.pi * along_s / long_wavelength + 0.35)
                + 0.30 * np.sin(2.0 * np.pi * along_s / (0.68 * long_wavelength) - 0.9)
            )
            + medium_amplitude
            * np.sin(
                2.0 * np.pi * along_s / medium_wavelength
                + 0.55 * signed / max(half_width, 1e-6)
            )
            + fine_amplitude
            * np.sin(
                2.0 * np.pi * along_s / fine_wavelength - 0.40 * signed / max(half_width, 1e-6)
            )
        )
        heightfield += rolling_relief * start_envelope * road_influence

    def public_phase_for_route_phase(value: float) -> float:
        if not is_v2:
            return float(value % 1.0)
        assert route_public_cumulative is not None
        assert route_public_lengths is not None
        wrapped = float(value % 1.0)
        scaled = wrapped * samples
        index = int(np.floor(scaled)) % samples
        local = scaled - np.floor(scaled)
        return float(
            (route_public_cumulative[index] + local * route_public_lengths[index])
            / route_public_total
        )

    # Outside the corridor is visibly and physically rougher without adding
    # high-frequency cliffs at the road edge.
    outside_blend = np.clip(
        (distance - half_width) / max(shoulder_width, 1e-6),
        0.0,
        1.0,
    )
    heightfield += outside_blend * (
        0.055 * np.sin(1.15 * x + 0.63 * y) + 0.035 * np.cos(1.72 * x - 0.91 * y)
    )

    washboard_zone = _circular_gaussian(route_phase, 0.275, 0.040)
    climb_zone = _circular_gaussian(route_phase, 0.42, 0.055)
    # Hold the complete authored hairpin at its nominal outward bank.  The
    # transitions live just outside the 0.50--0.64 sector so neither endpoint
    # silently tapers below the specified 8--10 degree off-camber range.
    camber_zone = np.zeros_like(route_phase, dtype=np.float64)
    camber_zone[(route_phase >= 0.50) & (route_phase <= 0.64)] = 1.0
    camber_ramp_in = (route_phase > 0.48) & (route_phase < 0.50)
    camber_zone[camber_ramp_in] = 0.5 - 0.5 * np.cos(
        np.pi * (route_phase[camber_ramp_in] - 0.48) / 0.02
    )
    camber_ramp_out = (route_phase > 0.64) & (route_phase < 0.66)
    camber_zone[camber_ramp_out] = 0.5 + 0.5 * np.cos(
        np.pi * (route_phase[camber_ramp_out] - 0.64) / 0.02
    )
    rut_zone = _circular_gaussian(route_phase, 0.72, 0.050)
    rock_zone = _circular_gaussian(route_phase, 0.15, 0.065)
    slalom_zone = _circular_gaussian(route_phase, 0.875, 0.055)

    washboard_amplitude = float(config.get("washboard_amplitude", 0.035))
    washboard_wavelength = float(config.get("washboard_wavelength", 0.85))
    if washboard_amplitude < 0.0 or washboard_wavelength <= 0.0:
        raise ValueError(
            "rock_garden washboard amplitude must be nonnegative and wavelength positive"
        )
    heightfield += (
        washboard_amplitude
        * np.sin(2.0 * np.pi * along_s / washboard_wavelength)
        * washboard_zone
        * road_influence
    )

    camber_degrees = float(config.get("camber_degrees", 9.0))
    heightfield -= np.tan(np.deg2rad(camber_degrees)) * signed * camber_zone * road_influence
    rut_depth = float(config.get("rut_depth", 0.045))
    if rut_depth < 0.0:
        raise ValueError("rock_garden rut_depth must be nonnegative")
    rut_lateral_offset = float(config.get("rut_lateral_offset", 0.34))
    rut_lateral_sigma = float(config.get("rut_lateral_sigma", 0.13))
    if rut_lateral_sigma <= 0.0:
        raise ValueError("rock_garden rut_lateral_sigma must be positive")
    rut_profile = np.exp(
        -0.5 * ((signed - rut_lateral_offset) / rut_lateral_sigma) ** 2
    ) + np.exp(-0.5 * ((signed + rut_lateral_offset) / rut_lateral_sigma) ** 2)
    heightfield -= rut_depth * np.clip(rut_profile, 0.0, 1.0) * rut_zone * road_influence

    rock_relief = np.zeros(shape, dtype=np.float64)

    def add_rock(
        rock_phase: float,
        lateral_offset: float,
        height: float,
        longitudinal_radius: float,
        lateral_radius: float,
    ) -> None:
        nonlocal rock_relief
        index = int(np.rint((rock_phase % 1.0) * samples)) % samples
        center = xy[index] + lateral_offset * route_laterals[index]
        delta_x = x - center[0]
        delta_y = y - center[1]
        along = delta_x * route_tangents[index, 0] + delta_y * route_tangents[index, 1]
        lateral = delta_x * route_laterals[index, 0] + delta_y * route_laterals[index, 1]
        contribution = height * np.exp(
            -0.5 * ((along / longitudinal_radius) ** 2 + (lateral / lateral_radius) ** 2)
        )
        rock_relief = np.maximum(rock_relief, contribution)

    seed = int(config.get("seed", 7402))
    rng = np.random.default_rng(seed)
    rock_count = int(config.get("rock_count", 22))
    if is_v2:
        if rock_count < 0:
            raise ValueError("rock_garden rock_count must be nonnegative")
        # Stratified phases keep the broad mounds from merging into an
        # impassable wall. Each is opposite the connected avoidance line.
        for index in range(rock_count):
            rock_phase = 0.084 + (index + 0.5) * (0.132 / max(rock_count, 1))
            rock_phase += float(rng.uniform(-0.0015, 0.0015))
            rock_public_phase = public_phase_for_route_phase(rock_phase)
            safe_lateral = float(_rock_garden_v2_safe_lateral(np.asarray(rock_public_phase)))
            obstacle_side = -np.sign(safe_lateral)
            if obstacle_side == 0.0:
                obstacle_side = 1.0 if index % 2 == 0 else -1.0
            lateral_offset = float(obstacle_side * rng.uniform(0.66, 0.82))
            add_rock(
                rock_phase,
                lateral_offset,
                float(rng.uniform(0.1625, 0.2860)),
                float(rng.uniform(0.55, 0.80)),
                float(rng.uniform(0.38, 0.48)),
            )
    else:
        accepted: list[tuple[float, float]] = []
        attempts = 0
        while len(accepted) < rock_count and attempts < rock_count * 80:
            attempts += 1
            rock_phase = float(rng.uniform(0.08, 0.22))
            lateral_offset = float(rng.uniform(-0.95, 0.95))
            lateral_radius = float(rng.uniform(0.21, 0.30))
            safe_lateral = float(_rock_garden_safe_lateral(np.asarray(rock_phase)))
            if abs(lateral_offset) < lateral_radius + 0.34:
                continue
            if abs(lateral_offset - safe_lateral) < lateral_radius + 0.34:
                continue
            if any(
                np.hypot(
                    min(abs(rock_phase - old_phase), 1.0 - abs(rock_phase - old_phase))
                    * total_length,
                    lateral_offset - old_lateral,
                )
                < 0.48
                for old_phase, old_lateral in accepted
            ):
                continue
            accepted.append((rock_phase, lateral_offset))
            add_rock(
                rock_phase,
                lateral_offset,
                float(rng.uniform(0.050, 0.088)),
                float(rng.uniform(0.22, 0.31)),
                lateral_radius,
            )
        if len(accepted) != rock_count:
            raise ValueError("rock_garden could not place all rocks around its safe corridor")

    slalom_count = int(config.get("slalom_count", 6))
    if slalom_count < 0:
        raise ValueError("rock_garden slalom_count must be nonnegative")
    slalom_height_minimum = float(config.get("slalom_height_minimum", 0.082))
    slalom_height_step = float(config.get("slalom_height_step", 0.002))
    slalom_longitudinal_radius = float(config.get("slalom_longitudinal_radius", 0.30))
    slalom_lateral_radius = float(config.get("slalom_lateral_radius", 0.28))
    slalom_lateral_offset = float(config.get("slalom_lateral_offset", 0.38))
    for index, rock_phase in enumerate(np.linspace(0.835, 0.915, slalom_count)):
        if is_v2:
            safe_lateral = float(
                _rock_garden_v2_safe_lateral(
                    np.asarray(public_phase_for_route_phase(float(rock_phase)))
                )
            )
            obstacle_side = -np.sign(safe_lateral)
            if obstacle_side == 0.0:
                obstacle_side = -1.0 if index < slalom_count / 2 else 1.0
            authored_lateral_offset = float(obstacle_side * slalom_lateral_offset)
        else:
            authored_lateral_offset = (
                slalom_lateral_offset if index % 2 == 0 else -slalom_lateral_offset
            )
        add_rock(
            float(rock_phase),
            authored_lateral_offset,
            slalom_height_minimum + slalom_height_step * index,
            slalom_longitudinal_radius,
            slalom_lateral_radius,
        )
    if is_v2:
        # Gaussian boulders are deliberately broad, but their infinite tails
        # must not lift tires on the authored avoidance line. Carve a compact,
        # C2-continuous vehicle-width tube only out of ``rock_relief``; the
        # pervasive base relief, washboard, camber, and ruts remain physical.
        safe_lateral = _rock_garden_v2_safe_lateral(route_public_phase)
        safe_distance = np.abs(signed - safe_lateral)
        safe_inner = float(config.get("rock_safe_corridor_inner", 0.46))
        safe_outer = float(config.get("rock_safe_corridor_outer", 0.68))
        if not 0.0 < safe_inner < safe_outer < half_width:
            raise ValueError(
                "rock_garden v2 rock-safe corridor requires "
                "0 < inner < outer < reference half-width"
            )
        transition = np.clip(
            (safe_distance - safe_inner) / (safe_outer - safe_inner),
            0.0,
            1.0,
        )
        compact_mask = transition**3 * (transition * (transition * 6.0 - 15.0) + 10.0)
        rock_relief *= compact_mask
    heightfield += rock_relief
    heightfield = np.asarray(heightfield, dtype=np.float32)

    packed_dirt_id = int(config.get("packed_dirt_surface_id", 0))
    bedrock_id = int(config.get("bedrock_surface_id", 1))
    loose_rock_id = int(config.get("loose_rock_surface_id", 2))
    shoulder_id = int(config.get("shoulder_surface_id", 3))
    outside_id = int(config.get("outside_surface_id", 4))
    labels = np.full(shape, outside_id, dtype=np.uint8)
    shoulder = distance <= half_width + shoulder_width
    road = distance <= half_width
    labels[shoulder] = shoulder_id
    labels[road] = packed_dirt_id
    loose = road & ((rock_zone > 0.20) | (climb_zone > 0.30) | (slalom_zone > 0.20))
    labels[loose] = loose_rock_id
    labels[road & (rock_relief > 0.020)] = bedrock_id
    albedo = _albedo_from_labels(heightfield, labels, colors)

    reference_phase = np.linspace(0.0, 1.0, samples, endpoint=False)
    speed_scale = _curvature_speed_scale(xy)
    for center, width, minimum in (
        (0.15, 0.065, 0.42),
        (0.275, 0.045, 0.55),
        (0.42, 0.060, 0.65),
        (0.55, 0.055, 0.50),
        (0.72, 0.055, 0.55),
        (0.875, 0.060, 0.42),
    ):
        profile = 1.0 - (1.0 - minimum) * _circular_gaussian(reference_phase, center, width)
        speed_scale = np.minimum(speed_scale, profile)
    # Preserve all relative slow zones while making the authored maximum an
    # intentionally ambitious straight-line target.  A fixed 2 m/s floor
    # avoids teaching a lap-time policy that crawling is the desired behavior.
    authored_speed = float(reference_config.get("target_speed", 4.5))
    minimum_speed = float(reference_config.get("minimum_target_speed", 2.0))
    if authored_speed <= 0.0 or not 0.0 < minimum_speed <= authored_speed:
        raise ValueError(
            "rock_garden reference speeds require 0 < minimum_target_speed <= target_speed"
        )
    profile_minimum = float(np.min(speed_scale))
    profile_span = float(np.max(speed_scale)) - profile_minimum
    if profile_span <= 1e-9:
        raise ValueError("rock_garden speed profile must vary around the loop")
    minimum_scale = minimum_speed / authored_speed
    speed_profile_exponent = float(config.get("speed_profile_exponent", 0.8))
    if speed_profile_exponent <= 0.0:
        raise ValueError("rock_garden speed_profile_exponent must be positive")
    normalized_speed_scale = (speed_scale - profile_minimum) / profile_span
    speed_scale = minimum_scale + (1.0 - minimum_scale) * (
        normalized_speed_scale**speed_profile_exponent
    )
    # Resample after adding elevation so the public reference is uniformly
    # spaced in physical 3-D arc length, not only in its XY projection.
    dense_z = _sample_height(nominal_reference_heightfield, bounds, dense_xy)
    points = _closed_arc_length_resample(
        np.column_stack((dense_xy, dense_z)),
        samples,
    ).astype(np.float32)
    for _ in range(2):
        points = _closed_arc_length_resample(points, samples).astype(np.float32)
    width_value = reference_config.get("half_width", 1.2)
    if isinstance(width_value, (int, float)):
        widths = np.full((samples, 2), float(width_value), dtype=np.float32)
    else:
        width_array = np.asarray(width_value, dtype=np.float32)
        if width_array.shape != (2,):
            raise ValueError("reference.half_width must be a scalar or [left, right]")
        widths = np.broadcast_to(width_array, (samples, 2)).copy()
    speeds = np.asarray(authored_speed * speed_scale, dtype=np.float32)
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
    if kind == "rock_garden":
        return _rock_garden(generator_config, reference_config, bounds, shape, colors)
    raise ValueError(f"unknown procedural track generator {kind!r}")

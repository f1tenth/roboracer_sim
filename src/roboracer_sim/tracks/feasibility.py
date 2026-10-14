"""Deterministic geometry checks for decimated collision heightfields.

Dense tracks can use a coarser MuJoCo heightfield for contact generation while
retaining their exact authored field for rendering.  A visually open route can
therefore become narrower after endpoint-preserving sampling and bilinear
interpolation.  This module evaluates the actual collision proxy, not the
render mesh, by sweeping the vehicle's planar collision envelope along an
authored validation path.

The path is validation metadata only.  It is not added to observations,
rewards, controllers, or training checkpoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .model import TrackSpec


@dataclass(frozen=True, slots=True)
class SweptFootprintClearance:
    """Summary of one closed-path collision-proxy sweep."""

    passed: bool
    proxy_shape: tuple[int, int]
    proxy_spacing_xy_m: tuple[float, float]
    path_length_m: float
    pose_count: int
    footprint_sample_count: int
    maximum_blocking_relief_m: float
    blocking_relief_limit_m: float
    minimum_corridor_clearance_m: float
    required_corridor_clearance_m: float
    worst_blocking_pose_index: int
    worst_corridor_pose_index: int


def collision_proxy_field(
    track: TrackSpec,
    field: Any,
    *,
    minimum_spacing_m: float,
) -> np.ndarray:
    """Return ``field`` sampled exactly like RoboRacer's MuJoCo proxy.

    Sampling retains both bounds and selects source samples with the same
    rounded, evenly spaced indices used by :func:`load_mujoco_model`.  Using
    this helper avoids validating a generic resize that the simulator never
    consumes.
    """

    values = np.asarray(field)
    if values.shape != track.shape:
        raise ValueError(f"field shape {values.shape} does not match track {track.shape}")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("field must contain finite numeric values")
    if isinstance(minimum_spacing_m, bool) or not math.isfinite(minimum_spacing_m):
        raise ValueError("minimum_spacing_m must be a finite non-negative number")
    if minimum_spacing_m < 0.0:
        raise ValueError("minimum_spacing_m must be a finite non-negative number")

    # Import lazily to avoid making the tracks package depend on MuJoCo model
    # construction during ordinary bundle loading.  These two pure NumPy
    # helpers define the runtime proxy contract.
    from ..model import _collision_heightfield_shape, _sample_heightfield_grid

    shape = _collision_heightfield_shape(track, float(minimum_spacing_m))
    proxy = np.asarray(_sample_heightfield_grid(values, shape)).copy()
    proxy.setflags(write=False)
    return proxy


def _closed_resample(points: np.ndarray, maximum_spacing: float) -> tuple[np.ndarray, float]:
    following = np.roll(points, -1, axis=0)
    lengths = np.linalg.norm(following - points, axis=1)
    total = float(np.sum(lengths))
    if total <= 1e-9 or np.any(lengths <= 1e-9):
        raise ValueError("path must be a non-degenerate closed polyline")
    count = max(points.shape[0], int(math.ceil(total / maximum_spacing)))
    target = np.linspace(0.0, total, count, endpoint=False)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths[:-1])))
    segment = np.searchsorted(cumulative, target, side="right") - 1
    segment = np.clip(segment, 0, points.shape[0] - 1)
    fraction = (target - cumulative[segment]) / lengths[segment]
    resampled = points[segment] + fraction[:, None] * (following[segment] - points[segment])
    return resampled, total


def _sample_proxy(track: TrackSpec, field: np.ndarray, points_xy: np.ndarray) -> np.ndarray:
    rows, columns = field.shape
    column = (
        (points_xy[..., 0] - track.bounds.x_min)
        * (columns - 1)
        / (track.bounds.x_max - track.bounds.x_min)
    )
    row = (
        (points_xy[..., 1] - track.bounds.y_min)
        * (rows - 1)
        / (track.bounds.y_max - track.bounds.y_min)
    )
    column = np.clip(column, 0.0, columns - 1.0)
    row = np.clip(row, 0.0, rows - 1.0)
    c0 = np.floor(column).astype(np.int64)
    r0 = np.floor(row).astype(np.int64)
    c1 = np.minimum(c0 + 1, columns - 1)
    r1 = np.minimum(r0 + 1, rows - 1)
    wc = column - c0
    wr = row - r0
    return (
        field[r0, c0] * (1.0 - wr) * (1.0 - wc)
        + field[r1, c0] * wr * (1.0 - wc)
        + field[r0, c1] * (1.0 - wr) * wc
        + field[r1, c1] * wr * wc
    )


def _reference_frame(
    track: TrackSpec,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project planar centres and return lateral error plus left/right widths."""

    reference = track.reference_line
    starts = np.asarray(reference.points[:, :2], dtype=np.float64)
    ends = np.roll(starts, -1, axis=0)
    segments = ends - starts
    squared = np.sum(segments * segments, axis=1)
    signed = np.empty(centers.shape[0], dtype=np.float64)
    lateral_axes = np.empty_like(centers)
    left_width = np.empty(centers.shape[0], dtype=np.float64)
    right_width = np.empty(centers.shape[0], dtype=np.float64)

    # Chunking keeps temporary N x reference arrays bounded for long, finely
    # sampled validation paths without changing deterministic tie-breaking.
    for begin in range(0, centers.shape[0], 256):
        stop = min(begin + 256, centers.shape[0])
        query = centers[begin:stop]
        residual = query[:, None, :] - starts[None, :, :]
        fraction = np.sum(residual * segments[None, :, :], axis=-1) / squared[None, :]
        fraction = np.clip(fraction, 0.0, 1.0)
        projected = starts[None, :, :] + fraction[..., None] * segments[None, :, :]
        distance_squared = np.sum((query[:, None, :] - projected) ** 2, axis=-1)
        best = np.argmin(distance_squared, axis=1)
        local = fraction[np.arange(stop - begin), best]
        next_index = (best + 1) % starts.shape[0]
        tangent = segments[best]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        lateral = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        best_projected = projected[np.arange(stop - begin), best]
        signed[begin:stop] = np.sum((query - best_projected) * lateral, axis=1)
        lateral_axes[begin:stop] = lateral
        widths = (1.0 - local[:, None]) * reference.widths[best] + local[
            :, None
        ] * reference.widths[next_index]
        left_width[begin:stop] = widths[:, 0]
        right_width[begin:stop] = widths[:, 1]
    return signed, lateral_axes, left_width, right_width


def validate_swept_footprint_clearance(
    track: TrackSpec,
    path_xy: Any,
    blocking_relief_m: Any,
    *,
    minimum_collision_spacing_m: float = 0.15,
    footprint_length_m: float = 0.70,
    footprint_width_m: float = 0.74,
    maximum_blocking_relief_m: float = 0.05,
    minimum_corridor_clearance_m: float = 0.03,
    maximum_pose_spacing_m: float = 0.02,
    footprint_samples: tuple[int, int] = (7, 7),
) -> SweptFootprintClearance:
    """Sweep a rectangular collision envelope over the exact proxy field.

    ``blocking_relief_m`` contains only non-traversable obstacle relief above
    the course's drivable terrain.  Keeping that classification explicit means
    ledges, ruts, and articulation rocks can remain deliberately traversable
    instead of being incorrectly treated as walls merely because they are
    rough.  The returned corridor clearance is measured from the swept
    rectangle to the reference-line left/right bounds.
    """

    path = np.asarray(path_xy, dtype=np.float64)
    relief = np.asarray(blocking_relief_m, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] < 3:
        raise ValueError("path_xy must have shape (N, 2) with N >= 3")
    if not np.isfinite(path).all():
        raise ValueError("path_xy must contain finite values")
    if relief.shape != track.shape or not np.isfinite(relief).all():
        raise ValueError("blocking_relief_m must be finite and match the track shape")
    if float(np.min(relief)) < -1e-9:
        raise ValueError("blocking_relief_m must be non-negative")
    positive = (
        footprint_length_m,
        footprint_width_m,
        maximum_pose_spacing_m,
    )
    if any(
        isinstance(value, bool) or not math.isfinite(value) or value <= 0.0
        for value in positive
    ):
        raise ValueError("footprint dimensions and pose spacing must be finite and positive")
    limits = (maximum_blocking_relief_m, minimum_corridor_clearance_m)
    if any(
        isinstance(value, bool) or not math.isfinite(value) or value < 0.0 for value in limits
    ):
        raise ValueError("clearance limits must be finite and non-negative")
    if len(footprint_samples) != 2 or any(
        isinstance(value, bool) or int(value) != value or value < 2
        for value in footprint_samples
    ):
        raise ValueError("footprint_samples must contain two integers >= 2")

    centers, path_length = _closed_resample(path, maximum_pose_spacing_m)
    tangent = np.roll(centers, -1, axis=0) - np.roll(centers, 1, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    path_lateral = np.column_stack((-tangent[:, 1], tangent[:, 0]))

    longitudinal = np.linspace(
        -0.5 * footprint_length_m,
        0.5 * footprint_length_m,
        int(footprint_samples[0]),
    )
    transverse = np.linspace(
        -0.5 * footprint_width_m,
        0.5 * footprint_width_m,
        int(footprint_samples[1]),
    )
    local_longitudinal, local_transverse = np.meshgrid(
        longitudinal,
        transverse,
        indexing="ij",
    )
    samples_xy = (
        centers[:, None, :]
        + local_longitudinal.ravel()[None, :, None] * tangent[:, None, :]
        + local_transverse.ravel()[None, :, None] * path_lateral[:, None, :]
    )

    proxy = collision_proxy_field(
        track,
        relief,
        minimum_spacing_m=minimum_collision_spacing_m,
    )
    sampled_relief = _sample_proxy(track, proxy, samples_xy)
    per_pose_relief = np.max(sampled_relief, axis=1)

    signed, reference_lateral, left_width, right_width = _reference_frame(track, centers)
    footprint_delta = samples_xy - centers[:, None, :]
    lateral_extent = np.sum(footprint_delta * reference_lateral[:, None, :], axis=-1)
    positive_edge = signed + np.max(lateral_extent, axis=1)
    negative_edge = signed + np.min(lateral_extent, axis=1)
    corridor_clearance = np.minimum(
        left_width - positive_edge,
        right_width + negative_edge,
    )

    worst_blocking = int(np.argmax(per_pose_relief))
    worst_corridor = int(np.argmin(corridor_clearance))
    maximum_relief = float(per_pose_relief[worst_blocking])
    minimum_clearance = float(corridor_clearance[worst_corridor])
    dx = (track.bounds.x_max - track.bounds.x_min) / (proxy.shape[1] - 1)
    dy = (track.bounds.y_max - track.bounds.y_min) / (proxy.shape[0] - 1)
    return SweptFootprintClearance(
        passed=(
            maximum_relief <= maximum_blocking_relief_m + 1e-9
            and minimum_clearance >= minimum_corridor_clearance_m - 1e-9
        ),
        proxy_shape=proxy.shape,
        proxy_spacing_xy_m=(float(dx), float(dy)),
        path_length_m=path_length,
        pose_count=centers.shape[0],
        footprint_sample_count=samples_xy.shape[1],
        maximum_blocking_relief_m=maximum_relief,
        blocking_relief_limit_m=float(maximum_blocking_relief_m),
        minimum_corridor_clearance_m=minimum_clearance,
        required_corridor_clearance_m=float(minimum_corridor_clearance_m),
        worst_blocking_pose_index=worst_blocking,
        worst_corridor_pose_index=worst_corridor,
    )


__all__ = [
    "SweptFootprintClearance",
    "collision_proxy_field",
    "validate_swept_footprint_clearance",
]

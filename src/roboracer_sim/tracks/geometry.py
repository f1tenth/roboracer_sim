"""Reference-line projection and directed lap-gate semantics.

These NumPy implementations are intentionally small, deterministic reference
algorithms.  Accelerated backends can implement the same operations in JAX or
Warp while using :class:`~roboracer_sim.tracks.TrackArrays` as their inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .model import GateSpec, ReferenceLine, TrackSpec


@dataclass(frozen=True, slots=True)
class Projection:
    """Closest point on a closed reference line."""

    segment_index: int
    segment_fraction: float
    point: tuple[float, float, float]
    progress_s: float
    distance: float
    signed_lateral_error: float
    vertical_error: float
    heading_error: float


def project_to_reference(
    reference: ReferenceLine,
    position: Any,
    *,
    previous_segment: int | None = None,
    window: int = 24,
    heading: Any | None = None,
) -> Projection:
    """Project a position onto all segments or a wrapped local segment window.

    Supplying ``previous_segment`` prevents a branch jump where a 3D course is
    spatially close to another part of itself.  ``window`` is the number of
    segments considered on either side of that prior segment.
    """

    query = np.asarray(position, dtype=np.float64)
    if query.shape != (3,) or not np.isfinite(query).all():
        raise ValueError("position must contain three finite values")
    count = reference.points.shape[0]
    if previous_segment is None:
        indices = np.arange(count, dtype=np.int64)
    else:
        if window < 0:
            raise ValueError("window must be non-negative")
        width = min(count, 2 * window + 1)
        start = int(previous_segment) - window
        indices = (start + np.arange(width, dtype=np.int64)) % count

    starts = reference.points[indices].astype(np.float64)
    ends = reference.points[(indices + 1) % count].astype(np.float64)
    segments = ends - starts
    squared_lengths = np.einsum("ij,ij->i", segments, segments)
    fractions = np.einsum("ij,ij->i", query - starts, segments) / squared_lengths
    fractions = np.clip(fractions, 0.0, 1.0)
    projected = starts + fractions[:, None] * segments
    residuals = query - projected
    squared_distance = np.einsum("ij,ij->i", residuals, residuals)
    best_local = int(np.argmin(squared_distance))
    index = int(indices[best_local])
    fraction = float(fractions[best_local])
    point = projected[best_local]
    residual = residuals[best_local]
    tangent = reference.tangents[index].astype(np.float64)
    next_index = (index + 1) % count
    lateral = (
        (1.0 - fraction) * reference.lateral_axes[index]
        + fraction * reference.lateral_axes[next_index]
    ).astype(np.float64)
    lateral -= tangent * float(np.dot(lateral, tangent))
    lateral_norm = float(np.linalg.norm(lateral))
    if lateral_norm <= 1e-9:
        lateral = reference.lateral_axes[index].astype(np.float64)
    else:
        lateral /= lateral_norm
    up = np.cross(tangent, lateral)
    up /= np.linalg.norm(up)
    signed_lateral = float(np.dot(residual, lateral))
    heading_error = math.nan
    if heading is not None:
        heading_vector = np.asarray(heading, dtype=np.float64)
        if heading_vector.shape == (2,):
            heading_vector = np.append(heading_vector, 0.0)
        if heading_vector.shape != (3,) or not np.isfinite(heading_vector).all():
            raise ValueError("heading must contain two or three finite values")
        heading_road = heading_vector - up * float(np.dot(heading_vector, up))
        heading_norm = float(np.linalg.norm(heading_road))
        if heading_norm <= 1e-9:
            raise ValueError("heading must have a non-zero component in the road plane")
        heading_road /= heading_norm
        heading_error = math.atan2(
            float(np.dot(heading_road, lateral)),
            float(np.dot(heading_road, tangent)),
        )
    progress = (
        float(reference.cumulative_s[index])
        + fraction * float(reference.segment_lengths[index])
    ) % reference.total_length
    return Projection(
        segment_index=index,
        segment_fraction=fraction,
        point=tuple(float(value) for value in point),
        progress_s=progress,
        distance=math.sqrt(float(squared_distance[best_local])),
        signed_lateral_error=signed_lateral,
        vertical_error=float(np.dot(residual, up)),
        heading_error=heading_error,
    )


def crosses_gate(
    gate: GateSpec,
    previous_position: Any,
    current_position: Any,
    *,
    tolerance: float = 1e-8,
) -> bool:
    """Return whether a segment crosses a finite gate in its valid direction."""

    previous = np.asarray(previous_position, dtype=np.float64)
    current = np.asarray(current_position, dtype=np.float64)
    if previous.shape != (3,) or current.shape != (3,):
        raise ValueError("gate crossing positions must have shape (3,)")
    if not np.isfinite(previous).all() or not np.isfinite(current).all():
        return False
    center = np.asarray(gate.center)
    normal = np.asarray(gate.normal)
    previous_side = float(np.dot(previous - center, normal))
    current_side = float(np.dot(current - center, normal))
    if previous_side >= -tolerance or current_side < tolerance:
        return False
    denominator = current_side - previous_side
    if denominator <= tolerance:
        return False
    fraction = -previous_side / denominator
    intersection = previous + fraction * (current - previous)

    lateral = np.asarray(gate.lateral_axis)
    gate_up = np.asarray(gate.up_axis)
    offset = intersection - center
    return bool(
        abs(float(np.dot(offset, lateral))) <= gate.half_width + tolerance
        and abs(float(np.dot(offset, gate_up))) <= gate.half_height + tolerance
    )


@dataclass(frozen=True, slots=True)
class LapProgress:
    """Backend-independent reference state for ordered lap counting."""

    next_checkpoint: int = 0
    lap_count: int = 0
    lap_armed: bool = True
    lap_start_time: float = 0.0
    last_lap_time: float = math.nan
    best_lap_time: float = math.nan
    lap_valid: bool = True


def advance_lap_progress(
    track: TrackSpec,
    state: LapProgress,
    previous_position: Any,
    current_position: Any,
    time_seconds: float,
    transition_eligible: bool = True,
    lap_valid: bool | None = None,
) -> tuple[LapProgress, bool]:
    """Advance ordered checkpoints and count only valid forward laps.

    A premature forward start-gate crossing starts a fresh attempt.  Reverse
    crossings and out-of-bounds gate-plane crossings have no effect.
    """

    if not np.isfinite(time_seconds) or time_seconds < state.lap_start_time:
        raise ValueError("time_seconds must be finite and monotonic")
    attempt_valid = state.lap_valid and (True if lap_valid is None else bool(lap_valid))
    next_checkpoint = state.next_checkpoint
    if (
        transition_eligible
        and next_checkpoint < len(track.checkpoints)
        and crosses_gate(
            track.checkpoints[next_checkpoint], previous_position, current_position
        )
    ):
        next_checkpoint += 1

    crossed_start = transition_eligible and crosses_gate(
        track.start_gate, previous_position, current_position
    )
    if not crossed_start:
        return replace(
            state,
            next_checkpoint=next_checkpoint,
            lap_valid=attempt_valid,
        ), False
    if not state.lap_armed or not attempt_valid or next_checkpoint != len(track.checkpoints):
        return replace(
            state,
            next_checkpoint=0,
            lap_armed=True,
            lap_start_time=float(time_seconds),
            lap_valid=True,
        ), False

    lap_time = float(time_seconds - state.lap_start_time)
    best = lap_time if math.isnan(state.best_lap_time) else min(state.best_lap_time, lap_time)
    return (
        LapProgress(
            next_checkpoint=0,
            lap_count=state.lap_count + 1,
            lap_armed=True,
            lap_start_time=float(time_seconds),
            last_lap_time=lap_time,
            best_lap_time=best,
            lap_valid=True,
        ),
        True,
    )

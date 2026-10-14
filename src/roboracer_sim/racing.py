"""Pure JAX helpers for 3-D reference tracking, laps, surfaces, and rewards."""

from __future__ import annotations

from typing import Any

import chex
import jax.numpy as jnp
from flax import struct

from .config import (
    REFERENCE_LAP_TIME_RATIO_CAP,
    EpisodeConfig,
    ResetConfig,
    RewardConfig,
)
from .env_types import RewardTerms


def wrap_angle(angle: chex.Array) -> chex.Array:
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))


def quaternion_to_matrix(quaternion: chex.Array) -> chex.Array:
    """Convert a MuJoCo/JAX quaternion in wxyz order to a rotation matrix."""

    quaternion = quaternion / jnp.maximum(jnp.linalg.norm(quaternion), 1e-8)
    w, x, y, z = quaternion
    return jnp.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@struct.dataclass
class JaxTrack:
    """Minimal fixed-shape representation closed over by compiled environments."""

    reference_points: chex.Array
    cumulative_s: chex.Array
    segment_lengths: chex.Array
    reference_tangents: chex.Array
    reference_lateral_axes: chex.Array
    reference_up_axes: chex.Array
    widths: chex.Array
    target_speeds: chex.Array
    start_gate_center: chex.Array
    start_gate_normal: chex.Array
    start_gate_lateral_axis: chex.Array
    start_gate_up_axis: chex.Array
    start_gate_half_extents: chex.Array
    checkpoint_centers: chex.Array
    checkpoint_normals: chex.Array
    checkpoint_lateral_axes: chex.Array
    checkpoint_up_axes: chex.Array
    checkpoint_half_extents: chex.Array
    checkpoint_s: chex.Array
    surface_labels: chex.Array
    xy_min: chex.Array
    xy_max: chex.Array
    traction: chex.Array
    rolling_resistance: chex.Array
    offroad_surface_ids: chex.Array

    @property
    def length(self) -> chex.Array:
        return self.cumulative_s[-1] + self.segment_lengths[-1]


@struct.dataclass
class Projection:
    index: chex.Array
    fraction: chex.Array
    progress: chex.Array
    point: chex.Array
    tangent: chex.Array
    lateral_axis: chex.Array
    up_axis: chex.Array
    lateral_error: chex.Array
    vertical_error: chex.Array
    heading_error: chex.Array
    pitch_error: chex.Array
    half_width: chex.Array
    target_speed: chex.Array
    curvature: chex.Array
    grade: chex.Array
    bank: chex.Array
    distance: chex.Array
    continuity_valid: chex.Array
    valid: chex.Array


@struct.dataclass
class RaceUpdate:
    projection: Projection
    progress_delta: chex.Array
    projected_progress_delta: chex.Array
    unwrapped_progress: chex.Array
    next_checkpoint: chex.Array
    lap_count: chex.Array
    lap_armed: chex.Array
    lap_start_time: chex.Array
    last_lap_time: chex.Array
    best_lap_time: chex.Array
    lap_completed: chex.Array
    checkpoint_crossed: chex.Array = False
    checkpoint_progress_delta: chex.Array = 0.0
    checkpoint_credit: chex.Array = 0.0
    start_armed: chex.Array = False
    lap_valid: chex.Array = True
    lap_invalidated: chex.Array = False
    lap_offroad_exposure: chex.Array = 0.0


def initial_race_task_state(
    track: JaxTrack,
    projection: Projection,
    reset_config: ResetConfig,
) -> tuple[chex.Array, chex.Array, chex.Array]:
    """Return checkpoint, arming, and validity state for a fresh reset.

    Road-randomized resets retain their existing partial-circuit potential.
    Opt-in authored sector starts suppress official lap credit until a clean
    forward start crossing opens a complete attempt.  Their phase-initialized
    ``next_checkpoint`` can still provide one-shot local curriculum evidence;
    dense safe physical progress is independent of these validity gates.
    """

    phase_initialized = (
        reset_config.mode == "road_randomized" or reset_config.defer_task_until_start
    )
    next_checkpoint = jnp.where(
        phase_initialized,
        jnp.searchsorted(track.checkpoint_s, projection.progress, side="right"),
        jnp.asarray(0, dtype=jnp.int32),
    ).astype(jnp.int32)
    lap_armed = jnp.asarray(
        reset_config.mode == "authored" and not reset_config.defer_task_until_start
    )
    lap_valid = jnp.asarray(not reset_config.defer_task_until_start)
    return next_checkpoint, lap_armed, lap_valid


def crosses_gate(
    center: chex.Array,
    normal: chex.Array,
    half_extents: chex.Array,
    previous_position: chex.Array,
    current_position: chex.Array,
    lateral_axis: chex.Array | None = None,
    up_axis: chex.Array | None = None,
) -> chex.Array:
    """Return a JIT-safe, finite, directionally correct gate crossing."""

    previous_side = jnp.dot(previous_position - center, normal)
    current_side = jnp.dot(current_position - center, normal)
    denominator = current_side - previous_side
    tolerance = jnp.asarray(1e-8, dtype=previous_side.dtype)
    fraction = -previous_side / jnp.maximum(denominator, tolerance)
    intersection = previous_position + fraction * (current_position - previous_position)
    if lateral_axis is None:
        lateral = jnp.cross(jnp.asarray((0.0, 0.0, 1.0)), normal)
    else:
        lateral = lateral_axis
    lateral_norm = jnp.linalg.norm(lateral)
    lateral = lateral / jnp.maximum(lateral_norm, 1e-8)
    if up_axis is None:
        gate_up = jnp.cross(normal, lateral)
    else:
        gate_up = up_axis
    gate_up = gate_up / jnp.maximum(jnp.linalg.norm(gate_up), 1e-8)
    offset = intersection - center
    in_bounds = (jnp.abs(jnp.dot(offset, lateral)) <= half_extents[0] + tolerance) & (
        jnp.abs(jnp.dot(offset, gate_up)) <= half_extents[1] + tolerance
    )
    return (
        (lateral_norm > 1e-6)
        & (previous_side < -tolerance)
        & (current_side >= tolerance)
        & (denominator > tolerance)
        & in_bounds
    )


def project_reference(
    track: JaxTrack,
    position: chex.Array,
    forward: chex.Array,
    previous_index: chex.Array | None,
    window: int,
    previous_progress: chex.Array | None = None,
    previous_position: chex.Array | None = None,
    vehicle_up: chex.Array | None = None,
    reach_scale: float = 2.0,
    continuity_slack: float = 0.05,
) -> Projection:
    """Project onto a continuity-constrained 3-D road reference.

    Passing ``None`` performs a one-time global search.  Resets use that path so
    every configured spawn can initialize correctly.  Normal stepping supplies
    the previous segment, progress, and position.  Candidate arc-length changes
    must then agree with physically reachable tangent motion, preventing a close
    off-track branch or the seam from manufacturing metres of progress.
    """

    count = track.reference_points.shape[0]
    if previous_index is None:
        indices = jnp.arange(count, dtype=jnp.int32)
    else:
        offsets = jnp.arange(-window, window + 1, dtype=jnp.int32)
        indices = jnp.mod(previous_index.astype(jnp.int32) + offsets, count)
    next_indices = jnp.mod(indices + 1, count)
    starts = track.reference_points[indices]
    segments = track.reference_points[next_indices] - starts
    denom = jnp.maximum(jnp.sum(segments * segments, axis=-1), 1e-9)
    fractions = jnp.clip(jnp.sum((position - starts) * segments, axis=-1) / denom, 0.0, 1.0)
    candidates = starts + fractions[:, None] * segments
    squared_distance = jnp.sum((position - candidates) ** 2, axis=-1)
    candidate_progress = (
        track.cumulative_s[indices] + fractions * track.segment_lengths[indices]
    )
    continuity_valid = jnp.asarray(True)
    if (
        previous_progress is not None
        and previous_position is not None
        and previous_index is not None
    ):
        displacement = position - previous_position
        predicted_delta = jnp.dot(
            displacement,
            track.reference_tangents[previous_index.astype(jnp.int32)],
        )
        candidate_delta = (
            jnp.mod(candidate_progress - previous_progress + 0.5 * track.length, track.length)
            - 0.5 * track.length
        )
        maximum_error = continuity_slack + reach_scale * jnp.linalg.norm(displacement)
        reachable = jnp.abs(candidate_delta - predicted_delta) <= maximum_error

        # Projection onto a polyline is discontinuous at an outside corner: a
        # vehicle can move only millimetres while the closest point switches
        # from the end of one segment to a nonzero fraction of the next.  Test
        # an immediate-neighbour handoff against the shared junction rather
        # than the (discontinuous) candidate progress.  All non-adjacent
        # candidates retain the strict physical-reachability test above, so a
        # spatially close branch or overpass cannot manufacture progress.
        previous = previous_index.astype(jnp.int32)
        forward_index = jnp.mod(previous + 1, count)
        backward_index = jnp.mod(previous - 1, count)
        forward_handoff = indices == forward_index
        backward_handoff = indices == backward_index
        junction_progress = jnp.where(
            forward_handoff,
            track.cumulative_s[forward_index],
            track.cumulative_s[previous],
        )
        junction_delta = (
            jnp.mod(junction_progress - previous_progress + 0.5 * track.length, track.length)
            - 0.5 * track.length
        )
        junction_reachable = jnp.abs(junction_delta - predicted_delta) <= maximum_error
        adjacent_handoff = (forward_handoff | backward_handoff) & junction_reachable
        reachable = reachable | adjacent_handoff
        continuity_valid = jnp.any(reachable)
        reachable_cost = jnp.where(reachable, squared_distance, jnp.inf)
        fallback_cost = jnp.square(candidate_delta - predicted_delta) + 1e-3 * squared_distance
        choice = jnp.where(
            continuity_valid,
            jnp.argmin(reachable_cost),
            jnp.argmin(fallback_cost),
        )
    else:
        choice = jnp.argmin(squared_distance)
    index = indices[choice]
    fraction = fractions[choice]
    point = candidates[choice]
    tangent = track.reference_tangents[index]
    next_index = jnp.mod(index + 1, count)
    lateral = (1.0 - fraction) * track.reference_lateral_axes[index] + fraction * (
        track.reference_lateral_axes[next_index]
    )
    lateral = lateral - jnp.dot(lateral, tangent) * tangent
    lateral = lateral / jnp.maximum(jnp.linalg.norm(lateral), 1e-8)
    road_up = jnp.cross(tangent, lateral)
    road_up = road_up / jnp.maximum(jnp.linalg.norm(road_up), 1e-8)
    progress = candidate_progress[choice]

    error = position - point
    lateral_error = jnp.dot(error, lateral)
    vertical_error = jnp.dot(error, road_up)
    forward = forward / jnp.maximum(jnp.linalg.norm(forward), 1e-8)
    forward_tangent = jnp.dot(forward, tangent)
    forward_lateral = jnp.dot(forward, lateral)
    forward_up = jnp.dot(forward, road_up)
    heading_error = jnp.arctan2(forward_lateral, forward_tangent)
    pitch_error = jnp.arctan2(
        forward_up,
        jnp.sqrt(forward_tangent**2 + forward_lateral**2),
    )
    # TrackSpec normalizes widths to ``(left, right)`` for every point.  Keeping
    # that invariant here avoids tracing invalid scalar-index branches under
    # ``jit(vmap(...))``.
    width_value = track.widths[index]
    half_width = jnp.where(lateral_error >= 0, width_value[0], width_value[1])
    previous_tangent = track.reference_tangents[jnp.mod(index - 1, count)]
    following_tangent = track.reference_tangents[next_index]
    local_distance = 0.5 * (
        track.segment_lengths[jnp.mod(index - 1, count)] + track.segment_lengths[index]
    )
    curvature = jnp.dot(following_tangent - previous_tangent, lateral) / jnp.maximum(
        2.0 * local_distance, 1e-6
    )
    grade = jnp.arctan2(tangent[2], jnp.linalg.norm(tangent[:2]))
    bank = jnp.arctan2(lateral[2], road_up[2])
    distance = jnp.sqrt(squared_distance[choice])
    corridor_valid = (jnp.abs(lateral_error) <= 2.0 * jnp.maximum(half_width, 1e-3)) & (
        jnp.abs(vertical_error) <= jnp.maximum(1.0, 2.0 * half_width)
    )
    up_valid = jnp.asarray(True)
    if vehicle_up is not None:
        up_valid = jnp.dot(vehicle_up, road_up) > -0.25
    valid = continuity_valid & corridor_valid & up_valid
    return Projection(
        index=index,
        fraction=fraction,
        progress=progress,
        point=point,
        tangent=tangent,
        lateral_axis=lateral,
        up_axis=road_up,
        lateral_error=lateral_error,
        vertical_error=vertical_error,
        heading_error=heading_error,
        pitch_error=pitch_error,
        half_width=jnp.maximum(half_width, 1e-3),
        target_speed=track.target_speeds[index],
        curvature=curvature,
        grade=grade,
        bank=bank,
        distance=distance,
        continuity_valid=continuity_valid,
        valid=valid,
    )


def update_race_state(
    track: JaxTrack,
    projection: Projection,
    previous_progress: chex.Array,
    previous_unwrapped_progress: chex.Array,
    next_checkpoint: chex.Array,
    lap_count: chex.Array,
    lap_start_time: chex.Array,
    last_lap_time: chex.Array,
    best_lap_time: chex.Array,
    sim_time: chex.Array,
    control_timestep: float,
    previous_position: chex.Array | None = None,
    current_position: chex.Array | None = None,
    maximum_progress_distance: float | chex.Array | None = None,
    lap_armed: chex.Array = True,
    lap_valid: chex.Array = True,
    lap_offroad_exposure: chex.Array = 0.0,
    checkpoint_credit: chex.Array = 0.0,
    gate_eligible: chex.Array = True,
    unsafe: chex.Array = False,
    offroad_fraction: chex.Array = 0.0,
    lap_offroad_exposure_limit: float | chex.Array = 0.25,
) -> RaceUpdate:
    """Advance ordered checkpoints and lap timing.

    Supplying consecutive positions enables exact finite directed gates.  The
    progress-only path remains available for lightweight task-level callers.
    """

    length = track.length
    raw_delta = projection.progress - previous_progress
    projected_progress_delta = jnp.mod(raw_delta + 0.5 * length, length) - 0.5 * length
    if previous_position is not None and current_position is not None:
        displacement = current_position - previous_position
        distance = jnp.linalg.norm(displacement)
        tangent_progress = jnp.dot(displacement, projection.tangent)
        # Besides the exact displacement bound, retain the half-lap bound of a
        # wrapped projection delta.  This keeps one finite solver glitch from
        # exceeding the reward configuration's documented maximum-step bonus.
        maximum_progress = jnp.minimum(distance, 0.5 * length)
        if maximum_progress_distance is not None:
            maximum_progress = jnp.minimum(
                maximum_progress,
                jnp.asarray(maximum_progress_distance, dtype=distance.dtype),
            )
        progress_delta = jnp.clip(
            tangent_progress,
            -maximum_progress,
            maximum_progress,
        )
    else:
        progress_delta = projected_progress_delta
    progress_delta = jnp.where(projection.continuity_valid, progress_delta, 0.0)
    forward = progress_delta > 0.0
    unwrapped = previous_unwrapped_progress + progress_delta

    lap_armed = jnp.asarray(lap_armed, dtype=jnp.bool_)
    unsafe = jnp.asarray(unsafe, dtype=jnp.bool_)
    gate_eligible = (
        jnp.asarray(gate_eligible, dtype=jnp.bool_)
        & projection.valid
        & projection.continuity_valid
        & ~unsafe
    )
    lap_valid = jnp.asarray(lap_valid, dtype=jnp.bool_)
    exposure = jnp.asarray(lap_offroad_exposure, dtype=jnp.float32) + (
        jnp.clip(jnp.asarray(offroad_fraction, dtype=jnp.float32), 0.0, 1.0) * control_timestep
    )
    exposure_limit = jnp.asarray(lap_offroad_exposure_limit, dtype=jnp.float32)
    attempt_valid = (
        lap_valid
        & projection.valid
        & projection.continuity_valid
        & ~unsafe
        & (exposure <= exposure_limit)
    )
    lap_invalidated = lap_valid & ~attempt_valid

    num_checkpoints = track.checkpoint_s.shape[0]
    use_gates = previous_position is not None and current_position is not None
    if num_checkpoints:
        safe_checkpoint = jnp.minimum(next_checkpoint, num_checkpoints - 1)
        if use_gates:
            crossed_checkpoint = (
                gate_eligible
                & (next_checkpoint < num_checkpoints)
                & crosses_gate(
                    track.checkpoint_centers[safe_checkpoint],
                    track.checkpoint_normals[safe_checkpoint],
                    track.checkpoint_half_extents[safe_checkpoint],
                    previous_position,
                    current_position,
                    track.checkpoint_lateral_axes[safe_checkpoint],
                    track.checkpoint_up_axes[safe_checkpoint],
                )
            )
        else:
            checkpoint_target = track.checkpoint_s[safe_checkpoint]
            crossed_checkpoint = (
                gate_eligible
                & (next_checkpoint < num_checkpoints)
                & forward
                & (previous_progress <= checkpoint_target)
                & (projection.progress >= checkpoint_target)
                & (previous_progress <= projection.progress)
            )
    else:
        crossed_checkpoint = jnp.asarray(False)
    advanced_checkpoint = next_checkpoint + crossed_checkpoint.astype(jnp.int32)

    if use_gates:
        crossed_start = gate_eligible & crosses_gate(
            track.start_gate_center,
            track.start_gate_normal,
            track.start_gate_half_extents,
            previous_position,
            current_position,
            track.start_gate_lateral_axis,
            track.start_gate_up_axis,
        )
    else:
        crossed_start = (
            gate_eligible
            & forward
            & (previous_progress > 0.75 * length)
            & (projection.progress < 0.25 * length)
        )
    # Ordered checkpoint shaping is normally a telescoping event potential.  A
    # clean checkpoint adds one unit; invalidating or abandoning an *armed*
    # attempt claws all outstanding credit back immediately.  A deferred
    # authored sector is deliberately different: before it reaches the start
    # boundary, a safe crossing of its phase-initialized next checkpoint is a
    # one-shot local curriculum success.  It advances ``next_checkpoint`` (so
    # gate oscillation cannot replay it), but cannot complete a lap because it
    # is neither armed nor officially valid.
    checkpoint_credit = jnp.asarray(checkpoint_credit, dtype=jnp.float32)
    deferred_sector = ~lap_armed & ~lap_valid
    deferred_sector_valid = (
        deferred_sector
        & projection.valid
        & projection.continuity_valid
        & ~unsafe
        & (exposure <= exposure_limit)
    )
    rewardable_checkpoint = crossed_checkpoint & (attempt_valid | deferred_sector_valid)
    tentative_credit = checkpoint_credit + rewardable_checkpoint.astype(jnp.float32)
    checkpoint_progress_delta = rewardable_checkpoint.astype(jnp.float32)
    checkpoint_progress_delta = jnp.where(
        lap_invalidated,
        checkpoint_progress_delta - tentative_credit,
        checkpoint_progress_delta,
    )
    retained_credit = jnp.where(lap_invalidated, 0.0, tentative_credit)

    # A road-randomized episode may begin after one or more checkpoints.  Its
    # first forward start crossing establishes a complete-lap boundary but can
    # never turn the partial initial circuit into a lap.  A clean start also
    # restores validity for the newly opened full-lap attempt.
    lap_completed = (
        crossed_start & lap_armed & attempt_valid & (advanced_checkpoint >= num_checkpoints)
    )
    abandoned_attempt = crossed_start & ~lap_completed
    # Local sector credit is retained when the first start crossing transitions
    # into an official full-lap attempt.  Only an already armed attempt is a
    # premature official attempt whose potential must be clawed back.
    abandoned_armed_attempt = abandoned_attempt & lap_armed
    checkpoint_progress_delta = jnp.where(
        abandoned_armed_attempt,
        checkpoint_progress_delta - retained_credit,
        checkpoint_progress_delta,
    )
    new_checkpoint_credit = jnp.where(crossed_start, 0.0, retained_credit)
    start_armed = crossed_start & ~lap_armed
    new_lap_armed = lap_armed | crossed_start
    new_lap_valid = jnp.where(crossed_start, True, attempt_valid)
    new_lap_offroad_exposure = jnp.where(crossed_start, 0.0, exposure)
    new_lap_count = lap_count + lap_completed.astype(jnp.int32)
    completion_time = sim_time + control_timestep
    completed_lap_time = completion_time - lap_start_time
    new_last_lap = jnp.where(lap_completed, completed_lap_time, last_lap_time)
    new_best_lap = jnp.where(
        lap_completed,
        jnp.minimum(best_lap_time, completed_lap_time),
        best_lap_time,
    )
    # A premature forward crossing begins a fresh ordered attempt without
    # incrementing the lap counter.
    new_lap_start = jnp.where(crossed_start, completion_time, lap_start_time)
    new_next_checkpoint = jnp.where(
        crossed_start,
        jnp.asarray(0, dtype=jnp.int32),
        advanced_checkpoint,
    )
    return RaceUpdate(
        projection=projection,
        progress_delta=progress_delta,
        projected_progress_delta=projected_progress_delta,
        unwrapped_progress=unwrapped,
        next_checkpoint=new_next_checkpoint,
        lap_count=new_lap_count,
        lap_armed=new_lap_armed,
        lap_start_time=new_lap_start,
        last_lap_time=new_last_lap,
        best_lap_time=new_best_lap,
        lap_completed=lap_completed,
        checkpoint_crossed=crossed_checkpoint,
        checkpoint_progress_delta=checkpoint_progress_delta,
        checkpoint_credit=new_checkpoint_credit,
        start_armed=start_armed,
        lap_valid=new_lap_valid,
        lap_invalidated=lap_invalidated,
        lap_offroad_exposure=new_lap_offroad_exposure,
    )


def sample_surface(track: JaxTrack, xy: chex.Array) -> tuple[chex.Array, ...]:
    """Nearest-sample surface label and physical coefficients at world XY."""

    shape = jnp.asarray(track.surface_labels.shape, dtype=jnp.float32)
    span = jnp.maximum(track.xy_max - track.xy_min, 1e-6)
    uv = (xy - track.xy_min) / span
    inside = jnp.all((uv >= 0.0) & (uv <= 1.0))
    column = jnp.clip(jnp.rint(uv[0] * (shape[1] - 1)), 0, shape[1] - 1).astype(jnp.int32)
    row = jnp.clip(jnp.rint(uv[1] * (shape[0] - 1)), 0, shape[0] - 1).astype(jnp.int32)
    surface_id = track.surface_labels[row, column].astype(jnp.int32)
    surface_id = jnp.where(inside, surface_id, track.offroad_surface_ids[0])
    max_surface = track.traction.shape[0] - 1
    lookup_id = jnp.clip(surface_id, 0, max_surface)
    offroad = jnp.any(surface_id == track.offroad_surface_ids)
    return (
        surface_id,
        track.traction[lookup_id],
        track.rolling_resistance[lookup_id],
        offroad,
    )


def credited_progress_delta(
    race: RaceUpdate,
    offroad_fraction: chex.Array,
) -> chex.Array:
    """Return locally safe signed progress for one transition.

    Whole-attempt validity deliberately does not gate dense progress.  A car
    that rejoins after invalidating its current lap must receive a learning
    signal for safe forward recovery.  ``lap_valid`` continues to gate ordered
    checkpoint credit and lap completion in :func:`update_race_state`.
    """

    positive_progress_allowed = (
        race.projection.continuity_valid
        & race.projection.valid
        & (jnp.abs(race.projection.lateral_error) <= race.projection.half_width)
        & (jnp.abs(race.projection.heading_error) < 0.5 * jnp.pi)
        & (offroad_fraction <= 0.0)
    )
    return jnp.where(
        (race.progress_delta > 0.0) & ~positive_progress_allowed,
        0.0,
        race.progress_delta,
    )


def bounded_frenet_error_costs(projection: Projection) -> tuple[chex.Array, chex.Array]:
    """Return bounded lateral and heading costs for potential-based shaping.

    The lateral cost reaches one at the authored corridor boundary.  The
    heading cost reaches one at 90 degrees, matching the point beyond which
    positive progress is no longer credited.  Squaring keeps both costs smooth
    around the reference line, while clipping gives each improvement component
    a static single-step bound.
    """

    normalized_lateral = projection.lateral_error / jnp.maximum(projection.half_width, 1e-3)
    normalized_heading = projection.heading_error / (0.5 * jnp.pi)
    return (
        jnp.clip(normalized_lateral**2, 0.0, 1.0),
        jnp.clip(normalized_heading**2, 0.0, 1.0),
    )


def lap_time_reward_score(
    track: JaxTrack,
    last_lap_time: chex.Array,
    lap_completed: chex.Array,
    reward_config: RewardConfig,
    episode_config: EpisodeConfig,
) -> chex.Array:
    """Return the bounded lap-time multiplier for a completed valid lap."""

    if reward_config.lap_time_mode == "reference_ratio":
        reference_time = jnp.sum(track.segment_lengths / jnp.maximum(track.target_speeds, 1e-6))
        score = jnp.clip(
            reference_time / jnp.maximum(last_lap_time, 1e-6),
            0.0,
            REFERENCE_LAP_TIME_RATIO_CAP,
        )
    elif reward_config.lap_time_mode == "average_speed":
        average_speed = track.length / jnp.maximum(last_lap_time, 1e-6)
        score = jnp.clip(
            average_speed / reward_config.lap_speed_normalization,
            0.0,
            1.0,
        )
    else:
        score = 1.0 - jnp.clip(
            last_lap_time / episode_config.duration_seconds,
            0.0,
            1.0,
        )
    return jnp.where(lap_completed, score, 0.0)


def reward_terms(
    *,
    track: JaxTrack,
    race: RaceUpdate,
    reward_config: RewardConfig,
    episode_config: EpisodeConfig,
    control_timestep: float,
    action: chex.Array,
    previous_action: chex.Array,
    velocity: chex.Array,
    previous_velocity: chex.Array,
    speed: chex.Array,
    slip: chex.Array,
    offroad_fraction: chex.Array,
    collision: chex.Array,
    rollover: chex.Array,
    sustained_offroad: chex.Array = False,
    unrecoverable: chex.Array = False,
    previous_acceleration: chex.Array | None = None,
    track_speed: chex.Array | None = None,
    previous_lateral_error_cost: chex.Array | None = None,
    previous_heading_error_cost: chex.Array | None = None,
) -> RewardTerms:
    """Compute signed reward components with safe lap-time semantics."""

    length = jnp.maximum(track.length, 1e-6)
    if track_speed is None:
        track_speed = speed
    credited_delta = credited_progress_delta(race, offroad_fraction)
    # Defense in depth for direct callers that construct ``RaceUpdate`` instead
    # of using ``update_race_state``.  The latter already enforces this wrapped
    # half-lap maximum from physical displacement.
    signed_progress = jnp.clip(credited_delta / length, -0.5, 0.5)
    normalized_lateral = race.projection.lateral_error / race.projection.half_width
    lateral_boundary_cost = (
        jnp.maximum(
            (jnp.abs(normalized_lateral) - reward_config.cross_track_deadzone_fraction)
            / (1.0 - reward_config.cross_track_deadzone_fraction),
            0.0,
        )
        ** 2
    )
    normalized_heading = race.projection.heading_error / jnp.pi
    lateral_error_cost, heading_error_cost = bounded_frenet_error_costs(race.projection)
    if previous_lateral_error_cost is None:
        previous_lateral_error_cost = lateral_error_cost
    if previous_heading_error_cost is None:
        previous_heading_error_cost = heading_error_cost
    # A continuity failure can otherwise turn a branch jump into correction
    # credit.  Holding the previous potential makes the component exactly zero
    # and lets the next valid projection resume from the last credible state.
    lateral_error_cost = jnp.where(
        race.projection.continuity_valid,
        lateral_error_cost,
        previous_lateral_error_cost,
    )
    heading_error_cost = jnp.where(
        race.projection.continuity_valid,
        heading_error_cost,
        previous_heading_error_cost,
    )
    target_speed = jnp.maximum(race.projection.target_speed, 0.5)
    normalized_speed_error = (track_speed - race.projection.target_speed) / target_speed
    lap_time_score = lap_time_reward_score(
        track,
        race.last_lap_time,
        race.lap_completed,
        reward_config,
        episode_config,
    )
    action_delta = action - previous_action
    acceleration = (velocity - previous_velocity) / control_timestep
    if previous_acceleration is None:
        previous_acceleration = jnp.zeros_like(acceleration)
    jerk = (acceleration - previous_acceleration) / control_timestep
    normalized_jerk = jnp.minimum(
        jnp.sum((jerk / reward_config.jerk_scale) ** 2),
        reward_config.jerk_clip,
    )
    configured_stall_speed = jnp.asarray(reward_config.stall_speed, dtype=jnp.float32)
    stall_speed = jnp.where(
        configured_stall_speed > 0.0,
        configured_stall_speed,
        jnp.asarray(episode_config.minimum_progress_speed, dtype=jnp.float32),
    )
    stall_deficit = jnp.where(
        stall_speed > 0.0,
        jnp.clip((stall_speed - track_speed) / jnp.maximum(stall_speed, 1e-6), 0.0, 1.0),
        0.0,
    )

    # Terminal causes use the same deterministic precedence as StepInfo.  This
    # prevents two simultaneous safety detectors from stacking impulses while
    # still guaranteeing one dominant penalty for every unsafe transition.
    collision_terminal = jnp.asarray(collision, dtype=jnp.bool_)
    rollover_terminal = ~collision_terminal & jnp.asarray(rollover, dtype=jnp.bool_)
    offroad_terminal = (
        ~collision_terminal
        & ~rollover_terminal
        & jnp.asarray(sustained_offroad, dtype=jnp.bool_)
    )
    unrecoverable_terminal = (
        ~collision_terminal
        & ~rollover_terminal
        & ~offroad_terminal
        & jnp.asarray(unrecoverable, dtype=jnp.bool_)
    )
    unsafe_terminal = (
        collision_terminal | rollover_terminal | offroad_terminal | unrecoverable_terminal
    )

    def mask_positive_on_unsafe(value: chex.Array) -> chex.Array:
        return jnp.where(unsafe_terminal, jnp.minimum(value, 0.0), value)

    progress_term = mask_positive_on_unsafe(reward_config.progress * signed_progress)
    lateral_improvement_term = mask_positive_on_unsafe(
        reward_config.lateral_error_improvement
        * (previous_lateral_error_cost - lateral_error_cost)
    )
    heading_improvement_term = mask_positive_on_unsafe(
        reward_config.heading_error_improvement
        * (previous_heading_error_cost - heading_error_cost)
    )
    checkpoint_weight = reward_config.checkpoint_progress
    if reward_config.normalize_checkpoint_progress:
        checkpoint_weight /= max(int(track.checkpoint_centers.shape[0]), 1)
    checkpoint_progress_term = mask_positive_on_unsafe(
        checkpoint_weight * race.checkpoint_progress_delta
    )
    lap_arming_term = mask_positive_on_unsafe(reward_config.lap_arming * race.start_armed)
    lap_completion_term = mask_positive_on_unsafe(
        reward_config.lap_completion * race.lap_completed
    )
    lap_time_term = mask_positive_on_unsafe(reward_config.lap_time * lap_time_score)

    return RewardTerms(
        progress=progress_term,
        cross_track=-reward_config.cross_track
        * jnp.minimum(lateral_boundary_cost, reward_config.cross_track_cost_clip)
        * control_timestep,
        heading=-reward_config.heading * normalized_heading**2 * control_timestep,
        lateral_error_improvement=lateral_improvement_term,
        heading_error_improvement=heading_improvement_term,
        speed_tracking=-reward_config.speed_tracking
        * normalized_speed_error**2
        * control_timestep,
        lap_completion=lap_completion_term,
        lap_time=lap_time_term,
        offroad=(
            -reward_config.offroad * offroad_fraction * control_timestep
            - reward_config.offroad_termination * offroad_terminal
        ),
        reverse=-reward_config.reverse
        * jnp.clip(jnp.maximum(-track_speed, 0.0), 0.0, 1.0)
        * control_timestep,
        stall=-reward_config.stall * stall_deficit**2 * control_timestep,
        slip=-reward_config.slip
        * jnp.minimum(slip**2, reward_config.slip_cost_clip)
        * control_timestep,
        action_rate=-reward_config.action_rate * jnp.sum(action_delta**2),
        jerk=-reward_config.jerk * normalized_jerk * control_timestep,
        collision=-reward_config.collision * collision_terminal,
        rollover=-reward_config.rollover * rollover_terminal,
        unrecoverable=-reward_config.unrecoverable * unrecoverable_terminal,
        checkpoint_progress=checkpoint_progress_term,
        lap_arming=lap_arming_term,
        lap_invalidation=-reward_config.lap_invalidation * race.lap_invalidated,
    )


def make_jax_track(track: Any) -> JaxTrack:
    """Adapt a public TrackSpec/TrackArrays object to the compiled representation.

    The track package deliberately owns disk formats.  This small adapter accepts
    its stable public attributes and keeps the environment independent of parsing.
    """

    arrays = getattr(track, "arrays", track)
    if hasattr(arrays, "to_numpy"):
        arrays = arrays.to_numpy()

    def value(*names: str) -> Any:
        for name in names:
            if hasattr(arrays, name):
                return getattr(arrays, name)
            if hasattr(track, name):
                return getattr(track, name)
        raise AttributeError(f"track is missing required field; tried {names}")

    points = jnp.asarray(value("reference_points", "reference_line_points"), dtype=jnp.float32)
    cumulative = jnp.asarray(
        value("reference_cumulative_s", "cumulative_s", "reference_s"),
        dtype=jnp.float32,
    )
    try:
        segments = jnp.asarray(
            value("reference_segment_lengths", "segment_lengths"), dtype=jnp.float32
        )
    except AttributeError:
        segments = jnp.linalg.norm(jnp.roll(points, -1, axis=0) - points, axis=-1)
    try:
        tangents = jnp.asarray(value("reference_tangents", "tangents"), dtype=jnp.float32)
        lateral_axes = jnp.asarray(
            value("reference_lateral_axes", "lateral_axes"), dtype=jnp.float32
        )
        up_axes = jnp.asarray(value("reference_up_axes", "up_axes"), dtype=jnp.float32)
    except AttributeError:
        tangents = (jnp.roll(points, -1, axis=0) - points) / jnp.maximum(
            segments[:, None], 1e-8
        )
        world_up = jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0)), tangents.shape)
        lateral_axes = jnp.cross(world_up, tangents)
        lateral_axes = lateral_axes / jnp.maximum(
            jnp.linalg.norm(lateral_axes, axis=-1, keepdims=True), 1e-8
        )
        up_axes = jnp.cross(tangents, lateral_axes)
    widths = jnp.asarray(value("widths", "reference_widths"), dtype=jnp.float32)
    targets = jnp.asarray(value("target_speeds", "reference_target_speeds"), dtype=jnp.float32)
    start_gate_center = jnp.asarray(value("start_gate_center"), dtype=jnp.float32)
    start_gate_normal = jnp.asarray(value("start_gate_normal"), dtype=jnp.float32)
    try:
        start_gate_lateral = jnp.asarray(value("start_gate_lateral_axis"), dtype=jnp.float32)
        start_gate_up = jnp.asarray(value("start_gate_up_axis"), dtype=jnp.float32)
    except AttributeError:
        start_gate_lateral = jnp.cross(jnp.asarray((0.0, 0.0, 1.0)), start_gate_normal)
        start_gate_lateral /= jnp.maximum(jnp.linalg.norm(start_gate_lateral), 1e-8)
        start_gate_up = jnp.cross(start_gate_normal, start_gate_lateral)
    start_gate_half_extents = jnp.asarray(value("start_gate_half_extents"), dtype=jnp.float32)
    checkpoint_centers = jnp.asarray(value("checkpoint_centers"), dtype=jnp.float32)
    checkpoint_normals = jnp.asarray(value("checkpoint_normals"), dtype=jnp.float32)
    try:
        checkpoint_lateral = jnp.asarray(value("checkpoint_lateral_axes"), dtype=jnp.float32)
        checkpoint_up = jnp.asarray(value("checkpoint_up_axes"), dtype=jnp.float32)
    except AttributeError:
        checkpoint_lateral = jnp.cross(
            jnp.broadcast_to(jnp.asarray((0.0, 0.0, 1.0)), checkpoint_normals.shape),
            checkpoint_normals,
        )
        checkpoint_lateral /= jnp.maximum(
            jnp.linalg.norm(checkpoint_lateral, axis=-1, keepdims=True), 1e-8
        )
        checkpoint_up = jnp.cross(checkpoint_normals, checkpoint_lateral)
    checkpoint_half_extents = jnp.asarray(value("checkpoint_half_extents"), dtype=jnp.float32)
    checkpoints = jnp.asarray(value("checkpoint_s"), dtype=jnp.float32)
    labels = jnp.asarray(value("surface_labels"), dtype=jnp.int32)
    try:
        bounds_xy = jnp.asarray(value("bounds_xy"), dtype=jnp.float32)
        xy_min = bounds_xy[:, 0]
        xy_max = bounds_xy[:, 1]
    except AttributeError:
        xy_min = jnp.asarray(value("xy_min", "world_xy_min"), dtype=jnp.float32)
        xy_max = jnp.asarray(value("xy_max", "world_xy_max"), dtype=jnp.float32)
    traction = jnp.asarray(value("traction", "surface_traction"), dtype=jnp.float32)
    resistance = jnp.asarray(
        value("rolling_resistance", "surface_rolling_resistance"), dtype=jnp.float32
    )
    try:
        offroad_ids = jnp.asarray(value("offroad_surface_ids"), dtype=jnp.int32)
    except AttributeError:
        offroad_mask = jnp.asarray(value("surface_off_track"), dtype=jnp.bool_)
        # Static padding keeps the shape compile-time fixed.  Repeated IDs are
        # harmless for membership checks and avoid dynamic-size ``where``.
        ids = jnp.arange(offroad_mask.shape[0], dtype=jnp.int32)
        fallback = jnp.argmax(offroad_mask.astype(jnp.int32))
        offroad_ids = jnp.where(offroad_mask, ids, fallback)
    return JaxTrack(
        reference_points=points,
        cumulative_s=cumulative,
        segment_lengths=segments,
        reference_tangents=tangents,
        reference_lateral_axes=lateral_axes,
        reference_up_axes=up_axes,
        widths=widths,
        target_speeds=targets,
        start_gate_center=start_gate_center,
        start_gate_normal=start_gate_normal,
        start_gate_lateral_axis=start_gate_lateral,
        start_gate_up_axis=start_gate_up,
        start_gate_half_extents=start_gate_half_extents,
        checkpoint_centers=checkpoint_centers,
        checkpoint_normals=checkpoint_normals,
        checkpoint_lateral_axes=checkpoint_lateral,
        checkpoint_up_axes=checkpoint_up,
        checkpoint_half_extents=checkpoint_half_extents,
        checkpoint_s=checkpoints,
        surface_labels=labels,
        xy_min=xy_min,
        xy_max=xy_max,
        traction=traction,
        rolling_resistance=resistance,
        offroad_surface_ids=offroad_ids,
    )

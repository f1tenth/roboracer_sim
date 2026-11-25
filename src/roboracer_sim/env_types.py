"""JAX-compatible state and telemetry types used by RoboRacer environments."""

from __future__ import annotations

from enum import IntEnum
from typing import Any

import chex
from flax import struct


class TerminationCode(IntEnum):
    """Machine-readable early-termination cause returned in ``StepInfo``."""

    NONE = 0
    COLLISION = 1
    ROLLOVER = 2
    SUSTAINED_OFFROAD = 3
    UNRECOVERABLE = 4


class TruncationCode(IntEnum):
    """Machine-readable non-failure episode boundary."""

    NONE = 0
    TIME_LIMIT = 1


@struct.dataclass
class RewardTerms:
    """Signed, already-weighted reward components for one control step."""

    progress: chex.Array
    cross_track: chex.Array
    heading: chex.Array
    lateral_error_improvement: chex.Array
    heading_error_improvement: chex.Array
    speed_tracking: chex.Array
    lap_completion: chex.Array
    lap_time: chex.Array
    offroad: chex.Array
    reverse: chex.Array
    stall: chex.Array
    slip: chex.Array
    action_rate: chex.Array
    jerk: chex.Array
    collision: chex.Array
    rollover: chex.Array
    unrecoverable: chex.Array
    checkpoint_progress: chex.Array = 0.0
    lap_arming: chex.Array = 0.0
    lap_invalidation: chex.Array = 0.0

    def total(self) -> chex.Array:
        values = (
            self.progress,
            self.cross_track,
            self.heading,
            self.lateral_error_improvement,
            self.heading_error_improvement,
            self.speed_tracking,
            self.lap_completion,
            self.lap_time,
            self.offroad,
            self.reverse,
            self.stall,
            self.slip,
            self.action_rate,
            self.jerk,
            self.collision,
            self.rollover,
            self.unrecoverable,
            self.checkpoint_progress,
            self.lap_arming,
            self.lap_invalidation,
        )
        result = values[0]
        for value in values[1:]:
            result = result + value
        return result


@struct.dataclass
class StepInfo:
    """Fixed-shape environment telemetry returned by every step."""

    terminated: chex.Array
    truncated: chex.Array
    termination_code: chex.Array
    truncation_code: chex.Array
    collision: chex.Array
    rollover: chex.Array
    unrecoverable: chex.Array
    offroad: chex.Array
    offroad_event: chex.Array
    surface_id: chex.Array
    wheel_surface_ids: chex.Array
    surface_traction: chex.Array
    surface_rolling_resistance: chex.Array
    progress: chex.Array
    progress_delta: chex.Array
    projected_progress_delta: chex.Array
    credited_progress_delta: chex.Array
    offroad_fraction: chex.Array
    projection_continuity_valid: chex.Array
    projection_valid: chex.Array
    lateral_error: chex.Array
    vertical_error: chex.Array
    heading_error: chex.Array
    pitch_error: chex.Array
    speed: chex.Array
    track_speed: chex.Array
    target_speed: chex.Array
    slip: chex.Array
    lap_count: chex.Array
    current_lap_time: chex.Array
    last_lap_time: chex.Array
    best_lap_time: chex.Array
    lap_completed: chex.Array
    rewards: RewardTerms
    checkpoint_crossed: chex.Array = False
    checkpoint_progress_delta: chex.Array = 0.0
    start_armed: chex.Array = False
    lap_valid: chex.Array = True
    lap_invalidated: chex.Array = False
    lap_offroad_exposure: chex.Array = 0.0
    # The 2-D lidar's ranges (metres, ``num_beams``) when ``EnvConfig.lidar``
    # is enabled; empty when it is off.
    lidar_scan: chex.Array = None
    # Where that scan was taken: world ``(x, y, heading, z)`` of the lidar.
    lidar_pose: chex.Array = None


@struct.dataclass
class EnvState:
    """Immutable functional state shared by MJX and fixed-batch MJX-Warp."""

    data: Any
    step: chex.Array
    previous_action: chex.Array
    previous_velocity: chex.Array
    previous_acceleration: chex.Array
    previous_position: chex.Array
    previous_lateral_error_cost: chex.Array
    previous_heading_error_cost: chex.Array
    reference_index: chex.Array
    progress: chex.Array
    unwrapped_progress: chex.Array
    next_checkpoint: chex.Array
    lap_count: chex.Array
    lap_armed: chex.Array
    lap_start_time: chex.Array
    last_lap_time: chex.Array
    best_lap_time: chex.Array
    offroad_time: chex.Array
    done: chex.Array
    checkpoint_credit: chex.Array = 0
    lap_valid: chex.Array = True
    lap_offroad_exposure: chex.Array = 0.0


@struct.dataclass
class AutoResetInfo:
    """Step telemetry plus the terminal transition retained across autoreset."""

    step_info: StepInfo
    final_observation: chex.Array
    final_state: EnvState
    autoreset: chex.Array


@struct.dataclass
class VisionObservation:
    """Batched Warp image observation and compact proprioception."""

    rgb: Any = None
    depth: Any = None
    proprioception: Any = None


# Backward-compatible import name.  Warp now returns the same public EnvState
# type as MJX; its leaves simply carry one fixed leading native-world axis.
WarpBatchState = EnvState

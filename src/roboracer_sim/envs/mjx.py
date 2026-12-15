"""Pure, vmappable MuJoCo-MJX racing environment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from ..config import EnvConfig
from ..env_types import EnvState, StepInfo, TerminationCode, TruncationCode
from ..model import (
    action_to_physical,
    load_mujoco_model,
    physical_action_to_normalized,
    resolve_model_ids,
)
from ..racing import (
    JaxTrack,
    bounded_frenet_error_costs,
    credited_progress_delta,
    initial_race_task_state,
    make_jax_track,
    project_reference,
    quaternion_to_matrix,
    reward_terms,
    sample_surface,
    update_race_state,
)
from ..tracks import TrackSpec, load_track

TERMINATION_NONE = int(TerminationCode.NONE)
TERMINATION_COLLISION = int(TerminationCode.COLLISION)
TERMINATION_ROLLOVER = int(TerminationCode.ROLLOVER)
TERMINATION_OFFROAD = int(TerminationCode.SUSTAINED_OFFROAD)
TERMINATION_UNRECOVERABLE = int(TerminationCode.UNRECOVERABLE)
TRUNCATION_NONE = int(TruncationCode.NONE)
TRUNCATION_TIME_LIMIT = int(TruncationCode.TIME_LIMIT)


@dataclass(frozen=True, slots=True)
class _JointAddresses:
    qpos: tuple[int, ...]
    qvel: tuple[int, ...]
    wheel_qvel: tuple[int, ...]


def _joint_addresses(model: mujoco.MjModel, model_ids: Any) -> _JointAddresses:
    position_joints = (
        model_ids.steering_command_joint,
        *model_ids.steering_joints,
        *model_ids.suspension_joints,
    )
    velocity_joints = (
        *position_joints,
        *model_ids.wheel_joints,
    )
    return _JointAddresses(
        # Wheel hinge angles grow without bound and are not observable features;
        # their angular velocities below carry the useful wheel state.
        qpos=tuple(int(model.jnt_qposadr[index]) for index in position_joints),
        qvel=tuple(int(model.jnt_dofadr[index]) for index in velocity_joints),
        wheel_qvel=tuple(int(model.jnt_dofadr[index]) for index in model_ids.wheel_joints),
    )


def _tree_select(predicate: jax.Array, when_true: Any, when_false: Any) -> Any:
    """Select between identically-shaped PyTrees using one scalar predicate."""

    return jax.tree.map(
        lambda true, false: jnp.where(predicate, true, false),
        when_true,
        when_false,
    )


def wall_cells(heights: np.ndarray, wall_height: float) -> np.ndarray:
    """Heightfield cells on or beside a wall.

    A wall cell stands more than ``wall_height`` above its lowest neighbour.
    The cells around it (the floor at its foot) are marked too, so a contact
    on the wall face is found whichever side of it the point falls.
    """

    def windows(values: np.ndarray) -> list[np.ndarray]:
        padded = np.pad(values, 1, mode="edge")
        rows, columns = values.shape
        return [padded[r : r + rows, c : c + columns] for r in range(3) for c in range(3)]

    heights = np.asarray(heights, dtype=np.float64)
    wall = heights - np.min(windows(heights), axis=0) > wall_height
    return np.any(windows(wall), axis=0)


def _rotation_matrix_to_quaternion_wxyz(rotation: jax.Array) -> jax.Array:
    """Convert a proper rotation matrix to a finite normalized wxyz quaternion.

    Selecting the trace or largest-diagonal branch avoids the cancellation of
    the common square-root-only formula near 180-degree yaw.  ``lax.switch`` is
    safe under both ``jit`` and ``vmap``; guarded denominators keep all staged
    branches finite even though only one result is selected.
    """

    matrix = jnp.asarray(rotation, dtype=jnp.float32)
    trace = jnp.trace(matrix)
    diagonal = jnp.diag(matrix)
    branch = jnp.where(trace > 0.0, 0, 1 + jnp.argmax(diagonal)).astype(jnp.int32)

    def trace_case(value: jax.Array) -> jax.Array:
        scale = 2.0 * jnp.sqrt(jnp.maximum(1.0 + jnp.trace(value), 1e-12))
        return jnp.asarray(
            (
                0.25 * scale,
                (value[2, 1] - value[1, 2]) / scale,
                (value[0, 2] - value[2, 0]) / scale,
                (value[1, 0] - value[0, 1]) / scale,
            ),
            dtype=jnp.float32,
        )

    def x_case(value: jax.Array) -> jax.Array:
        scale = 2.0 * jnp.sqrt(
            jnp.maximum(1.0 + value[0, 0] - value[1, 1] - value[2, 2], 1e-12)
        )
        return jnp.asarray(
            (
                (value[2, 1] - value[1, 2]) / scale,
                0.25 * scale,
                (value[0, 1] + value[1, 0]) / scale,
                (value[0, 2] + value[2, 0]) / scale,
            ),
            dtype=jnp.float32,
        )

    def y_case(value: jax.Array) -> jax.Array:
        scale = 2.0 * jnp.sqrt(
            jnp.maximum(1.0 + value[1, 1] - value[0, 0] - value[2, 2], 1e-12)
        )
        return jnp.asarray(
            (
                (value[0, 2] - value[2, 0]) / scale,
                (value[0, 1] + value[1, 0]) / scale,
                0.25 * scale,
                (value[1, 2] + value[2, 1]) / scale,
            ),
            dtype=jnp.float32,
        )

    def z_case(value: jax.Array) -> jax.Array:
        scale = 2.0 * jnp.sqrt(
            jnp.maximum(1.0 + value[2, 2] - value[0, 0] - value[1, 1], 1e-12)
        )
        return jnp.asarray(
            (
                (value[1, 0] - value[0, 1]) / scale,
                (value[0, 2] + value[2, 0]) / scale,
                (value[1, 2] + value[2, 1]) / scale,
                0.25 * scale,
            ),
            dtype=jnp.float32,
        )

    quaternion = jax.lax.switch(
        branch,
        (trace_case, x_case, y_case, z_case),
        matrix,
    )
    quaternion /= jnp.maximum(jnp.linalg.norm(quaternion), 1e-8)
    return jnp.where(quaternion[0] < 0.0, -quaternion, quaternion)


def _maximum_lateral_wheel_extent(
    wheel_offsets_xy: np.ndarray,
    heading_range: tuple[float, float],
) -> float:
    """Return exact worst wheel-center support over a closed heading interval."""

    lower, upper = heading_range
    maximum = 0.0
    for longitudinal, lateral in np.asarray(wheel_offsets_xy, dtype=np.float64):
        candidates = [lower, upper]
        stationary = float(np.arctan2(longitudinal, lateral))
        for turn in range(-2, 3):
            angle = stationary + turn * np.pi
            if lower <= angle <= upper:
                candidates.append(angle)
        values = [
            abs(longitudinal * np.sin(angle) + lateral * np.cos(angle)) for angle in candidates
        ]
        maximum = max(maximum, *values)
    return float(maximum)


class MjxRacingEnv:
    """Single-world functional state environment designed for ``jit(vmap)``.

    A track and model are static for the lifetime of the instance.  Per-world
    mutable data lives exclusively in :class:`~roboracer_sim.EnvState`, making
    the public ``reset`` and ``step`` methods safe to transform directly.
    """

    action_size = 2

    def __init__(
        self,
        config: EnvConfig,
        track: TrackSpec | None = None,
        *,
        minimum_collision_heightfield_spacing: float = 0.0,
    ):
        if config.resolved_backend != "mjx" or config.observation.mode != "state":
            raise ValueError("MjxRacingEnv requires MJX state observations")
        self.config = config
        self.track_spec = track or (
            load_track(
                config.track.track,
                search_paths=config.track.search_paths,
                props=config.track.props,
            )
        )
        track_arrays = self.track_spec.to_numpy()
        authored_spawn_index = config.reset.authored_spawn_index
        if (
            authored_spawn_index is not None
            and authored_spawn_index >= track_arrays.spawn_positions.shape[0]
        ):
            raise ValueError(
                f"authored_spawn_index {authored_spawn_index} is out of range for "
                f"track {self.track_spec.track_id!r} with "
                f"{track_arrays.spawn_positions.shape[0]} spawns"
            )
        if config.reset.mode == "road_randomized":
            half_wheelbase = 0.5 * config.vehicle.wheelbase
            half_track_width = 0.5 * config.vehicle.track_width
            nominal_wheel_offsets = np.asarray(
                (
                    (half_wheelbase, half_track_width),
                    (half_wheelbase, -half_track_width),
                    (-half_wheelbase, half_track_width),
                    (-half_wheelbase, -half_track_width),
                ),
                dtype=np.float64,
            )
            maximum_footprint = _maximum_lateral_wheel_extent(
                nominal_wheel_offsets,
                config.reset.heading_error_range,
            )
            required_half_width = maximum_footprint + config.reset.corridor_edge_margin
            widths = np.asarray(track_arrays.reference_widths, dtype=np.float64)
            incompatible = np.argwhere(widths <= required_half_width)
            if incompatible.size:
                reference_index, side_index = incompatible[0]
                side = ("left", "right")[int(side_index)]
                raise ValueError(
                    "road_randomized reset cannot fit the configured vehicle footprint: "
                    f"reference {int(reference_index)} {side} half-width "
                    f"{widths[reference_index, side_index]:.6g} m must exceed "
                    f"{required_half_width:.6g} m (maximum heading-aware wheel extent "
                    f"{maximum_footprint:.6g} m + corridor_edge_margin "
                    f"{config.reset.corridor_edge_margin:.6g} m)"
                )
        self.track: JaxTrack = make_jax_track(self.track_spec)
        self.model_mujoco = load_mujoco_model(
            config.vehicle,
            track=self.track_spec,
            minimum_collision_heightfield_spacing=(minimum_collision_heightfield_spacing),
        )
        self._vehicle_mass = float(self.model_mujoco.body_mass.sum())
        self.model = mjx.put_model(self.model_mujoco)
        self.model_ids = resolve_model_ids(self.model_mujoco)
        self._joint_addresses = _joint_addresses(self.model_mujoco, self.model_ids)
        self._joint_qpos = jnp.asarray(self._joint_addresses.qpos, dtype=jnp.int32)
        self._joint_qvel = jnp.asarray(self._joint_addresses.qvel, dtype=jnp.int32)
        self._wheel_qvel = jnp.asarray(self._joint_addresses.wheel_qvel, dtype=jnp.int32)
        self._wheel_bodies = jnp.asarray(self.model_ids.wheel_bodies, dtype=jnp.int32)
        self._wheel_collision_geoms = jnp.asarray(
            self.model_ids.wheel_collision_geoms, dtype=jnp.int32
        )
        self._spawn_positions = jnp.asarray(track_arrays.spawn_positions, dtype=jnp.float32)
        self._spawn_quaternions = jnp.asarray(
            track_arrays.spawn_quaternions_wxyz, dtype=jnp.float32
        )
        self._heightfield = jnp.asarray(track_arrays.heightfield_m, dtype=jnp.float32)
        # Placed props stand on the ground as raised cells for the wall-strike
        # rule and the lidar (the physics has them as boxes in the scene).
        obstacle_heights = np.asarray(track_arrays.heightfield_m, dtype=np.float32)
        walls = wall_cells(obstacle_heights, config.episode.wall_height)
        if self.track_spec.props:
            from ..props.placements import prop_heights

            spec = self.track_spec
            raised = prop_heights(spec.props, obstacle_heights, spec.bounds)
            obstacle_heights = obstacle_heights + raised
            # A prop is a wall however low (a tyre, a kerb barrier): its
            # footprint and the cells around it, as for any wall.
            walls = walls | wall_cells(np.where(raised > 0, 1.0, 0.0), 0.5)
        self._wall_cells = jnp.asarray(walls)
        # Faces the chassis can strike: walls and props, and terrain steeper
        # than 60 degrees between neighbouring cells (a step, a bank face).
        # Box-on-heightfield contacts report sideways normals even on level
        # ground, so the terrain, not the normal alone, must be steep.
        cell = float(np.min(np.asarray(track_arrays.cell_size_xy)))
        steep = wall_cells(obstacle_heights, math.tan(math.radians(60.0)) * cell)
        self._steep_cells = jnp.asarray(walls | steep)
        self._lidar_tables = None
        if config.lidar.enabled:
            from ..lidar import build_lidar_tables

            self._lidar_tables = build_lidar_tables(
                obstacle_heights,
                np.asarray(track_arrays.origin_xy),
                np.asarray(track_arrays.cell_size_xy),
                config.lidar,
            )
        self._heightfield_origin_xy = jnp.asarray(track_arrays.origin_xy, dtype=jnp.float32)
        self._heightfield_cell_size_xy = jnp.asarray(
            track_arrays.cell_size_xy, dtype=jnp.float32
        )
        # Derive the nominal tire footprint from the compiled vehicle rather
        # than duplicating its suspension geometry.  This remains correct when
        # wheelbase, track width, or wheel radius are configured programmatically.
        calibration_data = mujoco.MjData(self.model_mujoco)
        mujoco.mj_forward(self.model_mujoco, calibration_data)
        chassis = self.model_ids.chassis_body
        chassis_rotation = calibration_data.xmat[chassis].reshape(3, 3)
        wheel_centers_world = calibration_data.xpos[
            np.asarray(self.model_ids.wheel_bodies, dtype=np.int32)
        ]
        wheel_offsets = (
            wheel_centers_world - calibration_data.xpos[chassis]
        ) @ chassis_rotation
        self._reset_wheel_offsets = jnp.asarray(wheel_offsets, dtype=jnp.float32)
        self._reset_wheel_radii = jnp.asarray(
            self.model_mujoco.geom_size[
                np.asarray(self.model_ids.wheel_collision_geoms, dtype=np.int32), 0
            ],
            dtype=jnp.float32,
        )
        self._lookahead = jnp.asarray(config.observation.lookahead_distances, dtype=jnp.float32)
        commanded_speed = max(
            abs(config.vehicle.minimum_target_speed),
            abs(config.vehicle.maximum_target_speed),
        )
        self._maximum_progress_distance = (
            config.track.projection_continuity_slack
            + config.track.maximum_progress_speed_scale
            * commanded_speed
            * config.vehicle.control_timestep
        )
        self._reset_action = jnp.asarray(
            physical_action_to_normalized(
                jnp.zeros((2,), dtype=jnp.float32),
                config.vehicle,
            ),
            dtype=jnp.float32,
        )
        self._zero_data = mjx.make_data(self.model)

    def _effective_projection(self, projection: Any) -> Any:
        """Clip authored target speed to this vehicle's reachable command range."""

        return projection.replace(
            target_speed=jnp.clip(
                projection.target_speed,
                max(0.0, self.config.vehicle.minimum_target_speed),
                self.config.vehicle.maximum_target_speed,
            )
        )

    @property
    def observation_size(self) -> int:
        # Body motion/gravity, bounded steering+suspension positions, all joint
        # velocities (including wheels), previous action, reference errors, and
        # body-relative XYZ lookahead.
        position_count = len(self._joint_addresses.qpos)
        velocity_count = len(self._joint_addresses.qvel)
        lookahead_count = len(self.config.observation.lookahead_distances)
        lookahead_size = 9 * lookahead_count
        reference_size = 12 + (2 if self.config.observation.include_track_phase else 0)
        lidar = self.config.lidar
        lidar_size = lidar.num_beams if lidar.enabled and lidar.in_observation else 0
        return (
            9
            + position_count
            + velocity_count
            + 2
            + reference_size
            + lookahead_size
            + lidar_size
        )

    @property
    def control_timestep(self) -> float:
        return self.config.vehicle.control_timestep

    def lidar_pose(self, data: Any) -> jax.Array:
        """The lidar's world ``(x, y, heading, z)``: its chassis mount, the car's heading."""

        position, _, rotation = self._pose(data)
        lidar = self.config.lidar
        mount = position + rotation @ jnp.asarray(
            (lidar.mount_x, 0.0, lidar.mount_z), dtype=jnp.float32
        )
        heading = jnp.arctan2(rotation[1, 0], rotation[0, 0])
        return jnp.stack((mount[0], mount[1], heading, mount[2]))

    def _lidar(self, data: Any, step: jax.Array) -> jax.Array:
        """One scan for this state (empty when the lidar is off)."""

        if self._lidar_tables is None:
            return jnp.zeros((0,), dtype=jnp.float32)
        from ..lidar import lidar_scan

        pose = self.lidar_pose(data)
        # Seeded per step, so a run's scans (noise included) are reproducible.
        key = jax.random.fold_in(jax.random.PRNGKey(self.config.lidar.seed), step)
        return lidar_scan(self._lidar_tables, self.config.lidar, pose[0], pose[1], pose[2], key)

    def _pose(self, data: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        position = data.qpos[:3]
        quaternion = data.qpos[3:7]
        rotation = quaternion_to_matrix(quaternion)
        return position, quaternion, rotation

    def _body_velocity(self, data: Any, rotation: jax.Array) -> tuple[jax.Array, jax.Array]:
        linear = rotation.T @ data.qvel[:3]
        # MuJoCo stores free-joint linear velocity in world coordinates but its
        # rotational velocity in the local body frame.
        angular = data.qvel[3:6]
        return linear, angular

    def _lookahead_points(
        self, progress: jax.Array, position: jax.Array, rotation: jax.Array
    ) -> jax.Array:
        query = jnp.mod(progress + self._lookahead, self.track.length)
        # ``side='right'`` associates exact vertices with the following segment.
        indices = jnp.mod(
            jnp.searchsorted(self.track.cumulative_s, query, side="right") - 1,
            self.track.reference_points.shape[0],
        )
        fraction = (query - self.track.cumulative_s[indices]) / jnp.maximum(
            self.track.segment_lengths[indices], 1e-8
        )
        starts = self.track.reference_points[indices]
        ends = self.track.reference_points[
            jnp.mod(indices + 1, self.track.reference_points.shape[0])
        ]
        world_points = starts + fraction[:, None] * (ends - starts)
        return (world_points - position) @ rotation

    def _lookahead_profile(self, progress: jax.Array) -> jax.Array:
        """Return normalized curvature/grade/bank/width/speed lookahead."""

        query = jnp.mod(progress + self._lookahead, self.track.length)
        count = self.track.reference_points.shape[0]
        indices = jnp.mod(
            jnp.searchsorted(self.track.cumulative_s, query, side="right") - 1,
            count,
        )
        next_indices = jnp.mod(indices + 1, count)
        previous_indices = jnp.mod(indices - 1, count)
        fraction = (query - self.track.cumulative_s[indices]) / jnp.maximum(
            self.track.segment_lengths[indices], 1e-8
        )
        tangent = self.track.reference_tangents[indices]
        lateral = (1.0 - fraction[:, None]) * self.track.reference_lateral_axes[
            indices
        ] + fraction[:, None] * self.track.reference_lateral_axes[next_indices]
        lateral = lateral - jnp.sum(lateral * tangent, axis=-1, keepdims=True) * tangent
        lateral /= jnp.maximum(jnp.linalg.norm(lateral, axis=-1, keepdims=True), 1e-8)
        road_up = jnp.cross(tangent, lateral)
        local_distance = 0.5 * (
            self.track.segment_lengths[previous_indices] + self.track.segment_lengths[indices]
        )
        curvature = jnp.sum(
            (
                self.track.reference_tangents[next_indices]
                - self.track.reference_tangents[previous_indices]
            )
            * lateral,
            axis=-1,
        ) / jnp.maximum(2.0 * local_distance, 1e-6)
        grade = jnp.arctan2(tangent[:, 2], jnp.linalg.norm(tangent[:, :2], axis=-1))
        bank = jnp.arctan2(lateral[:, 2], road_up[:, 2])
        widths = (1.0 - fraction[:, None]) * self.track.widths[indices] + fraction[
            :, None
        ] * self.track.widths[next_indices]
        speed_scale = max(abs(self.config.vehicle.maximum_target_speed), 1.0)
        target_speed = (
            jnp.clip(
                (1.0 - fraction) * self.track.target_speeds[indices]
                + fraction * self.track.target_speeds[next_indices],
                max(0.0, self.config.vehicle.minimum_target_speed),
                self.config.vehicle.maximum_target_speed,
            )
            / speed_scale
        )
        return jnp.column_stack(
            (
                curvature,
                grade / jnp.pi,
                bank / jnp.pi,
                widths,
                target_speed,
            )
        ).reshape(-1)

    def _observe(
        self, state: EnvState, projection: Any | None = None, scan: jax.Array | None = None
    ) -> jax.Array:
        position, _, rotation = self._pose(state.data)
        linear, angular = self._body_velocity(state.data, rotation)
        if projection is None:
            projection = self._effective_projection(
                project_reference(
                    self.track,
                    position,
                    rotation[:, 0],
                    state.reference_index,
                    self.config.track.projection_window,
                )
            )
        gravity = rotation.T @ jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float32)
        joints = state.data.qpos[self._joint_qpos]
        joint_velocities = state.data.qvel[self._joint_qvel]
        world_velocity = state.data.qvel[:3]
        speed_scale = max(abs(self.config.vehicle.maximum_target_speed), 1.0)
        road_velocity = jnp.asarray(
            (
                jnp.dot(world_velocity, projection.tangent),
                jnp.dot(world_velocity, projection.lateral_axis),
                jnp.dot(world_velocity, projection.up_axis),
            ),
            dtype=jnp.float32,
        )
        target_speed = projection.target_speed / speed_scale
        reference_features = jnp.asarray(
            (
                projection.lateral_error / projection.half_width,
                projection.vertical_error,
                jnp.sin(projection.heading_error),
                jnp.cos(projection.heading_error),
                jnp.sin(projection.pitch_error),
                jnp.cos(projection.pitch_error),
                target_speed,
                *(road_velocity / speed_scale),
                (road_velocity[0] - projection.target_speed) / speed_scale,
                projection.valid.astype(jnp.float32),
            ),
            dtype=jnp.float32,
        )
        if self.config.observation.include_track_phase:
            phase = 2.0 * jnp.pi * projection.progress / self.track.length
            reference_features = jnp.concatenate(
                (jnp.asarray((jnp.sin(phase), jnp.cos(phase))), reference_features)
            )
        lookahead = self._lookahead_points(projection.progress, position, rotation).reshape(-1)
        lookahead_profile = self._lookahead_profile(projection.progress)
        parts = [
            linear,
            angular,
            gravity,
            joints,
            joint_velocities,
            state.previous_action,
            reference_features,
            lookahead,
            lookahead_profile,
        ]
        lidar = self.config.lidar
        if lidar.enabled and lidar.in_observation:
            if scan is None:
                scan = self._lidar(state.data, state.step)
            parts.append(jnp.clip(scan / lidar.max_range, 0.0, 1.0))
        return jnp.concatenate(parts, dtype=jnp.float32)

    def _settle(self, data: Any) -> Any:
        def one_step(_: int, current: Any) -> Any:
            return mjx.step(self.model, current)

        return jax.lax.fori_loop(0, self.config.vehicle.settling_steps, one_step, data)

    def _repair_unrecoverable_data(
        self,
        data: Any,
        previous_position: jax.Array,
    ) -> tuple[Any, jax.Array]:
        """Return finite fallback data while retaining an unrecoverable flag.

        A divergent solver lane must not feed NaNs into reference projection,
        observations, replay export, or a training bootstrap.  The fallback is
        used only for the terminal transition; task counters still record the
        original step and ``StepInfo.unrecoverable`` remains true.
        """

        qpos_finite = jnp.all(jnp.isfinite(data.qpos))
        qvel_finite = jnp.all(jnp.isfinite(data.qvel))
        invalid = ~(qpos_finite & qvel_finite)

        def repair(_: None) -> Any:
            previous_finite = jnp.all(jnp.isfinite(previous_position))
            fallback_position = jnp.where(
                previous_finite,
                previous_position,
                self._zero_data.qpos[:3],
            )
            fallback_qpos = self._zero_data.qpos.at[:3].set(fallback_position)
            # Preserve a wholly finite pose when only velocity diverged.
            fallback_qpos = jnp.where(qpos_finite, data.qpos, fallback_qpos)
            fallback = self._zero_data.replace(
                qpos=fallback_qpos,
                qvel=jnp.zeros_like(self._zero_data.qvel),
                ctrl=jnp.zeros_like(self._zero_data.ctrl),
                xfrc_applied=jnp.zeros_like(self._zero_data.xfrc_applied),
            )
            return mjx.forward(self.model, fallback)

        return jax.lax.cond(invalid, repair, lambda _: data, operand=None), invalid

    def _sample_heightfield(self, xy: jax.Array) -> jax.Array:
        """Bilinearly sample physical terrain height for one or more XY points."""

        grid_xy = (xy - self._heightfield_origin_xy) / jnp.maximum(
            self._heightfield_cell_size_xy,
            1e-8,
        )
        rows, columns = self._heightfield.shape
        column = jnp.clip(grid_xy[..., 0], 0.0, columns - 1.0)
        row = jnp.clip(grid_xy[..., 1], 0.0, rows - 1.0)
        c0 = jnp.floor(column).astype(jnp.int32)
        r0 = jnp.floor(row).astype(jnp.int32)
        c1 = jnp.minimum(c0 + 1, columns - 1)
        r1 = jnp.minimum(r0 + 1, rows - 1)
        wc = column - c0.astype(column.dtype)
        wr = row - r0.astype(row.dtype)
        return (
            self._heightfield[r0, c0] * (1.0 - wr) * (1.0 - wc)
            + self._heightfield[r1, c0] * wr * (1.0 - wc)
            + self._heightfield[r0, c1] * (1.0 - wr) * wc
            + self._heightfield[r1, c1] * wr * wc
        )

    def _road_frame_at_fraction(
        self,
        reference_fraction: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        """Interpolate one continuous proper Darboux frame around the closed road."""

        phase = jnp.mod(reference_fraction, 1.0)
        progress = phase * self.track.length
        count = self.track.reference_points.shape[0]
        index = jnp.mod(
            jnp.searchsorted(self.track.cumulative_s, progress, side="right") - 1,
            count,
        ).astype(jnp.int32)
        next_index = jnp.mod(index + 1, count)
        fraction = (progress - self.track.cumulative_s[index]) / jnp.maximum(
            self.track.segment_lengths[index],
            1e-8,
        )
        point = self.track.reference_points[index] + fraction * (
            self.track.reference_points[next_index] - self.track.reference_points[index]
        )

        tangent_hint = (1.0 - fraction) * self.track.reference_tangents[
            index
        ] + fraction * self.track.reference_tangents[next_index]
        tangent_norm = jnp.linalg.norm(tangent_hint)
        tangent = jnp.where(
            tangent_norm > 1e-7,
            tangent_hint / jnp.maximum(tangent_norm, 1e-8),
            self.track.reference_tangents[index],
        )
        lateral_hint = (1.0 - fraction) * self.track.reference_lateral_axes[
            index
        ] + fraction * self.track.reference_lateral_axes[next_index]
        lateral_hint -= jnp.dot(lateral_hint, tangent) * tangent
        lateral_norm = jnp.linalg.norm(lateral_hint)
        fallback_lateral = self.track.reference_lateral_axes[index]
        fallback_lateral -= jnp.dot(fallback_lateral, tangent) * tangent
        fallback_lateral /= jnp.maximum(jnp.linalg.norm(fallback_lateral), 1e-8)
        lateral = jnp.where(
            lateral_norm > 1e-7,
            lateral_hint / jnp.maximum(lateral_norm, 1e-8),
            fallback_lateral,
        )
        up = jnp.cross(tangent, lateral)
        up /= jnp.maximum(jnp.linalg.norm(up), 1e-8)
        up_hint = (1.0 - fraction) * self.track.reference_up_axes[
            index
        ] + fraction * self.track.reference_up_axes[next_index]
        frame_sign = jnp.where(jnp.dot(up, up_hint) < 0.0, -1.0, 1.0)
        lateral *= frame_sign
        up *= frame_sign
        widths = (1.0 - fraction) * self.track.widths[index] + fraction * self.track.widths[
            next_index
        ]
        return point, tangent, lateral, up, widths

    def _road_reset_pose_from_samples(
        self,
        reference_fraction: jax.Array,
        lateral_fraction: jax.Array,
        heading_error: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Construct one road-aligned, four-tire-clear reset pose."""

        point, tangent, lateral, up, widths = self._road_frame_at_fraction(reference_fraction)
        cosine = jnp.cos(heading_error)
        sine = jnp.sin(heading_error)
        vehicle_forward = cosine * tangent + sine * lateral
        vehicle_lateral = -sine * tangent + cosine * lateral
        rotation = jnp.column_stack((vehicle_forward, vehicle_lateral, up))
        quaternion = _rotation_matrix_to_quaternion_wxyz(rotation)

        wheel_offsets_world = self._reset_wheel_offsets @ rotation.T
        # Reserve enough room for the entire rotated four-wheel footprint.  At
        # zero heading this is exactly half the configured track width; the
        # longitudinal contribution at non-zero heading is included as well.
        footprint_half_width = jnp.max(jnp.abs(wheel_offsets_world @ lateral))
        lateral_fraction = jnp.clip(lateral_fraction, -1.0, 1.0)
        side_width = jnp.where(lateral_fraction >= 0.0, widths[0], widths[1])
        usable_width = jnp.maximum(
            side_width - self.config.reset.corridor_edge_margin - footprint_half_width,
            0.0,
        )
        center = point + lateral_fraction * usable_width * lateral
        return self._seat_on_terrain(center, rotation), quaternion

    def _seat_on_terrain(self, center: jax.Array, rotation: jax.Array) -> jax.Array:
        """Move a chassis pose along its up axis until all four tires clear the ground."""

        up = rotation[:, 2]
        wheel_offsets_world = self._reset_wheel_offsets @ rotation.T

        def align_to_terrain(_: int, position: jax.Array) -> jax.Array:
            wheel_centers = position + wheel_offsets_world
            tire_bottoms = wheel_centers - self._reset_wheel_radii[:, None] * up
            terrain_height = self._sample_heightfield(tire_bottoms[:, :2])
            terrain_points = tire_bottoms.at[:, 2].set(terrain_height)
            road_clearance = jnp.sum((tire_bottoms - terrain_points) * up, axis=-1)
            correction = jnp.max(self.config.reset.contact_margin - road_clearance)
            return position + correction * up

        # On a locally planar heightfield one iteration is exact.  A fixed small
        # count also converges after crossing a bilinear cell boundary, while
        # remaining static and inexpensive under jit(vmap(reset)).
        return jax.lax.fori_loop(0, 6, align_to_terrain, center)

    def placed_pose(self, xy: jax.Array, yaw: jax.Array) -> tuple[jax.Array, jax.Array]:
        """A pose at world ``xy`` heading ``yaw`` (rad), tilted to the local ground.

        The ground normal comes from the heightfield over the car's footprint,
        so on banking or a slope the car sits flat on it, all tires touching.
        """

        xy = jnp.asarray(xy, dtype=jnp.float32).reshape(2)
        yaw = jnp.asarray(yaw, dtype=jnp.float32)
        reach = jnp.max(jnp.abs(self._reset_wheel_offsets[:, :2]), axis=0)
        dx = jnp.asarray((reach[0], 0.0), dtype=jnp.float32)
        dy = jnp.asarray((0.0, reach[1]), dtype=jnp.float32)
        heights = self._sample_heightfield(jnp.stack((xy + dx, xy - dx, xy + dy, xy - dy)))
        slope_x = (heights[0] - heights[1]) / (2.0 * jnp.maximum(reach[0], 1e-3))
        slope_y = (heights[2] - heights[3]) / (2.0 * jnp.maximum(reach[1], 1e-3))
        up = jnp.asarray((-slope_x, -slope_y, 1.0), dtype=jnp.float32)
        up /= jnp.linalg.norm(up)
        # Lift the heading vertically onto the ground plane (rather than
        # projecting it along the normal), so on banking the car still points
        # exactly at ``yaw`` seen from above.
        cosine, sine = jnp.cos(yaw), jnp.sin(yaw)
        rise = -(cosine * up[0] + sine * up[1]) / jnp.maximum(up[2], 1e-3)
        forward = jnp.stack((cosine, sine, rise))
        forward /= jnp.linalg.norm(forward)
        lateral = jnp.cross(up, forward)
        rotation = jnp.column_stack((forward, lateral, up))
        ground = self._sample_heightfield(xy[None])[0]
        center = jnp.concatenate((xy, ground[None]))
        return self._seat_on_terrain(center, rotation), _rotation_matrix_to_quaternion_wxyz(
            rotation
        )

    def _authored_reset_pose(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Retain authored-spawn selection and legacy XY/world-yaw noise semantics."""

        spawn_key, xy_key, yaw_key = jax.random.split(key, 3)
        configured_index = self.config.reset.authored_spawn_index
        if configured_index is None:
            spawn_index = jax.random.randint(
                spawn_key,
                (),
                0,
                self._spawn_positions.shape[0],
            )
        else:
            spawn_index = jnp.asarray(configured_index, dtype=jnp.int32)
        position = self._spawn_positions[spawn_index]
        position = position.at[:2].add(
            jax.random.uniform(
                xy_key,
                (2,),
                minval=-self.config.vehicle.spawn_xy_noise,
                maxval=self.config.vehicle.spawn_xy_noise,
            )
        )
        base_quaternion = self._spawn_quaternions[spawn_index]
        yaw = jax.random.uniform(
            yaw_key,
            (),
            minval=-self.config.vehicle.spawn_yaw_noise,
            maxval=self.config.vehicle.spawn_yaw_noise,
        )
        cosine, sine = jnp.cos(0.5 * yaw), jnp.sin(0.5 * yaw)
        w, x, y, z = base_quaternion
        quaternion = jnp.asarray(
            (
                cosine * w - sine * z,
                cosine * x - sine * y,
                cosine * y + sine * x,
                cosine * z + sine * w,
            ),
            dtype=jnp.float32,
        )
        return position, quaternion

    def _road_randomized_reset_pose(
        self,
        key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Sample continuous phase and road-relative pose without host control flow."""

        phase_key, lateral_key, heading_key = jax.random.split(key, 3)
        phase = jnp.mod(
            self.config.reset.reference_fraction_start
            + self.config.reset.reference_fraction_span
            * jax.random.uniform(phase_key, (), dtype=jnp.float32),
            1.0,
        )
        lateral_minimum, lateral_maximum = self.config.reset.lateral_offset_fraction_range
        lateral_fraction = lateral_minimum + (lateral_maximum - lateral_minimum) * (
            jax.random.uniform(lateral_key, (), dtype=jnp.float32)
        )
        heading_minimum, heading_maximum = self.config.reset.heading_error_range
        heading_error = heading_minimum + (heading_maximum - heading_minimum) * (
            jax.random.uniform(heading_key, (), dtype=jnp.float32)
        )
        if self.config.reset.road_heading_mode == "bidirectional":
            direction_key = jax.random.fold_in(key, 0xB1D1)
            reverse = jax.random.bernoulli(direction_key)
            heading_error += jnp.where(reverse, jnp.pi, 0.0)
        return self._road_reset_pose_from_samples(
            phase,
            lateral_fraction,
            heading_error,
        )

    def reset(self, key: jax.Array) -> tuple[jax.Array, EnvState]:
        """Reset one world explicitly; no autoreset state is hidden."""

        return self._reset_from_pose(*self.reset_pose(key))

    def reset_pose(self, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        """The spawn position and quaternion ``reset(key)`` starts from, before settling."""

        if self.config.reset.mode == "road_randomized":
            return self._road_randomized_reset_pose(key)
        return self._authored_reset_pose(key)

    def reset_at(self, xy: jax.Array, yaw: jax.Array) -> tuple[jax.Array, EnvState]:
        """Reset with the car placed at world ``xy`` (m) heading ``yaw`` (rad).

        Like a 2-D pose estimate in RViz: anywhere on the map, on or off the
        track. The car is tilted to the ground there and settled onto its
        tires; progress and laps start from the nearest point of the track.
        """

        position, quaternion = self.placed_pose(xy, yaw)
        return self._reset_from_pose(position, quaternion)

    def _reset_from_pose(
        self, position: jax.Array, quaternion: jax.Array
    ) -> tuple[jax.Array, EnvState]:
        qpos = self._zero_data.qpos.at[:3].set(position)
        qpos = qpos.at[3:7].set(quaternion)
        data = self._zero_data.replace(
            qpos=qpos,
            qvel=jnp.zeros_like(self._zero_data.qvel),
            ctrl=jnp.zeros_like(self._zero_data.ctrl),
            xfrc_applied=jnp.zeros_like(self._zero_data.xfrc_applied),
        )
        data = mjx.forward(self.model, data)
        data = self._settle(data)
        # Settling establishes the contact pose.  Training episodes should not
        # inherit the drop/contact velocity accumulated while finding it.
        data = data.replace(qvel=jnp.zeros_like(data.qvel), ctrl=jnp.zeros_like(data.ctrl))
        data = mjx.forward(self.model, data)
        settled_position, _, rotation = self._pose(data)
        projection = self._effective_projection(
            project_reference(
                self.track,
                settled_position,
                rotation[:, 0],
                None,
                self.config.track.projection_window,
            )
        )
        lateral_error_cost, heading_error_cost = bounded_frenet_error_costs(projection)
        initial_next_checkpoint, initial_lap_armed, initial_lap_valid = initial_race_task_state(
            self.track, projection, self.config.reset
        )
        state = EnvState(
            data=data,
            step=jnp.asarray(0, dtype=jnp.int32),
            previous_action=self._reset_action,
            previous_velocity=data.qvel[:3],
            previous_acceleration=jnp.zeros((3,), dtype=jnp.float32),
            previous_position=settled_position,
            previous_lateral_error_cost=lateral_error_cost,
            previous_heading_error_cost=heading_error_cost,
            reference_index=projection.index,
            progress=projection.progress,
            unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
            next_checkpoint=initial_next_checkpoint,
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            lap_armed=initial_lap_armed,
            lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
            last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
            # A large finite sentinel avoids infinities in fixed PyTrees and an
            # overflow warning JAX emits when tracing ``finfo(float32).max``.
            best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
            offroad_time=jnp.asarray(0.0, dtype=jnp.float32),
            done=jnp.asarray(False),
            checkpoint_credit=jnp.asarray(0.0, dtype=jnp.float32),
            lap_valid=initial_lap_valid,
            lap_offroad_exposure=jnp.asarray(0.0, dtype=jnp.float32),
        )
        return self._observe(state, projection), state

    def _surface_state(self, data: Any) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        wheel_xy = data.xpos[self._wheel_bodies, :2]
        surface_id, traction, resistance, offroad = jax.vmap(
            lambda point: sample_surface(self.track, point)
        )(wheel_xy)
        return (
            surface_id,
            traction,
            resistance,
            jnp.mean(offroad.astype(jnp.float32)),
        )

    def _apply_control(
        self, data: Any, physical_action: jax.Array, traction: jax.Array, resistance: jax.Array
    ) -> tuple[Any, Any]:
        wheel_targets = jnp.full(
            (len(self.model_ids.wheel_joints),),
            physical_action[1],
            dtype=jnp.float32,
        )
        controls = jnp.concatenate((physical_action[:1], wheel_targets))
        physics_model = self.model.replace(
            geom_friction=self.model.geom_friction.at[self._wheel_collision_geoms, 0].set(
                traction
            )
        )
        velocity = data.qvel[:3]
        speed = jnp.linalg.norm(velocity[:2])
        direction = velocity / jnp.maximum(jnp.linalg.norm(velocity), 1e-6)
        # Rolling resistance is approximately coefficient * normal force.  A
        # separate force at every wheel preserves split-surface yaw moments and
        # uses the same labelled-wheel semantics as the Warp backend.
        mass = jnp.asarray(self._vehicle_mass, dtype=jnp.float32)
        drag_per_wheel = (
            -direction[None, :]
            * resistance[:, None]
            * (mass * 9.81 / len(self.model_ids.wheel_bodies))
            * self.config.vehicle.rolling_resistance_scale
        )
        drag_per_wheel = jnp.where(speed > 1e-3, drag_per_wheel, jnp.zeros_like(drag_per_wheel))
        applied = (
            jnp.zeros_like(data.xfrc_applied).at[self._wheel_bodies, :3].set(drag_per_wheel)
        )
        return data.replace(ctrl=controls, xfrc_applied=applied), physics_model

    def _collision(self, data: Any) -> jax.Array:
        contact = data._impl.contact
        contacts = contact.geom
        # MJX hfields reserve fixed candidate slots (including chassis/terrain)
        # whose placeholder distance is +1.0, while ``ncon`` still spans them.
        # A real chassis strike must therefore be selected by penetration.
        active = contact.dist < 0.0
        chassis = self.model_ids.chassis_collision_geom
        normal_z = contact.frame.reshape(contact.frame.shape[0], -1)[:, 2]
        steep = jnp.abs(normal_z) < 0.5  # surface steeper than 60 degrees
        grid = jnp.rint(
            (contact.pos[:, :2] - self._heightfield_origin_xy)
            / jnp.maximum(self._heightfield_cell_size_xy, 1e-8)
        ).astype(jnp.int32)
        rows, columns = self._wall_cells.shape
        cell = (jnp.clip(grid[:, 1], 0, rows - 1), jnp.clip(grid[:, 0], 0, columns - 1))
        on_wall = self._wall_cells[cell]
        # The chassis box hangs below the axles, so at speed it scrapes the
        # ground over crests and compressions with the suspension near full
        # travel. Scraping is not a crash: the chassis strikes a steep face
        # (a wall, a prop, a step or bank steeper than 60 degrees).
        chassis_contact = (contacts[:, 0] == chassis) | (contacts[:, 1] == chassis)
        chassis_strike = active & chassis_contact & steep & self._steep_cells[cell]
        # The front tyres stand ahead of the chassis box, so driving into a
        # wall stops the car on its tyres. A tyre contact on a wall cell whose
        # surface is steeper than 60 degrees is a strike, not rolling.
        wheel = jnp.isin(contacts[:, 0], self._wheel_collision_geoms) | jnp.isin(
            contacts[:, 1], self._wheel_collision_geoms
        )
        wall_strike = active & wheel & steep & on_wall
        return jnp.any(chassis_strike | wall_strike)

    def step(
        self, key: jax.Array, state: EnvState, action: jax.Array
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, StepInfo]:
        """Advance one control interval while retaining terminal state/metrics."""

        del key  # Deterministic dynamics; the key keeps the functional API extensible.
        data, physics_model, preexisting_unrecoverable = self.control_inputs(state, action)

        def physics_step(_: int, current: Any) -> Any:
            return mjx.step(physics_model, current)

        data = jax.lax.fori_loop(
            0,
            self.config.vehicle.control_decimation,
            physics_step,
            data,
        )
        return self.step_from_physics(state, action, data, preexisting_unrecoverable)

    def control_inputs(self, state: EnvState, action: jax.Array) -> tuple[Any, Any, jax.Array]:
        """The controls, wheel friction, and rolling drag for one control interval.

        Returns the data to step (repaired if needed, with ``ctrl`` and
        ``xfrc_applied`` set), the model with this interval's wheel friction,
        and whether the incoming state needed repair. Physics then runs
        ``control_decimation`` steps; :meth:`step_from_physics` finishes.
        """

        action = jnp.asarray(action, dtype=jnp.float32)
        physical_action = action_to_physical(
            action,
            self.config.vehicle,
            normalized=self.config.action.mode == "normalized",
        )
        data, preexisting_unrecoverable = self._repair_unrecoverable_data(
            state.data,
            state.previous_position,
        )
        _, traction, resistance, _ = self._surface_state(data)
        data, physics_model = self._apply_control(data, physical_action, traction, resistance)
        return data, physics_model, preexisting_unrecoverable

    def step_from_physics(
        self,
        state: EnvState,
        action: jax.Array,
        data: Any,
        preexisting_unrecoverable: jax.Array,
        extra_collision: jax.Array | bool = False,
        collision: jax.Array | None = None,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, StepInfo]:
        """Finish a control interval from the data physics produced.

        Everything after the physics substeps: projection, laps, termination,
        reward, and observation. ``data`` must hold this car's kinematics and
        contacts (``mjx.forward`` of its state). ``extra_collision`` adds
        strikes found elsewhere, such as against other cars in a shared world.
        ``collision``, when given, replaces the strike test on ``data``'s
        contacts (a shared C world tests its own contacts with the same rule,
        and then ``data`` needs only ``qpos``, ``qvel``, and body poses).
        """

        action = jnp.asarray(action, dtype=jnp.float32)
        physical_action = action_to_physical(
            action,
            self.config.vehicle,
            normalized=self.config.action.mode == "normalized",
        )
        canonical_action = jnp.asarray(
            physical_action_to_normalized(physical_action, self.config.vehicle),
            dtype=jnp.float32,
        )
        data, stepped_unrecoverable = self._repair_unrecoverable_data(
            data,
            state.previous_position,
        )
        position, _, rotation = self._pose(data)
        linear, _ = self._body_velocity(data, rotation)
        displacement = jnp.linalg.norm(position - state.previous_position)
        implausible_motion = displacement > self._maximum_progress_distance
        projection = self._effective_projection(
            project_reference(
                self.track,
                position,
                rotation[:, 0],
                state.reference_index,
                self.config.track.projection_window,
                previous_progress=state.progress,
                previous_position=state.previous_position,
                vehicle_up=rotation[:, 2],
                reach_scale=self.config.track.projection_reach_scale,
                continuity_slack=self.config.track.projection_continuity_slack,
            )
        )
        projection = projection.replace(
            continuity_valid=projection.continuity_valid & ~implausible_motion,
            valid=projection.valid & ~implausible_motion,
        )
        sim_time = state.step.astype(jnp.float32) * self.control_timestep
        surface_ids, traction, resistance, offroad_fraction = self._surface_state(data)
        # Off track means the whole car is off: no wheel touches a track
        # surface (the usual track-limits rule). One or more wheels over
        # the edge is still on track; the reward's per-wheel off-road
        # penalty still shapes that.
        offroad = offroad_fraction >= 1.0
        off_track = offroad.astype(jnp.float32)
        offroad_event = offroad & (state.offroad_time <= 0.0)
        offroad_time = jnp.where(
            offroad,
            state.offroad_time + self.control_timestep,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        struck = (
            self._collision(data) if collision is None else jnp.asarray(collision, jnp.bool_)
        )
        collision = struck | jnp.asarray(extra_collision, dtype=jnp.bool_)
        rollover = (
            jnp.dot(rotation[:, 2], projection.up_axis) < self.config.episode.rollover_up_z
        )
        unrecoverable = preexisting_unrecoverable | stepped_unrecoverable | implausible_motion
        sustained_offroad = offroad_time >= self.config.episode.offroad_grace_seconds
        terminated = collision | rollover | sustained_offroad | unrecoverable
        race = update_race_state(
            self.track,
            projection,
            state.progress,
            state.unwrapped_progress,
            state.next_checkpoint,
            state.lap_count,
            state.lap_start_time,
            state.last_lap_time,
            state.best_lap_time,
            sim_time,
            self.control_timestep,
            state.previous_position,
            position,
            self._maximum_progress_distance,
            lap_armed=state.lap_armed,
            lap_valid=state.lap_valid,
            lap_offroad_exposure=state.lap_offroad_exposure,
            checkpoint_credit=state.checkpoint_credit,
            gate_eligible=~offroad & ~terminated,
            unsafe=terminated,
            offroad_fraction=off_track,
            lap_offroad_exposure_limit=self.config.reward.lap_offroad_exposure_limit,
        )
        next_step = state.step + 1
        truncated = (next_step >= self.config.max_steps) & ~terminated
        done = state.done | terminated | truncated
        termination_code = jnp.where(
            collision,
            TERMINATION_COLLISION,
            jnp.where(
                rollover,
                TERMINATION_ROLLOVER,
                jnp.where(
                    sustained_offroad,
                    TERMINATION_OFFROAD,
                    jnp.where(unrecoverable, TERMINATION_UNRECOVERABLE, TERMINATION_NONE),
                ),
            ),
        ).astype(jnp.int32)
        truncation_code = jnp.where(truncated, TRUNCATION_TIME_LIMIT, TRUNCATION_NONE).astype(
            jnp.int32
        )
        wheel_speed = jnp.mean(data.qvel[self._wheel_qvel]) * self.config.vehicle.wheel_radius
        speed = linear[0]
        slip = jnp.abs(wheel_speed - speed) / jnp.maximum(jnp.abs(speed), 0.5)
        world_velocity = data.qvel[:3]
        track_speed = jnp.dot(world_velocity, projection.tangent)
        acceleration = (world_velocity - state.previous_velocity) / self.control_timestep
        terms = reward_terms(
            track=self.track,
            race=race,
            reward_config=self.config.reward,
            episode_config=self.config.episode,
            control_timestep=self.control_timestep,
            action=canonical_action,
            previous_action=state.previous_action,
            velocity=world_velocity,
            previous_velocity=state.previous_velocity,
            speed=speed,
            slip=slip,
            offroad_fraction=offroad_fraction,
            collision=collision,
            rollover=rollover,
            sustained_offroad=sustained_offroad,
            unrecoverable=unrecoverable,
            previous_acceleration=state.previous_acceleration,
            track_speed=track_speed,
            previous_lateral_error_cost=state.previous_lateral_error_cost,
            previous_heading_error_cost=state.previous_heading_error_cost,
        )
        reward = terms.total()
        retained_reference_index = jnp.where(
            projection.continuity_valid,
            projection.index,
            state.reference_index,
        )
        retained_progress = jnp.where(
            projection.continuity_valid,
            projection.progress,
            state.progress,
        )
        stable_projection = projection.replace(
            index=retained_reference_index,
            progress=retained_progress,
        )
        lateral_error_cost, heading_error_cost = bounded_frenet_error_costs(projection)
        retained_lateral_error_cost = jnp.where(
            projection.continuity_valid,
            lateral_error_cost,
            state.previous_lateral_error_cost,
        )
        retained_heading_error_cost = jnp.where(
            projection.continuity_valid,
            heading_error_cost,
            state.previous_heading_error_cost,
        )
        credited_delta = credited_progress_delta(race, off_track)
        next_state = state.replace(
            data=data,
            step=next_step,
            previous_action=canonical_action,
            previous_velocity=world_velocity,
            previous_acceleration=acceleration,
            previous_position=position,
            previous_lateral_error_cost=retained_lateral_error_cost,
            previous_heading_error_cost=retained_heading_error_cost,
            reference_index=retained_reference_index,
            progress=retained_progress,
            unwrapped_progress=race.unwrapped_progress,
            next_checkpoint=race.next_checkpoint,
            lap_count=race.lap_count,
            lap_armed=race.lap_armed,
            lap_start_time=race.lap_start_time,
            last_lap_time=race.last_lap_time,
            best_lap_time=race.best_lap_time,
            offroad_time=offroad_time,
            done=done,
            checkpoint_credit=race.checkpoint_credit,
            lap_valid=race.lap_valid,
            lap_offroad_exposure=race.lap_offroad_exposure,
        )
        scan = self._lidar(data, next_step)
        info = StepInfo(
            terminated=terminated,
            truncated=truncated,
            termination_code=termination_code,
            truncation_code=truncation_code,
            collision=collision,
            rollover=rollover,
            unrecoverable=unrecoverable,
            offroad=offroad,
            offroad_event=offroad_event,
            surface_id=surface_ids[0],
            wheel_surface_ids=surface_ids,
            surface_traction=jnp.mean(traction),
            surface_rolling_resistance=jnp.mean(resistance),
            progress=retained_progress,
            progress_delta=race.progress_delta,
            projected_progress_delta=race.projected_progress_delta,
            credited_progress_delta=credited_delta,
            offroad_fraction=offroad_fraction,
            projection_continuity_valid=projection.continuity_valid,
            projection_valid=projection.valid,
            lateral_error=projection.lateral_error,
            vertical_error=projection.vertical_error,
            heading_error=projection.heading_error,
            pitch_error=projection.pitch_error,
            speed=speed,
            track_speed=track_speed,
            target_speed=projection.target_speed,
            slip=slip,
            lap_count=race.lap_count,
            current_lap_time=jnp.where(
                race.lap_armed,
                (sim_time + self.control_timestep) - race.lap_start_time,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            last_lap_time=race.last_lap_time,
            best_lap_time=race.best_lap_time,
            lap_completed=race.lap_completed,
            rewards=terms,
            checkpoint_crossed=race.checkpoint_crossed,
            checkpoint_progress_delta=race.checkpoint_progress_delta,
            start_armed=race.start_armed,
            lap_valid=race.lap_valid,
            lap_invalidated=race.lap_invalidated,
            lap_offroad_exposure=race.lap_offroad_exposure,
            lidar_scan=scan,
            lidar_pose=(
                self.lidar_pose(data)
                if self._lidar_tables is not None
                else jnp.zeros((0,), dtype=jnp.float32)
            ),
        )
        return (
            self._observe(next_state, stable_projection, scan),
            next_state,
            reward,
            done,
            info,
        )


__all__ = [
    "MjxRacingEnv",
    "TERMINATION_NONE",
    "TERMINATION_COLLISION",
    "TERMINATION_ROLLOVER",
    "TERMINATION_OFFROAD",
    "TERMINATION_UNRECOVERABLE",
    "TRUNCATION_NONE",
    "TRUNCATION_TIME_LIMIT",
]

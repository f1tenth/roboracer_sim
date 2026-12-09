"""Functional fixed-batch vision environment using the official MJX-Warp FFI.

The public environment owns one static native-world batch.  Its implementation
uses an internal ``jax.vmap`` solely to lower scalar task logic and MJX-Warp's
custom batching rules to a single ``nworld`` simulation.  State, task metrics,
rendered images, masked resets, and the renderer execution token remain JAX
values on device; NumPy conversion happens only at the requested public API
boundary.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from ..config import EnvConfig
from ..env_types import StepInfo, VisionObservation, WarpBatchState
from ..model import action_to_physical, physical_action_to_normalized
from ..racing import (
    bounded_frenet_error_costs,
    credited_progress_delta,
    initial_race_task_state,
    project_reference,
    reward_terms,
    update_race_state,
)
from ..tracks import TrackSpec, load_track
from .mjx import (
    TERMINATION_COLLISION,
    TERMINATION_NONE,
    TERMINATION_OFFROAD,
    TERMINATION_ROLLOVER,
    TERMINATION_UNRECOVERABLE,
    TRUNCATION_NONE,
    TRUNCATION_TIME_LIMIT,
    MjxRacingEnv,
)


def _require_mjx_warp() -> Any:
    """Return MJX-Warp types or raise the CUDA-extra installation error."""

    try:
        import mujoco.mjx.warp as mjx_warp
        from mujoco.mjx.warp import types as warp_types
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "Warp vision requires `pip install roboracer-sim[cuda]` on Linux/NVIDIA"
        ) from exc
    if not mjx_warp.WARP_INSTALLED:  # pragma: no cover - depends on optional extra
        raise ImportError(
            "Warp vision requires `pip install roboracer-sim[cuda]` on Linux/NVIDIA"
        )
    return warp_types


def _graph_mode(name: str, warp_types: Any) -> Any:
    return {
        "warp": warp_types.GraphMode.WARP,
        "warp_staged": warp_types.GraphMode.WARP_STAGED,
        "warp_staged_ex": warp_types.GraphMode.WARP_STAGED_EX,
    }[name]


def _rotation_matrix_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """NumPy wxyz quaternion conversion retained for geometry tooling/tests."""

    q = np.asarray(quaternion, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = np.moveaxis(q, -1, 0)
    result = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    result[..., 0, 0] = 1 - 2 * (y * y + z * z)
    result[..., 0, 1] = 2 * (x * y - z * w)
    result[..., 0, 2] = 2 * (x * z + y * w)
    result[..., 1, 0] = 2 * (x * y + z * w)
    result[..., 1, 1] = 1 - 2 * (x * x + z * z)
    result[..., 1, 2] = 2 * (y * z - x * w)
    result[..., 2, 0] = 2 * (x * z - y * w)
    result[..., 2, 1] = 2 * (y * z + x * w)
    result[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return result


def _compact_reference_features(
    projection: Any,
    track_length: jax.Array,
    *,
    include_track_phase: bool,
) -> jax.Array:
    """Build the fixed-width navigation tail for the vision actor."""

    if include_track_phase:
        phase = 2.0 * jnp.pi * projection.progress / track_length
        auxiliary = (
            projection.target_speed,
            jnp.sin(phase),
            jnp.cos(phase),
        )
    else:
        auxiliary = (projection.vertical_error, projection.target_speed)
    return jnp.asarray(
        (
            projection.lateral_error / projection.half_width,
            projection.heading_error / jnp.pi,
            *auxiliary,
        ),
        dtype=jnp.float32,
    )


def _body_specific_force(
    rotation: jax.Array,
    world_acceleration: jax.Array,
) -> jax.Array:
    """Return ideal chassis-frame accelerometer specific force in m/s^2.

    ``EnvState.previous_acceleration`` is the finite-difference world-frame
    translational acceleration from the most recent control step.  An ideal
    accelerometer measures acceleration relative to free fall, so a stationary
    upright vehicle reads approximately +9.81 m/s^2 on its body Z axis.
    """

    gravity_world = jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float32)
    return rotation.T @ (jnp.asarray(world_acceleration, dtype=jnp.float32) - gravity_world)


def _body_relative_reference_waypoints(
    track: Any,
    progress: jax.Array,
    position: jax.Array,
    rotation: jax.Array,
    distances: jax.Array,
) -> jax.Array:
    """Interpolate arc-length route points and return flattened body-frame XY."""

    distances = jnp.asarray(distances, dtype=jnp.float32)
    query = jnp.mod(progress + distances, track.length)
    count = track.reference_points.shape[0]
    indices = jnp.mod(
        jnp.searchsorted(track.cumulative_s, query, side="right") - 1,
        count,
    )
    fraction = (query - track.cumulative_s[indices]) / jnp.maximum(
        track.segment_lengths[indices], 1.0e-8
    )
    starts = track.reference_points[indices]
    ends = track.reference_points[jnp.mod(indices + 1, count)]
    world_points = starts + fraction[:, None] * (ends - starts)
    body_points = (world_points - position) @ rotation
    return body_points[:, :2].reshape(-1)


def _seed_from_key(key: Any) -> int:
    if isinstance(key, (int, np.integer)):
        return int(key)
    values = np.asarray(jax.random.key_data(key), dtype=np.uint32).reshape(-1)
    seed = np.uint64(0)
    for value in values:
        seed = (seed * np.uint64(0x9E3779B1) + np.uint64(value)) & np.uint64(0xFFFFFFFF)
    return int(seed)


def _lane_rng(key: Any, lane: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence((_seed_from_key(key), int(lane))))


def _as_jax_key(key: Any) -> jax.Array:
    if isinstance(key, (int, np.integer)):
        return jax.random.key(int(key))
    return key


def _to_numpy_tree(value: Any) -> Any:
    host = jax.device_get(value)
    return jax.tree.map(
        lambda leaf: np.asarray(leaf) if hasattr(leaf, "dtype") else leaf,
        host,
    )


_RESET_INPUT_FIELDS = (
    "time",
    "qpos",
    "qvel",
    "act",
    "history",
    "qacc_warmstart",
    "plugin_state",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "userdata",
)


def _overwrite_buffer(scratch: jax.Array, value: jax.Array) -> jax.Array:
    """Full-overwrite ``scratch`` while retaining an input/output alias opportunity."""

    value = jnp.asarray(value)
    if scratch.shape != value.shape or scratch.dtype != value.dtype:
        raise ValueError(
            "scratch buffer shape/dtype must match its replacement: "
            f"{scratch.shape}/{scratch.dtype} != {value.shape}/{value.dtype}"
        )
    return jax.lax.dynamic_update_slice(scratch, value, (0,) * scratch.ndim)


def _reset_integration_inputs(data: Any, template: Any) -> Any:
    """Restore MuJoCo integration inputs without replacing Warp-owned storage."""

    return data.replace(
        **{
            name: _overwrite_buffer(getattr(data, name), getattr(template, name))
            for name in _RESET_INPUT_FIELDS
        }
    )


class WarpVisionBatchEnv:
    """Functional RGB/depth environment with one fixed native Warp batch.

    Unlike the scalar MJX state environment, callers must not externally vmap
    this object.  Actions and telemetry already carry ``warp_batch_size`` as
    their leading dimension.  The methods are nevertheless ordinary JAX
    functions and can be staged inside a training ``lax.scan``.
    """

    action_size = 2

    def __init__(self, config: EnvConfig, track: TrackSpec | None = None):
        if config.resolved_backend != "warp" or config.observation.mode == "state":
            raise ValueError("WarpVisionBatchEnv requires a Warp image observation")

        warp_types = _require_mjx_warp()
        self.config = config
        self.batch_size = config.warp_batch_size
        self.track_spec = track or (
            load_track(
                config.track.track,
                search_paths=config.track.search_paths,
                props=config.track.props,
            )
        )

        # Reuse the already-tested scalar JAX state/task helpers.  Only the
        # physics implementation and collision query differ below.
        state_config = replace(
            config,
            backend="mjx",
            observation=replace(config.observation, mode="state"),
        )
        self._core = MjxRacingEnv(
            state_config,
            track=self.track_spec,
            minimum_collision_heightfield_spacing=getattr(
                config.warp_execution,
                "minimum_collision_heightfield_spacing",
                0.0,
            ),
        )
        self.model_mujoco = self._core.model_mujoco
        self.model_ids = self._core.model_ids

        # Preserve the shared model's authored zero heightfield margin.  A
        # positive artificial margin makes MJX-Warp's single-manifold
        # HFIELD-CAPSULE rough contact engage before the physical surfaces
        # touch and can lock a wheel against cross-axle relief.  Retain the
        # float32 CCD tolerance without inflating the colliding geometry.
        terrain_geom = self.model_ids.terrain_geom
        if self.model_mujoco.geom_type[terrain_geom] == mujoco.mjtGeom.mjGEOM_HFIELD:
            self.model_mujoco.geom_gap[terrain_geom] = 0.0
            self.model_mujoco.opt.ccd_tolerance = max(
                float(self.model_mujoco.opt.ccd_tolerance), 1.0e-4
            )

        self.model = mjx.put_model(
            self.model_mujoco,
            impl="warp",
            graph_mode=_graph_mode(config.warp_execution.graph_mode, warp_types),
        )
        self._contact_capacity = (
            self.batch_size * config.warp_execution.contact_capacity_per_world
        )
        self._ccd_contact_capacity = (
            self.batch_size * config.warp_execution.ccd_contact_capacity_per_world
        )
        # Contact capacities are aggregate; constraint capacity is per world.
        self._data_template = mjx.make_data(
            self.model_mujoco,
            impl="warp",
            naconmax=self._contact_capacity,
            naccdmax=self._ccd_contact_capacity,
            njmax=config.warp_execution.constraint_capacity_per_world,
        )
        self._core.model = self.model
        self._core._zero_data = self._data_template

        self._track_arrays = self.track_spec.to_numpy()
        self._reset_wheel_offsets = np.asarray(self._core._reset_wheel_offsets)
        self._reset_wheel_radii = np.asarray(self._core._reset_wheel_radii)
        self._joint_qpos = np.asarray(self._core._joint_qpos)
        self._joint_qvel = np.asarray(self._core._joint_qvel)
        self._route_waypoint_distances = jnp.asarray(
            config.observation.route_waypoint_distances,
            dtype=jnp.float32,
        )
        accelerometer_sensor = int(
            mujoco.mj_name2id(
                self.model_mujoco,
                mujoco.mjtObj.mjOBJ_SENSOR,
                "accelerometer",
            )
        )
        gyro_sensor = int(
            mujoco.mj_name2id(
                self.model_mujoco,
                mujoco.mjtObj.mjOBJ_SENSOR,
                "gyro",
            )
        )
        if accelerometer_sensor < 0 or gyro_sensor < 0:
            raise ValueError("vehicle model must define accelerometer and gyro sensors")
        self._accelerometer_sensor_adr = int(self.model_mujoco.sensor_adr[accelerometer_sensor])
        self._gyro_sensor_adr = int(self.model_mujoco.sensor_adr[gyro_sensor])

        camera_id = int(
            mujoco.mj_name2id(
                self.model_mujoco,
                mujoco.mjtObj.mjOBJ_CAMERA,
                config.observation.camera,
            )
        )
        if camera_id < 0:
            available = tuple(
                mujoco.mj_id2name(self.model_mujoco, mujoco.mjtObj.mjOBJ_CAMERA, index)
                for index in range(self.model_mujoco.ncam)
            )
            raise ValueError(
                f"unknown vehicle camera {config.observation.camera!r}; "
                f"available cameras are {', '.join(available)}"
            )
        self._camera_id = camera_id
        # ``cam_active`` compacts enabled cameras in the renderer buffers.  Keep
        # the source MuJoCo ID for public metadata while decoding packed output
        # with the compact active-camera index.
        self._render_camera_index = 0
        camera_active = [index == camera_id for index in range(self.model_mujoco.ncam)]
        needs_rgb = config.observation.mode in {"rgb", "rgbd"}
        needs_depth = config.observation.mode in {"depth", "rgbd"}
        self.render_context = mjx.create_render_context(
            self.model_mujoco,
            nworld=self.batch_size,
            cam_res=(config.observation.width, config.observation.height),
            render_rgb=needs_rgb,
            render_depth=needs_depth,
            cam_active=camera_active,
            use_textures=needs_rgb,
            use_shadows=False,
        )
        self._render_context = self.render_context.pytree()

        # Compiled entry points are still composable under an outer jit/scan.
        self._compiled_reset = jax.jit(self._reset_jax)
        self._compiled_step = jax.jit(self._step_jax)
        self._compiled_reset_where = jax.jit(self._reset_where_jax)
        self._compiled_reset_where_state = jax.jit(self._reset_where_state_jax)
        self._compiled_privileged = jax.jit(self._privileged_observation_jax)
        # A training refresh rotates one reset candidate through the donated
        # learner carry.  Direct WARP can therefore retain Data, render-token,
        # and observation addresses between executable invocations.  Staged
        # modes deliberately keep their source buffers undonated because their
        # persistent memcpy graph nodes require stable inputs instead.
        refresh_donation = (1, 2) if config.warp_execution.graph_mode == "warp" else ()
        self._compiled_refresh_reset_candidate = jax.jit(
            self._refresh_reset_candidate_jax,
            donate_argnums=refresh_donation,
        )

    @property
    def control_timestep(self) -> float:
        return self.config.vehicle.control_timestep

    @property
    def observation_size(self) -> dict[str, tuple[int, ...]]:
        shape: dict[str, tuple[int, ...]] = {}
        prefix = (
            self.batch_size,
            self.config.observation.height,
            self.config.observation.width,
        )
        if self.config.observation.mode in {"rgb", "rgbd"}:
            shape["rgb"] = (*prefix, 3)
        if self.config.observation.mode in {"depth", "rgbd"}:
            shape["depth"] = (*prefix, 1)
        if self.config.observation.include_proprioception:
            proprioception_size = (
                12 if self.config.observation.proprioception_layout == "sim_to_real" else 15
            )
            shape["proprioception"] = (self.batch_size, proprioception_size)
        return shape

    @property
    def privileged_observation_size(self) -> int:
        # Eight training-only task features are appended to the deployable
        # state observation.  They never enter `_proprioception_lane`; actor
        # layouts contain only their explicitly documented deployable inputs.
        return self._core.observation_size + 8

    def _lane_keys(self, key: Any) -> jax.Array:
        key = _as_jax_key(key)
        return jax.vmap(lambda lane: jax.random.fold_in(key, lane))(
            jnp.arange(self.batch_size, dtype=jnp.uint32)
        )

    def _reset_pose_data(self, key: jax.Array, scratch_data: Any | None = None) -> Any:
        """Create finite reset inputs without invoking an MJX-Warp FFI call."""

        if self.config.reset.mode == "road_randomized":
            position, quaternion = self._core._road_randomized_reset_pose(key)
        else:
            position, quaternion = self._core._authored_reset_pose(key)
        data = (
            self._data_template
            if scratch_data is None
            else _reset_integration_inputs(scratch_data, self._data_template)
        )
        qpos = data.qpos.at[:3].set(position)
        qpos = qpos.at[3:7].set(quaternion)
        return data.replace(
            qpos=qpos,
            qvel=jnp.zeros_like(data.qvel),
            ctrl=jnp.zeros_like(data.ctrl),
            xfrc_applied=jnp.zeros_like(data.xfrc_applied),
        )

    def _reset_state_from_data(self, data: Any) -> WarpBatchState:
        """Initialize task state from finite, already-forwarded physics data."""

        position, _, rotation = self._core._pose(data)
        projection = self._core._effective_projection(
            project_reference(
                self._core.track,
                position,
                rotation[:, 0],
                None,
                self.config.track.projection_window,
            )
        )
        lateral_cost, heading_cost = bounded_frenet_error_costs(projection)
        initial_next_checkpoint, initial_lap_armed, initial_lap_valid = initial_race_task_state(
            self._core.track,
            projection,
            self.config.reset,
        )
        return WarpBatchState(
            data=data,
            step=jnp.asarray(0, dtype=jnp.int32),
            previous_action=self._core._reset_action,
            previous_velocity=data.qvel[:3],
            previous_acceleration=jnp.zeros((3,), dtype=jnp.float32),
            previous_position=position,
            previous_lateral_error_cost=lateral_cost,
            previous_heading_error_cost=heading_cost,
            reference_index=projection.index,
            progress=projection.progress,
            unwrapped_progress=jnp.asarray(0.0, dtype=jnp.float32),
            next_checkpoint=initial_next_checkpoint,
            lap_count=jnp.asarray(0, dtype=jnp.int32),
            lap_armed=initial_lap_armed,
            lap_start_time=jnp.asarray(0.0, dtype=jnp.float32),
            last_lap_time=jnp.asarray(0.0, dtype=jnp.float32),
            best_lap_time=jnp.asarray(1.0e30, dtype=jnp.float32),
            offroad_time=jnp.asarray(0.0, dtype=jnp.float32),
            done=jnp.asarray(False),
            checkpoint_credit=jnp.asarray(0.0, dtype=jnp.float32),
            lap_valid=initial_lap_valid,
            lap_offroad_exposure=jnp.asarray(0.0, dtype=jnp.float32),
        )

    def _reset_lane(self, key: jax.Array) -> WarpBatchState:
        data = self._reset_pose_data(key)
        return self._settled_reset_state(data)

    def _refresh_reset_lane(
        self,
        key: jax.Array,
        scratch_state: WarpBatchState,
    ) -> WarpBatchState:
        data = self._reset_pose_data(key, scratch_state.data)
        return self._settled_reset_state(data)

    def _settled_reset_state(self, data: Any) -> WarpBatchState:
        data = mjx.forward(self.model, data)
        data = self._core._settle(data)
        data = data.replace(qvel=jnp.zeros_like(data.qvel), ctrl=jnp.zeros_like(data.ctrl))
        data = mjx.forward(self.model, data)
        return self._reset_state_from_data(data)

    def _collision_lane(self, data: Any, lane_id: jax.Array) -> jax.Array:
        """Query only active aggregate contacts belonging to ``lane_id``."""

        # MJX-Warp 3.12 keeps packed contacts in its implementation PyTree and
        # exposes no public device-side contact accessor.  Keep this isolated and
        # version-pinned instead of materializing contacts through the host.
        impl = data._impl
        geoms = impl.contact__geom
        capacity_index = jnp.arange(geoms.shape[0], dtype=jnp.int32)
        active_count = jnp.minimum(
            jnp.asarray(impl.nacon).reshape(-1)[0],
            jnp.asarray(geoms.shape[0], dtype=jnp.int32),
        )
        active = (
            (capacity_index < active_count)
            & (impl.contact__worldid == lane_id)
            & (impl.contact__dist < 0.0)
        )
        chassis = self.model_ids.chassis_collision_geom
        chassis_contact = (geoms[:, 0] == chassis) | (geoms[:, 1] == chassis)
        return jnp.any(active & chassis_contact)

    @staticmethod
    def _kinematics_invalid(data: Any) -> jax.Array:
        return ~(jnp.all(jnp.isfinite(data.qpos)) & jnp.all(jnp.isfinite(data.qvel)))

    def _step_lane(
        self,
        key: jax.Array,
        lane_id: jax.Array,
        state: WarpBatchState,
        action: jax.Array,
    ) -> tuple[WarpBatchState, jax.Array, jax.Array, StepInfo]:
        del key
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
        preexisting_unrecoverable = self._kinematics_invalid(state.data)
        # Do not place an MJX-Warp FFI call in lane-local lax.cond.  Data.where
        # understands Warp's global contact buffers and replaces every ordinary
        # per-world field with the finite, internally consistent template.
        data = state.data.where(preexisting_unrecoverable, self._data_template)
        prephysics_data = data
        _, traction, resistance, _ = self._core._surface_state(data)
        data, physics_model = self._core._apply_control(
            data, physical_action, traction, resistance
        )

        # Decimation is static configuration.  Python unrolling gives XLA a
        # fixed ordered sequence of FFI calls and avoids loop-level custom-vmap
        # control flow in the hot path.
        for _ in range(self.config.vehicle.control_decimation):
            data = mjx.step(physics_model, data)
        stepped_unrecoverable = self._kinematics_invalid(data)
        # A diverged terminal transition falls back to the complete pre-step
        # data, including all derived fields.  The flag is retained below.
        data = data.where(stepped_unrecoverable, prephysics_data)
        position, _, rotation = self._core._pose(data)
        linear, _ = self._core._body_velocity(data, rotation)
        displacement = jnp.linalg.norm(position - state.previous_position)
        implausible_motion = displacement > self._core._maximum_progress_distance
        projection = self._core._effective_projection(
            project_reference(
                self._core.track,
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
        surface_ids, traction, resistance, offroad_fraction = self._core._surface_state(data)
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
        collision = self._collision_lane(data, lane_id)
        rollover = (
            jnp.dot(rotation[:, 2], projection.up_axis) < self.config.episode.rollover_up_z
        )
        unrecoverable = preexisting_unrecoverable | stepped_unrecoverable | implausible_motion
        sustained_offroad = offroad_time >= self.config.episode.offroad_grace_seconds
        terminated = collision | rollover | sustained_offroad | unrecoverable
        race = update_race_state(
            self._core.track,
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
            self._core._maximum_progress_distance,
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
        wheel_speed = (
            jnp.mean(data.qvel[self._core._wheel_qvel]) * self.config.vehicle.wheel_radius
        )
        speed = linear[0]
        slip = jnp.abs(wheel_speed - speed) / jnp.maximum(jnp.abs(speed), 0.5)
        world_velocity = data.qvel[:3]
        track_speed = jnp.dot(world_velocity, projection.tangent)
        acceleration = (world_velocity - state.previous_velocity) / self.control_timestep
        terms = reward_terms(
            track=self._core.track,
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
            projection.continuity_valid, projection.index, state.reference_index
        )
        retained_progress = jnp.where(
            projection.continuity_valid, projection.progress, state.progress
        )
        lateral_cost, heading_cost = bounded_frenet_error_costs(projection)
        retained_lateral_cost = jnp.where(
            projection.continuity_valid,
            lateral_cost,
            state.previous_lateral_error_cost,
        )
        retained_heading_cost = jnp.where(
            projection.continuity_valid,
            heading_cost,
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
            previous_lateral_error_cost=retained_lateral_cost,
            previous_heading_error_cost=retained_heading_cost,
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
        )
        return next_state, reward, done, info

    def _proprioception_lane(self, state: WarpBatchState) -> jax.Array:
        position, _, rotation = self._core._pose(state.data)
        linear, angular = self._core._body_velocity(state.data, rotation)
        projection = self._core._effective_projection(
            project_reference(
                self._core.track,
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
        if self.config.observation.proprioception_layout == "sim_to_real":
            # Read the authored IMU site directly.  MuJoCo's accelerometer
            # includes the site's angular/centripetal acceleration and reports
            # proper acceleration in the local site frame; the gyro uses that
            # same frame.  The fallback keeps lightweight geometry unit tests
            # independent of a compiled sensor array.
            if hasattr(self, "_accelerometer_sensor_adr"):
                sensor_data = state.data.sensordata
                specific_force = jax.lax.dynamic_slice_in_dim(
                    sensor_data,
                    self._accelerometer_sensor_adr,
                    3,
                )
                angular = jax.lax.dynamic_slice_in_dim(
                    sensor_data,
                    self._gyro_sensor_adr,
                    3,
                )
            else:
                specific_force = _body_specific_force(rotation, state.previous_acceleration)
            route_waypoints = _body_relative_reference_waypoints(
                self._core.track,
                projection.progress,
                position,
                rotation,
                self._route_waypoint_distances,
            )
            # Deployable 12-value contract: gyro XYZ, accelerometer XYZ,
            # previous normalized (steering, target-speed) action, then near
            # and far route waypoints in body-frame XY.  There is deliberately
            # no body velocity, Frenet error, speed profile, phase, map ID,
            # wheel/contact state, suspension state, or absolute world pose.
            return jnp.concatenate(
                (
                    angular,
                    specific_force,
                    state.previous_action,
                    route_waypoints,
                ),
                dtype=jnp.float32,
            )
        gravity = rotation.T @ jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float32)
        # Depth reveals local relief but not the authored route through an
        # otherwise continuous heightfield.  Track phase lets a fixed-track
        # policy anticipate left versus right turns.  Keep target speed as a
        # curvature/terrain cue and omit only body-frame gravity Z (which is
        # nearly constant while upright) to preserve the documented 15 values.
        reference = _compact_reference_features(
            projection,
            self._core.track.length,
            include_track_phase=self.config.observation.include_track_phase,
        )
        gravity_features = (
            gravity[:2] if self.config.observation.include_track_phase else gravity
        )
        return jnp.concatenate(
            (linear, angular, gravity_features, state.previous_action, reference),
            dtype=jnp.float32,
        )

    def _render_jax(self, state: WarpBatchState) -> tuple[VisionObservation, WarpBatchState]:
        # The context already owns exactly ``batch_size`` native render worlds.
        # Pass the complete batched Data once, then decode each packed row.  The
        # Data returned by both FFI calls carries the ordered execution token.
        data = mjx.refit_bvh(self.model, state.data, self._render_context)
        rgb_packed, depth_packed, data = mjx.render(self.model, data, self._render_context)
        state = state.replace(data=data)
        proprioception = jax.vmap(self._proprioception_lane)(state)
        rgb = None
        depth = None
        if self.config.observation.mode in {"rgb", "rgbd"}:
            rgb_normalized = jax.vmap(mjx.get_rgb, in_axes=(None, None, 0))(
                self._render_context, self._render_camera_index, rgb_packed
            )
            rgb = jnp.rint(jnp.clip(rgb_normalized, 0.0, 1.0) * 255.0).astype(jnp.uint8)
        if self.config.observation.mode in {"depth", "rgbd"}:
            depth_normalized = jax.vmap(mjx.get_depth, in_axes=(None, None, 0, None))(
                self._render_context,
                self._render_camera_index,
                depth_packed,
                self.config.observation.depth_max,
            )
            depth = jnp.clip(
                depth_normalized
                * jnp.asarray(self.config.observation.depth_max, dtype=jnp.float32),
                jnp.asarray(self.config.observation.depth_min, dtype=jnp.float32),
                jnp.asarray(self.config.observation.depth_max, dtype=jnp.float32),
            )
        return (
            VisionObservation(
                rgb=rgb,
                depth=depth,
                proprioception=(
                    proprioception if self.config.observation.include_proprioception else None
                ),
            ),
            state,
        )

    def _reset_jax(self, key: Any) -> tuple[VisionObservation, WarpBatchState]:
        state = jax.vmap(self._reset_lane)(self._lane_keys(key))
        return self._render_jax(state)

    @staticmethod
    def _overwrite_observation(
        scratch: VisionObservation,
        rendered: VisionObservation,
    ) -> VisionObservation:
        def overwrite(name: str) -> Any:
            scratch_value = getattr(scratch, name)
            rendered_value = getattr(rendered, name)
            if scratch_value is None or rendered_value is None:
                if scratch_value is not None or rendered_value is not None:
                    raise ValueError(
                        f"scratch observation {name} presence does not match rendering"
                    )
                return None
            return _overwrite_buffer(scratch_value, rendered_value)

        return VisionObservation(
            rgb=overwrite("rgb"),
            depth=overwrite("depth"),
            proprioception=overwrite("proprioception"),
        )

    def _refresh_reset_candidate_jax(
        self,
        key: Any,
        scratch_state: WarpBatchState,
        scratch_observation: VisionObservation,
    ) -> tuple[VisionObservation, WarpBatchState]:
        state = jax.vmap(self._refresh_reset_lane)(
            self._lane_keys(key),
            scratch_state,
        )
        rendered, state = self._render_jax(state)
        return self._overwrite_observation(scratch_observation, rendered), state

    def _step_jax(
        self, key: Any, state: WarpBatchState, action: jax.Array
    ) -> tuple[VisionObservation, WarpBatchState, jax.Array, jax.Array, StepInfo]:
        lane_ids = jnp.arange(self.batch_size, dtype=jnp.int32)
        next_state, reward, done, info = jax.vmap(self._step_lane)(
            self._lane_keys(key), lane_ids, state, jnp.asarray(action, dtype=jnp.float32)
        )
        observation, next_state = self._render_jax(next_state)
        return observation, next_state, reward, done, info

    @staticmethod
    def _select_task_leaf(mask: jax.Array, candidate: jax.Array, live: jax.Array) -> jax.Array:
        predicate = mask.reshape((mask.shape[0],) + (1,) * (candidate.ndim - 1))
        return jnp.where(predicate, candidate, live)

    def _merge_reset_candidate_jax(
        self,
        live_state: WarpBatchState,
        candidate_state: WarpBatchState,
        mask: jax.Array,
    ) -> WarpBatchState:
        """Purely select cached reset lanes without physics or rendering FFI."""

        mask = jnp.asarray(mask, dtype=jnp.bool_)
        data = jax.vmap(lambda live, new, done: live.where(done, new))(
            live_state.data, candidate_state.data, mask
        )
        values: dict[str, Any] = {"data": data}
        for name in WarpBatchState.__dataclass_fields__:
            if name == "data":
                continue
            values[name] = self._select_task_leaf(
                mask,
                getattr(candidate_state, name),
                getattr(live_state, name),
            )
        return WarpBatchState(**values)

    def merge_reset_candidate(
        self,
        live_state: WarpBatchState,
        candidate_state: WarpBatchState,
        mask: Any,
    ) -> WarpBatchState:
        """Merge a precomputed settled reset batch into selected live lanes.

        This method contains no MJX-Warp FFI calls and is safe in a direct-WARP
        rollout scan.  Aggregate contact buffers remain those of ``live_state``;
        the next ordinary ``step`` rebuilds them for the merged world poses.
        Training should cache ``candidate_state`` (and its observation) once per
        compiled update and pure-select both with the same mask.
        """

        mask = jnp.asarray(mask, dtype=jnp.bool_)
        if mask.shape != (self.batch_size,):
            raise ValueError(
                f"Warp reset mask must have shape ({self.batch_size},), got {mask.shape}"
            )
        return self._merge_reset_candidate_jax(live_state, candidate_state, mask)

    def _reset_where_state_jax(
        self, key: Any, state: WarpBatchState, mask: jax.Array
    ) -> WarpBatchState:
        mask = jnp.asarray(mask, dtype=jnp.bool_)
        # Direct-WARP CUDA graphs cannot be captured underneath JAX control
        # flow.  Settle a separate candidate batch and execute the merge/forward
        # unconditionally.  Compiled PPO uses ``merge_reset_candidate`` with a
        # once-per-update cache, so this exact explicit-reset path is not hot.
        candidate = jax.vmap(self._reset_lane)(self._lane_keys(key))
        merged = self._merge_reset_candidate_jax(state, candidate, mask)
        # Rebuild all derived and aggregate contact data after the merge.
        rebuilt = jax.vmap(lambda lane: mjx.forward(self.model, lane))(merged.data)
        # Restore every ordinary unmasked leaf bit-for-bit while retaining the
        # rebuilt aggregate contact/constraint buffers from ``rebuilt``.
        data = jax.vmap(lambda new, live, done: new.where(~done, live))(
            rebuilt, state.data, mask
        )
        return merged.replace(data=data)

    def _reset_where_jax(
        self, key: Any, state: WarpBatchState, mask: jax.Array
    ) -> tuple[VisionObservation, WarpBatchState]:
        state = self._reset_where_state_jax(key, state, mask)
        return self._render_jax(state)

    def _privileged_observation_jax(self, state: WarpBatchState) -> jax.Array:
        vehicle_state = jax.vmap(self._core._observe)(state)
        current_time = state.step.astype(jnp.float32) * self.control_timestep
        duration = jnp.asarray(self.config.episode.duration_seconds, dtype=jnp.float32)
        checkpoint_count = max(int(self._core.track.checkpoint_s.shape[0]), 1)
        current_lap_fraction = jnp.where(
            state.lap_armed,
            jnp.clip((current_time - state.lap_start_time) / duration, 0.0, 1.0),
            0.0,
        )
        episode_fraction = jnp.clip(current_time / duration, 0.0, 1.0)
        exposure_limit = jnp.asarray(
            self.config.reward.lap_offroad_exposure_limit,
            dtype=jnp.float32,
        )
        offroad_grace = jnp.asarray(
            self.config.episode.offroad_grace_seconds,
            dtype=jnp.float32,
        )
        task_state = jnp.stack(
            (
                state.lap_armed.astype(jnp.float32),
                state.lap_valid.astype(jnp.float32),
                jnp.clip(
                    state.next_checkpoint.astype(jnp.float32) / checkpoint_count,
                    0.0,
                    1.0,
                ),
                jnp.clip(state.checkpoint_credit / checkpoint_count, 0.0, 1.0),
                current_lap_fraction,
                episode_fraction,
                jnp.clip(state.lap_offroad_exposure / exposure_limit, 0.0, 1.0),
                jnp.clip(state.offroad_time / offroad_grace, 0.0, 1.0),
            ),
            axis=-1,
        )
        result = jnp.concatenate((vehicle_state, task_state), axis=-1)
        if result.shape != (self.batch_size, self.privileged_observation_size):
            raise RuntimeError(
                "privileged observation shape disagrees with its static contract: "
                f"{result.shape} != ({self.batch_size}, "
                f"{self.privileged_observation_size})"
            )
        return result

    def _public_observation(self, observation: VisionObservation) -> VisionObservation:
        if self.config.observation.array_backend == "jax":
            return observation
        return _to_numpy_tree(observation)

    def reset(self, key: Any) -> tuple[VisionObservation, WarpBatchState]:
        observation, state = self._compiled_reset(_as_jax_key(key))
        return self._public_observation(observation), state

    def refresh_reset_candidate(
        self,
        key: Any,
        scratch_state: WarpBatchState,
        scratch_observation: VisionObservation,
    ) -> tuple[VisionObservation, WarpBatchState]:
        """Refresh a carried reset candidate in donation-compatible buffers.

        This device-only training primitive preserves the scratch Data's Warp
        storage and ordered renderer token while restoring clean integration
        inputs, settling the sampled pose, and rendering its observation.  In
        direct-WARP mode both scratch arguments are donated and must not be used
        after this call.  Ordinary callers should continue to use ``reset`` or
        ``reset_where``.
        """

        if self.config.observation.array_backend != "jax":
            raise ValueError("refresh_reset_candidate requires array_backend='jax'")
        if scratch_state.step.shape != (self.batch_size,):
            raise ValueError(
                "scratch reset state must carry the fixed native world axis: "
                f"{scratch_state.step.shape} != ({self.batch_size},)"
            )
        return self._compiled_refresh_reset_candidate(
            _as_jax_key(key),
            scratch_state,
            scratch_observation,
        )

    def step(
        self, key: Any, state: WarpBatchState, action: Any
    ) -> tuple[VisionObservation, WarpBatchState, Any, Any, StepInfo]:
        action = jnp.asarray(action, dtype=jnp.float32)
        if action.shape != (self.batch_size, self.action_size):
            raise ValueError(
                "Warp actions must have shape "
                f"({self.batch_size}, {self.action_size}), got {action.shape}"
            )
        observation, next_state, reward, done, info = self._compiled_step(
            _as_jax_key(key), state, action
        )
        if self.config.observation.array_backend == "numpy":
            return (
                self._public_observation(observation),
                next_state,
                _to_numpy_tree(reward),
                _to_numpy_tree(done),
                _to_numpy_tree(info),
            )
        return observation, next_state, reward, done, info

    def reset_where_state(self, key: Any, state: WarpBatchState, mask: Any) -> WarpBatchState:
        """Exactly reset/settle masked lanes without producing an observation.

        Direct-WARP executes this path unconditionally.  Hot rollout scans
        should precompute one reset batch and use ``merge_reset_candidate``.
        """

        mask = jnp.asarray(mask, dtype=jnp.bool_)
        if mask.shape != (self.batch_size,):
            raise ValueError(
                f"Warp reset mask must have shape ({self.batch_size},), got {mask.shape}"
            )
        return self._compiled_reset_where_state(_as_jax_key(key), state, mask)

    def reset_where(
        self, key: Any, state: WarpBatchState, mask: Any
    ) -> tuple[VisionObservation, WarpBatchState]:
        """Deterministically reset selected native worlds and leave others intact."""

        mask = jnp.asarray(mask, dtype=jnp.bool_)
        if mask.shape != (self.batch_size,):
            raise ValueError(
                f"Warp reset mask must have shape ({self.batch_size},), got {mask.shape}"
            )
        observation, next_state = self._compiled_reset_where(_as_jax_key(key), state, mask)
        return self._public_observation(observation), next_state

    def privileged_observation(self, state: WarpBatchState) -> Any:
        result = self._compiled_privileged(state)
        if self.config.observation.array_backend == "numpy":
            return _to_numpy_tree(result)
        return result

    # The following geometry helpers retain useful deterministic tooling
    # behavior without participating in the on-device simulation path.
    def _road_frame_at_fraction(
        self, reference_fraction: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        reference = self.track_spec.reference_line
        progress = (reference_fraction % 1.0) * reference.total_length
        count = reference.points.shape[0]
        index = int(
            np.mod(
                np.searchsorted(reference.cumulative_s, progress, side="right") - 1,
                count,
            )
        )
        next_index = (index + 1) % count
        fraction = (progress - reference.cumulative_s[index]) / max(
            float(reference.segment_lengths[index]), 1e-8
        )
        point = reference.points[index] + fraction * (
            reference.points[next_index] - reference.points[index]
        )
        tangent = (1.0 - fraction) * reference.tangents[index] + fraction * (
            reference.tangents[next_index]
        )
        tangent /= max(float(np.linalg.norm(tangent)), 1e-8)
        lateral = (1.0 - fraction) * reference.lateral_axes[index] + fraction * (
            reference.lateral_axes[next_index]
        )
        lateral -= float(np.dot(lateral, tangent)) * tangent
        lateral /= max(float(np.linalg.norm(lateral)), 1e-8)
        up = np.cross(tangent, lateral)
        up /= max(float(np.linalg.norm(up)), 1e-8)
        up_hint = (1.0 - fraction) * reference.up_axes[index] + fraction * (
            reference.up_axes[next_index]
        )
        if float(np.dot(up, up_hint)) < 0.0:
            lateral, up = -lateral, -up
        widths = (1.0 - fraction) * reference.widths[index] + fraction * (
            reference.widths[next_index]
        )
        return point, tangent, lateral, up, widths

    def _road_reset_pose(
        self, reference_fraction: float, lateral_fraction: float, heading_error: float
    ) -> tuple[np.ndarray, np.ndarray]:
        point, tangent, lateral, up, widths = self._road_frame_at_fraction(reference_fraction)
        cosine, sine = math.cos(heading_error), math.sin(heading_error)
        rotation = np.column_stack(
            (
                cosine * tangent + sine * lateral,
                -sine * tangent + cosine * lateral,
                up,
            )
        )
        quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quaternion, rotation.reshape(-1))
        quaternion /= max(float(np.linalg.norm(quaternion)), 1e-8)
        quaternion = np.where(quaternion[0] < 0.0, -quaternion, quaternion)
        wheel_offsets_world = self._reset_wheel_offsets @ rotation.T
        footprint_half_width = float(np.max(np.abs(wheel_offsets_world @ lateral)))
        lateral_fraction = float(np.clip(lateral_fraction, -1.0, 1.0))
        side_width = float(widths[0 if lateral_fraction >= 0.0 else 1])
        usable_width = max(
            side_width - self.config.reset.corridor_edge_margin - footprint_half_width,
            0.0,
        )
        position = np.asarray(
            point + lateral_fraction * usable_width * lateral, dtype=np.float64
        )
        for _ in range(6):
            wheel_centers = position + wheel_offsets_world
            tire_bottoms = wheel_centers - self._reset_wheel_radii[:, None] * up
            terrain_height = self.track_spec.sample_height(tire_bottoms[:, :2])
            terrain_points = tire_bottoms.copy()
            terrain_points[:, 2] = terrain_height
            clearance = np.sum((tire_bottoms - terrain_points) * up, axis=-1)
            position += float(np.max(self.config.reset.contact_margin - clearance)) * up
        return position.astype(np.float32), quaternion.astype(np.float32)

    def _sample_reset_poses(
        self, key: Any, lane_indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        positions = np.empty((len(lane_indices), 3), dtype=np.float32)
        quaternions = np.empty((len(lane_indices), 4), dtype=np.float32)
        spawn_count = self._track_arrays.spawn_positions.shape[0]
        configured_spawn = self.config.reset.authored_spawn_index
        if configured_spawn is not None and configured_spawn >= spawn_count:
            raise ValueError(
                "authored_spawn_index is outside the track's spawn-pose range: "
                f"{configured_spawn} >= {spawn_count}"
            )
        for output_index, lane in enumerate(lane_indices):
            rng = _lane_rng(key, int(lane))
            if self.config.reset.mode == "road_randomized":
                phase = np.mod(
                    self.config.reset.reference_fraction_start
                    + self.config.reset.reference_fraction_span * rng.random(),
                    1.0,
                )
                lateral = rng.uniform(*self.config.reset.lateral_offset_fraction_range)
                heading = rng.uniform(*self.config.reset.heading_error_range)
                if self.config.reset.road_heading_mode == "bidirectional" and bool(
                    rng.integers(0, 2)
                ):
                    heading += math.pi
                position, quaternion = self._road_reset_pose(phase, lateral, heading)
            else:
                spawn_index = (
                    int(rng.integers(0, spawn_count))
                    if configured_spawn is None
                    else configured_spawn
                )
                position = self._track_arrays.spawn_positions[spawn_index].copy()
                position[:2] += rng.uniform(
                    -self.config.vehicle.spawn_xy_noise,
                    self.config.vehicle.spawn_xy_noise,
                    size=2,
                )
                base = self._track_arrays.spawn_quaternions_wxyz[spawn_index]
                yaw = rng.uniform(
                    -self.config.vehicle.spawn_yaw_noise,
                    self.config.vehicle.spawn_yaw_noise,
                )
                cosine, sine = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
                w, x, y, z = base
                quaternion = np.asarray(
                    (
                        cosine * w - sine * z,
                        cosine * x - sine * y,
                        cosine * y + sine * x,
                        cosine * z + sine * w,
                    ),
                    dtype=np.float32,
                )
            positions[output_index] = position
            quaternions[output_index] = quaternion
        return positions, quaternions


__all__ = ["WarpVisionBatchEnv"]

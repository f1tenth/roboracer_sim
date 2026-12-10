"""Evaluation, checkpointing, and replay helpers shared by training examples."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import flax.serialization
import jax
import numpy as np

from ..env_types import TerminationCode
from ..host_transfer import device_get_packed

REWARD_COMPONENT_NAMES = (
    "progress",
    "cross_track",
    "heading",
    "lateral_error_improvement",
    "heading_error_improvement",
    "speed_tracking",
    "lap_completion",
    "lap_time",
    "offroad",
    "reverse",
    "stall",
    "slip",
    "action_rate",
    "jerk",
    "collision",
    "rollover",
    "unrecoverable",
    "checkpoint_progress",
    "lap_arming",
    "lap_invalidation",
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Summary returned by deterministic policy evaluation."""

    return_: float
    steps: int
    completed_laps: int
    termination_reason: str
    rollout_path: Path | None = None
    distance_m: float = 0.0
    final_absolute_lateral_error_m: float = 0.0
    final_absolute_heading_error_rad: float = 0.0


def _jsonable(value: Any) -> Any:
    """Convert static configuration metadata without materializing device state."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        # Programmatic TrackSpecs can be enormous; identity is sufficient in a manifest.
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    return repr(value)


def save_checkpoint(
    path: str | os.PathLike[str],
    params: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save Flax parameters and a neighboring JSON metadata file."""

    destination = Path(path).expanduser()
    if destination.suffix == "":
        destination = destination / "parameters.msgpack"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_bytes(flax.serialization.to_bytes(params))
    os.replace(temporary, destination)
    metadata_path = destination.with_suffix(destination.suffix + ".json")
    metadata_tmp = metadata_path.with_name(f".{metadata_path.name}.tmp")
    metadata_tmp.write_text(
        json.dumps(_jsonable(dict(metadata or {})), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(metadata_tmp, metadata_path)
    return destination


def load_checkpoint(path: str | os.PathLike[str], target: Any) -> Any:
    """Restore a checkpoint into a known parameter-tree template."""

    return flax.serialization.from_bytes(target, Path(path).expanduser().read_bytes())


def _host(value: Any) -> Any:
    """``value`` on the host: copied from the device only if it lives there.

    ``jax.device_get`` walks its argument as a pytree even for a plain NumPy
    value, which costs microseconds per call; a replay frame reads dozens of
    already-copied scalars per car per step, so skip it for those.
    """

    return jax.device_get(value) if isinstance(value, jax.Array) else value


def _host_scalar(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    result = float(np.asarray(_host(value)).reshape(()))
    return result if math.isfinite(result) else default


def _host_bool(value: Any) -> bool:
    return bool(np.asarray(_host(value)).reshape(()))


def _optional_lap_time(value: Any) -> np.float32:
    """Encode a missing lap time as NaN for fixed-shape replay frame arrays."""

    if value is None:
        return np.float32(np.nan)
    result = float(np.asarray(_host(value)).reshape(()))
    if not math.isfinite(result) or result <= 0.0 or result >= 1.0e30:
        return np.float32(np.nan)
    return np.float32(result)


def _termination_reason(info: Any, done: bool) -> str:
    if not done:
        return "evaluation_limit"

    code_value = getattr(info, "termination_code", None)
    if code_value is not None:
        code = int(_host_scalar(code_value))
        reasons = {
            int(TerminationCode.COLLISION): "collision",
            int(TerminationCode.ROLLOVER): "rollover",
            int(TerminationCode.SUSTAINED_OFFROAD): "offroad",
            int(TerminationCode.UNRECOVERABLE): "unrecoverable",
        }
        if code in reasons:
            return reasons[code]

    if _host_bool(getattr(info, "terminated", False)):
        if _host_bool(getattr(info, "collision", False)):
            return "collision"
        if _host_bool(getattr(info, "rollover", False)):
            return "rollover"
        if _host_bool(getattr(info, "unrecoverable", False)):
            return "unrecoverable"
        if _host_bool(getattr(info, "offroad", False)):
            return "offroad"
    if _host_bool(getattr(info, "truncated", False)):
        return "time_limit"
    # Compatibility fallback for compact third-party/fake StepInfo objects that
    # predate explicit terminated/truncated causes.
    if _host_bool(getattr(info, "collision", False)):
        return "collision"
    if _host_bool(getattr(info, "rollover", False)):
        return "rollover"
    if _host_bool(getattr(info, "unrecoverable", False)):
        return "unrecoverable"
    if _host_bool(getattr(info, "offroad", False)):
        return "offroad"
    return "terminated"


def _pose_fields(state: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = getattr(state, "data", None)
    if data is not None and hasattr(data, "qpos"):
        qpos = np.asarray(_host(data.qpos))
        qvel = np.asarray(_host(data.qvel))
        return (
            np.asarray(qpos[:3], dtype=np.float32),
            np.asarray(qpos[3:7], dtype=np.float32),
            np.asarray(qvel[:3], dtype=np.float32),
        )
    position = np.asarray(
        _host(getattr(state, "previous_position", np.zeros(3))), dtype=np.float32
    )
    velocity = np.asarray(
        _host(getattr(state, "previous_velocity", np.zeros(3))), dtype=np.float32
    )
    return (
        position.reshape(3),
        np.asarray((1.0, 0.0, 0.0, 0.0), np.float32),
        velocity.reshape(3),
    )


def _vehicle_joint_fields(
    state: Any,
    model: Any | None,
    model_ids: Any | None,
) -> dict[str, np.ndarray]:
    """Extract MJCF articulation coordinates for browser playback.

    MuJoCo does not guarantee contiguous qpos addresses, so replay export uses
    ``jnt_qposadr`` rather than depending on the current vehicle XML layout.
    Environments without a native MuJoCo model retain the compact legacy frame
    schema.
    """

    data = getattr(state, "data", None)
    if model is None or model_ids is None or data is None or not hasattr(data, "qpos"):
        return {}

    qpos = np.asarray(_host(data.qpos))
    if qpos.ndim != 1:
        raise ValueError("replay export requires an unbatched MuJoCo qpos vector")
    qpos_addresses = np.asarray(model.jnt_qposadr, dtype=np.int64)

    def joint_positions(name: str, expected_size: int) -> np.ndarray:
        joint_ids = np.asarray(getattr(model_ids, name), dtype=np.int64)
        if joint_ids.shape != (expected_size,):
            raise ValueError(
                f"{name} must contain {expected_size} scalar vehicle joints, "
                f"got shape {joint_ids.shape}"
            )
        return np.asarray(qpos[qpos_addresses[joint_ids]], dtype=np.float32)

    return {
        "steering_angles": joint_positions("steering_joints", 2),
        "suspension_displacements": joint_positions("suspension_joints", 4),
        "wheel_angles": joint_positions("wheel_joints", 4),
    }


_STATE_FIELDS = (
    "progress",
    "lap_count",
    "last_lap_time",
    "best_lap_time",
    "previous_position",
    "previous_velocity",
)


def _host_view(state: Any, info: Any, action: Any, reward: Any) -> tuple[Any, ...]:
    """Copy what a replay frame reads from the device in one transfer.

    Reading some forty scalars one by one waits on the accelerator forty
    times; one ``device_get`` of the lot waits once.
    """

    data = getattr(state, "data", None)
    wanted: dict[str, Any] = {
        name: getattr(state, name) for name in _STATE_FIELDS if hasattr(state, name)
    }
    if data is not None and hasattr(data, "qpos"):
        wanted["qpos"], wanted["qvel"] = data.qpos, data.qvel
    host, info, action, reward = device_get_packed((wanted, info, action, reward))
    view = SimpleNamespace(**{k: v for k, v in host.items() if k not in ("qpos", "qvel")})
    if "qpos" in host:
        view.data = SimpleNamespace(qpos=host["qpos"], qvel=host["qvel"])
    return view, info, action, reward


def _frame(
    state: Any,
    action: Any,
    reward: Any,
    info: Any,
    *,
    vehicle_model: Any | None = None,
    model_ids: Any | None = None,
    env: Any | None = None,
) -> dict[str, Any]:
    device_state = state
    state, info, action, reward = _host_view(state, info, action, reward)
    lidar = _lidar_fields(env, device_state, info)
    position, orientation, velocity = _pose_fields(state)
    terms = getattr(info, "rewards", None)
    components = np.asarray(
        [_host_scalar(getattr(terms, name, 0.0)) for name in REWARD_COMPONENT_NAMES],
        dtype=np.float32,
    )

    def metric(name: str, default: Any = 0.0) -> Any:
        value = getattr(info, name, None)
        return getattr(state, name, default) if value is None else value

    frame = {
        "position": position,
        "orientation": orientation,
        "linear_velocity": velocity,
        "action": np.asarray(_host(action), dtype=np.float32),
        "reward": np.float32(_host_scalar(reward)),
        "reward_components": components,
        "progress": np.float32(_host_scalar(metric("progress"))),
        "progress_delta": np.float32(_host_scalar(getattr(info, "progress_delta", 0.0))),
        "projected_progress_delta": np.float32(
            _host_scalar(getattr(info, "projected_progress_delta", 0.0))
        ),
        "credited_progress_delta": np.float32(
            _host_scalar(getattr(info, "credited_progress_delta", 0.0))
        ),
        "offroad_fraction": np.float32(_host_scalar(getattr(info, "offroad_fraction", 0.0))),
        "projection_continuity_valid": np.bool_(
            _host_bool(getattr(info, "projection_continuity_valid", info is None))
        ),
        "projection_valid": np.bool_(
            _host_bool(getattr(info, "projection_valid", info is None))
        ),
        "lateral_error": np.float32(_host_scalar(getattr(info, "lateral_error", 0.0))),
        "vertical_error": np.float32(_host_scalar(getattr(info, "vertical_error", 0.0))),
        "heading_error": np.float32(_host_scalar(getattr(info, "heading_error", 0.0))),
        "pitch_error": np.float32(_host_scalar(getattr(info, "pitch_error", 0.0))),
        "speed": np.float32(_host_scalar(getattr(info, "speed", 0.0))),
        "track_speed": np.float32(_host_scalar(getattr(info, "track_speed", 0.0))),
        "target_speed": np.float32(_host_scalar(getattr(info, "target_speed", 0.0))),
        "slip": np.float32(_host_scalar(getattr(info, "slip", 0.0))),
        "surface_id": np.int32(_host_scalar(getattr(info, "surface_id", 0))),
        "surface_traction": np.float32(_host_scalar(getattr(info, "surface_traction", 0.0))),
        "surface_rolling_resistance": np.float32(
            _host_scalar(getattr(info, "surface_rolling_resistance", 0.0))
        ),
        "lap_count": np.int32(_host_scalar(metric("lap_count"))),
        "current_lap_time": np.float32(_host_scalar(getattr(info, "current_lap_time", 0.0))),
        "last_lap_time": _optional_lap_time(metric("last_lap_time", None)),
        "best_lap_time": _optional_lap_time(metric("best_lap_time", None)),
        "lap_completed": np.bool_(_host_bool(getattr(info, "lap_completed", False))),
        "collision": np.bool_(_host_bool(getattr(info, "collision", False))),
        "rollover": np.bool_(_host_bool(getattr(info, "rollover", False))),
        "offroad": np.bool_(_host_bool(getattr(info, "offroad", False))),
        "offroad_event": np.bool_(_host_bool(getattr(info, "offroad_event", False))),
        "unrecoverable": np.bool_(_host_bool(getattr(info, "unrecoverable", False))),
        "terminated": np.bool_(_host_bool(getattr(info, "terminated", False))),
        "truncated": np.bool_(_host_bool(getattr(info, "truncated", False))),
        "termination_code": np.int32(_host_scalar(getattr(info, "termination_code", 0))),
        "truncation_code": np.int32(_host_scalar(getattr(info, "truncation_code", 0))),
    }
    frame.update(_vehicle_joint_fields(state, vehicle_model, model_ids))
    frame.update(lidar)
    return frame


def _lidar_fields(env: Any, state: Any, info: Any) -> dict[str, np.ndarray]:
    """The 2-D lidar's ranges and the world pose (x, y, heading, z) they were taken from.

    From the step's info, or, for a frame without one (a reset or a
    placement), scanned from the state itself, so every frame of a run with
    the lidar on carries it.
    """

    scan = getattr(info, "lidar_scan", None)
    if scan is not None and np.size(scan):
        return {
            "lidar_scan": np.asarray(_host(scan), dtype=np.float32),
            "lidar_pose": np.asarray(_host(info.lidar_pose), dtype=np.float32),
        }
    lidar = getattr(getattr(env, "config", None), "lidar", None)
    if lidar is None or not lidar.enabled or not hasattr(env, "lidar_pose"):
        return {}
    data, step = state.data, getattr(state, "step", 0)
    return {
        "lidar_scan": np.asarray(jax.device_get(env._lidar(data, step)), dtype=np.float32),
        "lidar_pose": np.asarray(jax.device_get(env.lidar_pose(data)), dtype=np.float32),
    }


def lidar_manifest(config: Any) -> dict[str, Any]:
    """The run manifest's ``lidar`` entry (beam layout), or nothing when it is off."""

    lidar = getattr(config, "lidar", None)
    if lidar is None or not lidar.enabled:
        return {}
    return {
        "lidar": {
            "model": "f1tenth_gym ScanSimulator2D"
            + (" (surface hits)" if getattr(lidar, "surface_hits", False) else ""),
            "preset": lidar.preset,
            "num_beams": lidar.num_beams,
            "fov": lidar.fov,
            "angle_min": -lidar.fov / 2.0,
            "angle_increment": lidar.angle_increment,
            "max_range": lidar.max_range,
            "std_dev": lidar.std_dev,
            "mount": [lidar.mount_x, 0.0, lidar.mount_z],
        }
    }


def _with_depth(frame: dict[str, Any], state: Any, camera: Any | None) -> dict[str, Any]:
    """Add the camera's depth image for this state to a replay frame."""

    data = getattr(state, "data", None)
    if camera is not None and data is not None and hasattr(data, "qpos"):
        frame["depth"] = camera.render(np.asarray(jax.device_get(data.qpos)))
    return frame


def evaluate_policy(
    env: Any,
    params: Any,
    policy: Callable[..., jax.Array],
    *,
    seed: int = 0,
    max_steps: int | None = None,
    replay_root: str | os.PathLike[str] | None = None,
    policy_name: str = "policy",
    policy_metadata: Mapping[str, Any] | None = None,
    policy_uses_state: bool = False,
    depth_camera: Any | None = "auto",
) -> EvaluationResult:
    """Run one explicit-reset deterministic episode and optionally export it.

    An exported replay also records a chassis camera's depth image each frame,
    rendered by MuJoCo, for the viewer's depth panel: the ZED camera by
    default (``"auto"``), another :class:`roboracer_sim.replay.DepthCameraConfig`,
    or none with ``depth_camera=None``. Where no OpenGL context can be made
    the run is recorded without depth (with a warning).

    ``policy`` normally receives ``(params, observation)``.  A deterministic
    controller baseline can set ``policy_uses_state=True`` to receive
    ``(params, observation, state)`` instead.  It must return one two-control
    action in the environment's configured action representation.  Evaluation
    intentionally uses the unwrapped environment so its terminal pose and lap
    summary are recorded before stopping.
    """

    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    observation, state = reset(jax.random.PRNGKey(seed))
    vehicle_model = getattr(env, "model_mujoco", None)
    model_ids = getattr(env, "model_ids", None)
    limit = int(max_steps or getattr(getattr(env, "config", None), "max_steps", 1_000))
    writer = None
    depth_renderer = None
    replay_config = getattr(getattr(env, "config", None), "replay", None)
    automatic_replay = (
        replay_root is None
        and replay_config is not None
        and bool(getattr(replay_config, "enabled", False))
    )
    if automatic_replay:
        replay_root = replay_config.root
        policy_name = replay_config.policy_name
    if replay_root is not None:
        try:
            from .. import replay as replay_module

            track = getattr(env, "track_spec", None)
            track_id = getattr(track, "track_id", "unknown")
            policy_manifest = {"name": policy_name, **dict(policy_metadata or {})}
            if depth_camera is not None and vehicle_model is not None:
                from ..replay.depth_camera import DepthCameraConfig, open_depth_camera

                config = DepthCameraConfig() if depth_camera == "auto" else depth_camera
                depth_renderer = open_depth_camera(vehicle_model, config)
            sensor_config = (
                {"sensor_observation": depth_renderer.config.manifest()}
                if depth_renderer is not None
                else {}
            )
            writer = replay_module.RolloutWriter(
                replay_root,
                track_id=track_id,
                track_version=getattr(track, "version", "1"),
                track_hash=getattr(track, "content_hash", ""),
                timestep=float(getattr(env, "control_timestep", 0.02)),
                seed=seed,
                policy=policy_manifest,
                kind="eval",
                config={
                    "environment": _jsonable(getattr(env, "config", {})),
                    "reward_component_names": list(REWARD_COMPONENT_NAMES),
                    **sensor_config,
                    **lidar_manifest(getattr(env, "config", None)),
                },
                chunk_size=(
                    int(replay_config.chunk_size)
                    if automatic_replay
                    else replay_module.DEFAULT_CHUNK_SIZE
                ),
            )
            if track is not None:
                replay_module.snapshot_track_assets(writer, track)
            if vehicle_model is not None:
                replay_module.snapshot_vehicle_asset(writer, vehicle_model)

            # Frame zero is the reset state.  Including it makes N control steps
            # span exactly N * dt in the viewer and preserves the first travelled
            # segment in distance metrics.
            writer.append(
                _with_depth(
                    _frame(
                        state,
                        np.zeros((int(getattr(env, "action_size", 2)),), dtype=np.float32),
                        np.float32(0.0),
                        None,
                        vehicle_model=vehicle_model,
                        env=env,
                        model_ids=model_ids,
                    ),
                    state,
                    depth_renderer,
                )
            )
        except BaseException:
            if writer is not None:
                writer.abort()
            if depth_renderer is not None:
                depth_renderer.close()
            raise

    episode_return = 0.0
    done = False
    info = None
    steps = 0
    try:
        for index in range(limit):
            action = (
                policy(params, observation, state)
                if policy_uses_state
                else policy(params, observation)
            )
            key = jax.random.fold_in(jax.random.PRNGKey(seed), index + 1)
            observation, state, reward, done_value, info = step(key, state, action)
            reward_value = _host_scalar(reward)
            episode_return += reward_value
            done = _host_bool(done_value)
            steps = index + 1
            if writer is not None:
                writer.append(
                    _with_depth(
                        _frame(
                            state,
                            action,
                            reward,
                            info,
                            vehicle_model=vehicle_model,
                            env=env,
                            model_ids=model_ids,
                        ),
                        state,
                        depth_renderer,
                    )
                )
            if done:
                break
        reason = _termination_reason(info, done) if info is not None else "evaluation_limit"
        rollout_path = None
        if writer is not None:
            stored = writer.finalize(termination_reason=reason)
            rollout_path = stored.path
    except BaseException:
        if writer is not None:
            writer.abort()
        raise
    finally:
        if depth_renderer is not None:
            depth_renderer.close()

    laps = int(_host_scalar(getattr(info, "lap_count", 0))) if info is not None else 0
    distance_m = _host_scalar(getattr(state, "unwrapped_progress", 0.0))
    final_absolute_lateral_error_m = abs(
        _host_scalar(getattr(info, "lateral_error", 0.0)) if info is not None else 0.0
    )
    final_absolute_heading_error_rad = abs(
        _host_scalar(getattr(info, "heading_error", 0.0)) if info is not None else 0.0
    )
    return EvaluationResult(
        episode_return,
        steps,
        laps,
        reason,
        rollout_path,
        distance_m=distance_m,
        final_absolute_lateral_error_m=final_absolute_lateral_error_m,
        final_absolute_heading_error_rad=final_absolute_heading_error_rad,
    )


def config_dict(config: Any) -> dict[str, Any]:
    """Public JSON-ready representation used in checkpoint metadata."""

    if is_dataclass(config):
        return _jsonable(asdict(config))
    value = _jsonable(config)
    return value if isinstance(value, dict) else {"value": value}


def log_optional_wandb(
    project: str | None,
    metrics: Mapping[str, float],
    *,
    run_name: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> None:
    """Log one compact training summary when the optional W&B extra is enabled."""

    if project is None:
        return
    try:
        import wandb
    except ImportError as exc:  # pragma: no cover - optional integration
        raise ImportError("W&B logging requires `pip install roboracer-sim[wandb]`") from exc
    run = wandb.init(project=project, name=run_name, config=dict(config or {}))
    run.log(dict(metrics))
    run.finish()


__all__ = [
    "EvaluationResult",
    "REWARD_COMPONENT_NAMES",
    "config_dict",
    "evaluate_policy",
    "load_checkpoint",
    "log_optional_wandb",
    "save_checkpoint",
]

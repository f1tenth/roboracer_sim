"""Drive the car live from the keyboard and watch it in the web viewer.

``roboracer-teleop --track bristol_motor_speedway`` steps one MuJoCo/MJX
environment in real time on this machine and serves the viewer in live mode.
The browser page sends the held keys over a WebSocket and receives the car's
pose and telemetry back, so the view uses the same photorealistic terrain,
splats, and cameras as replays. The page's top bar can record the drive as an
ordinary replay run (**Record drive**) and record the driven trajectory as a
waypoint CSV with the speed at each point (**Record waypoints**), which the
controller examples can follow (``run_pure_pursuit.py --path <name>``).

Keys (in the browser window): W/↑ accelerate, S/↓ brake then reverse,
A/D or ←/→ steer, Space brake hard, R restart at the start line, −/+ top
speed (up to 10 m/s), [/] steering sensitivity (also buttons in the live bar).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import math
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..host_transfer import host_jit
from .depth_camera import DepthCamera, DepthCameraConfig, open_depth_camera

DEFAULT_PORT = 8766
CONTROL_KEYS = ("forward", "reverse", "left", "right", "brake")


# Live tuning ranges: top speed never below this (m/s), and the steering
# sensitivity's bounds (× the default steering rate).
MINIMUM_SPEED_LIMIT = 0.5
SENSITIVITY_RANGE = (0.25, 2.0)
# Keyboard teleop compiles the car for at least this top speed, so the page's
# Top speed + can raise the limit above --max-speed during a drive.
TELEOP_SPEED_CEILING = 10.0
# The live depth panel's frame rate, at most (lower where rendering is slow).
DEPTH_HZ = 25.0
# Python's GIL switch interval (s) while props rebuild beside the running car.
REBUILD_SWITCH_INTERVAL = 0.00005


@dataclass
class TeleopDriver:
    """Turn held keys into smooth physical ``[steering, target_speed]`` commands.

    Holding a key moves the command toward its limit at a fixed rate; letting
    go returns steering to centre and lets the target speed coast down, so a
    tapped key gives a gentle input rather than a full-lock jerk. With a
    ``wheelbase`` and ``lateral_limit``, steering is also limited at speed so
    a held key corners at most that hard instead of rolling the car (full
    lock at 5 m/s would corner at about 3 g).
    """

    steering_limit: float
    maximum_speed: float
    minimum_speed: float
    timestep: float
    steering_rate: float = 2.5  # rad/s while a steering key is held
    centring_rate: float = 4.0  # rad/s back to centre when released
    acceleration: float = 3.0  # m/s^2 of target-speed rise while accelerating
    braking: float = 6.0  # m/s^2 while braking with S/↓
    coasting: float = 2.5  # m/s^2 decay with no throttle key (drag braking)
    hard_braking: float = 12.0  # m/s^2 with Space
    wheelbase: float = 0.0  # metres; zero disables the speed-dependent limit
    lateral_limit: float = 8.0  # m/s^2 of cornering the steering assist allows
    # How far the target may lead the car's real speed. Without it, holding a
    # key while the car cannot keep up (uphill, against a wall, wheelspin)
    # winds the target far ahead, and the car keeps pushing after release.
    speed_lead: float = 1.0  # m/s
    # Live tuning from the page: the top speed may rise to speed_ceiling (the
    # most the car was compiled for; 0 means maximum_speed), and the steering
    # sensitivity scales how fast a held key turns the wheels.
    speed_ceiling: float = 0.0
    steering_sensitivity: float = 1.0
    steering: float = 0.0
    target_speed: float = 0.0

    def tune(self, speed_limit: Any = None, sensitivity: Any = None) -> None:
        """Set the top speed (m/s) and steering sensitivity (×), clamped to their ranges."""

        ceiling = self.speed_ceiling if self.speed_ceiling > 0 else self.maximum_speed
        try:
            if speed_limit is not None and math.isfinite(float(speed_limit)):
                floor = min(MINIMUM_SPEED_LIMIT, ceiling)
                self.maximum_speed = float(np.clip(float(speed_limit), floor, ceiling))
            if sensitivity is not None and math.isfinite(float(sensitivity)):
                low, high = SENSITIVITY_RANGE
                self.steering_sensitivity = float(np.clip(float(sensitivity), low, high))
        except (TypeError, ValueError):
            pass

    def limits(self) -> dict[str, float]:
        """The tunable limits, for the page."""

        ceiling = self.speed_ceiling if self.speed_ceiling > 0 else self.maximum_speed
        return {
            "speed_limit": round(self.maximum_speed, 3),
            "speed_ceiling": round(ceiling, 3),
            "sensitivity": round(self.steering_sensitivity, 3),
        }

    def reset(self) -> None:
        self.steering = 0.0
        self.target_speed = 0.0

    def steering_bound(self, speed: float) -> float:
        """Largest steering angle allowed at ``speed`` (m/s)."""

        if self.wheelbase <= 0 or self.lateral_limit <= 0:
            return self.steering_limit
        # Kinematic bicycle: lateral acceleration = v^2 tan(delta) / wheelbase.
        squared = max(speed * speed, 1e-6)
        return float(
            min(self.steering_limit, np.arctan(self.wheelbase * self.lateral_limit / squared))
        )

    def update(self, keys: dict[str, bool], speed: float = 0.0) -> np.ndarray:
        dt = self.timestep
        actual = float(speed)
        turn = float(bool(keys.get("left"))) - float(bool(keys.get("right")))
        if turn:
            # Steering back through centre is as quick as letting it centre.
            reversing = self.steering * turn < 0
            turning = self.steering_rate * self.steering_sensitivity
            rate = turning + (self.centring_rate if reversing else 0.0)
            self.steering += turn * rate * dt
        else:
            self.steering = _toward(self.steering, 0.0, self.centring_rate * dt)
        bound = self.steering_bound(abs(speed))
        self.steering = float(np.clip(self.steering, -bound, bound))

        # The target never leads the car's real speed by more than speed_lead
        # (no wind-up); braking toward zero is never held back.
        speed = self.target_speed
        if speed > 0:
            speed = min(speed, max(actual, 0.0) + self.speed_lead)
        elif speed < 0:
            speed = max(speed, min(actual, 0.0) - self.speed_lead)
        throttle = keys.get("forward") or keys.get("reverse") or keys.get("brake")
        if not throttle:
            # Off the throttle the drive lets go at once, then drags down.
            speed = min(speed, max(actual, 0.0)) if speed > 0 else max(speed, min(actual, 0.0))
        if keys.get("brake"):
            speed = _toward(speed, 0.0, self.hard_braking * dt)
        elif keys.get("forward") and not keys.get("reverse"):
            # Back on the throttle while rolling: pick up from the car's own
            # speed, never below it (that would brake for a moment first).
            if actual > 0 and speed < actual:
                speed = actual
            rate = self.braking if speed < 0 else self.acceleration
            speed += rate * dt
        elif keys.get("reverse") and not keys.get("forward"):
            if actual < 0 and speed > actual:
                speed = actual
            rate = self.braking if speed > 0 else self.acceleration
            speed -= rate * dt
        else:
            speed = _toward(speed, 0.0, self.coasting * dt)
        self.target_speed = float(np.clip(speed, self.minimum_speed, self.maximum_speed))
        return np.asarray((self.steering, self.target_speed), dtype=np.float32)


def _toward(value: float, goal: float, step: float) -> float:
    if value < goal:
        return min(goal, value + step)
    return max(goal, value - step)


def depth_json(depth: Any) -> str:
    """A normalised depth image as base64 of 8-bit levels (0 near … 255 far)."""

    levels = np.rint(np.clip(np.asarray(depth, dtype=np.float32), 0.0, 1.0) * 255.0)
    return base64.b64encode(levels.astype(np.uint8).tobytes()).decode("ascii")


def frame_json(frame: dict[str, Any]) -> dict[str, Any]:
    """A recorded frame as JSON-ready values (NaN and infinities become null).

    A ``depth`` image is sent compactly as :func:`depth_json`.
    """

    def convert(value: Any) -> Any:
        array = np.asarray(value)
        if array.dtype == np.bool_:
            return array.tolist()
        if array.ndim == 0:
            number = float(array)
            return number if math.isfinite(number) else None
        return [convert(item) for item in array]

    def encode(name: str, value: Any) -> Any:
        if name == "depth":
            return depth_json(value)
        if name in {"lidar_scan", "agents_lidar_scan"}:
            # A thousand ranges a frame: millimetres are plenty.
            return np.round(np.asarray(value, dtype=np.float64), 3).tolist()
        return convert(value)

    return {name: encode(name, value) for name, value in frame.items()}


class WaypointRecorder:
    """Sample the driven trajectory as waypoints with the speed at each one.

    A waypoint is kept every ``spacing`` metres of travel (0.15 m, the spacing
    of track reference lines), so standing still adds nothing. The CSV goes
    beside the paths saved in the viewer's path editor, so controllers find it
    by name (``run_pure_pursuit.py --path <name>``) or by file.
    """

    def __init__(self, spacing: float = 0.15) -> None:
        if not spacing > 0:
            raise ValueError("waypoint spacing must be positive")
        self.spacing = float(spacing)
        self.rows: list[tuple[float, float, float, float, float]] = []
        self._started = time.time()

    def add(self, position: Any, speed: float, elapsed: float) -> bool:
        x, y, z = (float(value) for value in np.asarray(position, dtype=np.float64)[:3])
        if self.rows:
            last = self.rows[-1]
            if math.hypot(x - last[0], y - last[1]) < self.spacing:
                return False
        self.rows.append((x, y, z, float(speed), float(elapsed)))
        return True

    @property
    def length(self) -> float:
        points = np.asarray([row[:2] for row in self.rows], dtype=np.float64)
        if len(points) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    def save(self, root: Path, track_id: str, name: str | None = None) -> dict[str, Any]:
        """Write ``<root>/<track_id>/<name>.csv`` (+ a .json summary)."""

        import json

        from .paths import _track_folder, path_name

        if len(self.rows) < 3:
            raise ValueError("drive at least half a metre before stopping the recording")
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self._started))
        slug = path_name(name or f"teleop_{stamp}")
        folder = _track_folder(Path(root).expanduser(), track_id)
        folder.mkdir(parents=True, exist_ok=True)
        csv_path = folder / f"{slug}.csv"
        lines = [
            f"# x_m,y_m,z_m,speed_mps,time_s (keyboard teleop on {track_id}, "
            f"one waypoint every {self.spacing:g} m)"
        ]
        lines += [f"{x:.4f},{y:.4f},{z:.4f},{v:.3f},{t:.3f}" for x, y, z, v, t in self.rows]
        temporary = csv_path.with_suffix(".csv.partial")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(csv_path)
        speeds = [row[3] for row in self.rows]
        summary = {
            "name": slug,
            "kind": "raceline",
            "source": "keyboard teleop",
            "track_id": track_id,
            "waypoints": len(self.rows),
            "length_m": round(self.length, 2),
            "spacing_m": self.spacing,
            "mean_speed_mps": round(float(np.mean(speeds)), 3),
            "max_speed_mps": round(float(np.max(speeds)), 3),
            "saved": time.time(),
            "file": str(csv_path),
        }
        (folder / f"{slug}.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary


COMMANDS = ("record_start", "record_stop", "waypoints_start", "waypoints_stop")


class _Notifying(deque):  # type: ignore[type-arg]
    """A deque that wakes the live page's senders when something is added.

    Each sender waits for this instead of polling on a timer (whose 15 ms
    resolution on Windows delivered frames in uneven clumps).
    """

    def __init__(self, maxlen: int) -> None:
        super().__init__(maxlen=maxlen)
        self.wakers: set[Any] = set()

    def append(self, item: Any) -> None:
        super().append(item)
        for wake in tuple(self.wakers):
            wake()


@dataclass
class _Shared:
    keys: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(CONTROL_KEYS, False))
    restart: bool = False
    # A requested placement: world x, y (m) and heading (rad).
    place: tuple[float, float, float] | None = None
    commands: list[str] = field(default_factory=list)
    # The newest frames, so a slow sender still forwards every one in order.
    frames: deque[tuple[int, int, dict[str, Any]]] = field(
        default_factory=lambda: _Notifying(maxlen=64)
    )
    frame_index: int = 0
    segment: int = 0
    # Notices for the page, numbered so every open tab gets each one.
    events: deque[tuple[int, dict[str, Any]]] = field(
        default_factory=lambda: _Notifying(maxlen=64)
    )
    event_count: int = 0
    # Keys held in each open tab; the car sees any key held in any of them.
    tab_keys: dict[int, dict[str, bool]] = field(default_factory=dict)
    recording: bool = False
    waypoints: bool = False
    # Live play: simulated seconds per wall-clock second (inf: as fast as it
    # goes), pause, and the factor actually achieved over the last second.
    rate: float = 1.0
    paused: bool = False
    achieved: float = 0.0
    # Races: the car the page follows (None: unchanged).
    focus: int | None = None
    # The page saved new props and asked the sim to rebuild with them.
    reload_props: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def frame(self) -> dict[str, Any] | None:
        return self.frames[-1][2] if self.frames else None


class TeleopSession:
    """One live environment stepped in real time on a background thread.

    It is driven from the keyboard, or, given a ``policy``, by that controller
    (live play): ``policy(params, observation, state)`` returns one physical
    ``[steering, target_speed]`` action, as for
    :func:`roboracer_sim.training.evaluate_policy` with ``policy_uses_state``.
    Pass the policy's own ``env`` so the car and task match its runs.
    """

    # What a saved recording is called (its run ID starts with this).
    recording_kind = "drive"

    def __init__(
        self,
        track: str | None = None,
        *,
        env: Any = None,
        policy: Any = None,
        policy_name: str = "policy",
        rate: float = 1.0,
        maximum_speed: float = 5.0,
        minimum_speed: float = -2.0,
        replay_root: str | Path = "artifacts/rollouts",
        path_root: str | Path | None = None,
        waypoint_spacing: float = 0.15,
        record: bool = False,
        seed: int = 0,
        steering_assist: bool = True,
        depth: bool = True,
        lidar: Any | None = None,
    ) -> None:
        import jax

        from .. import (
            ActionConfig,
            EnvConfig,
            EpisodeConfig,
            LidarConfig,
            ObservationConfig,
            ResetConfig,
            TrackConfig,
            VehicleConfig,
            make,
        )
        from .paths import default_path_root

        if env is not None:
            if getattr(getattr(env.config, "action", None), "mode", "physical") != "physical":
                raise ValueError("live play needs an environment with physical actions")
            self.env = env
            vehicle = env.config.vehicle
            maximum_speed = float(vehicle.maximum_target_speed)
            minimum_speed = float(vehicle.minimum_target_speed)
        elif track is None:
            raise ValueError("give a track or an environment")
        else:
            vehicle = VehicleConfig(
                minimum_target_speed=minimum_speed,
                maximum_target_speed=max(maximum_speed, TELEOP_SPEED_CEILING),
                spawn_xy_noise=0.0,
                spawn_yaw_noise=0.0,
            )
        # Rebuilt with new props from its own config. A handed-in env (live pure
        # pursuit) qualifies too: its policy follows the track's route, which
        # props do not change, so the same policy drives the rebuilt env.
        self._rebuildable = env is None or hasattr(env, "config")
        self.policy = policy
        self.policy_name = policy_name if policy is not None else "keyboard teleop"
        self.mode = "policy" if policy is not None else "teleop"
        self.env = (
            self.env
            if env is not None
            else make(
                EnvConfig(
                    backend="mjx",
                    vehicle=vehicle,
                    track=TrackConfig(track=track),
                    reset=ResetConfig(mode="authored", authored_spawn_index=0),
                    observation=ObservationConfig(mode="state"),
                    action=ActionConfig(mode="physical"),
                    # A drive lasts until you stop it, roll over, or crash; driving
                    # off the track is allowed.
                    episode=EpisodeConfig(
                        duration_seconds=24 * 3600.0, offroad_grace_seconds=24 * 3600.0
                    ),
                    lidar=lidar if lidar is not None else LidarConfig(),
                )
            )
        )
        self.track = self.env.track_spec
        self.timestep = float(self.env.control_timestep)
        self.driver = TeleopDriver(
            steering_limit=vehicle.steering_limit,
            maximum_speed=maximum_speed,
            minimum_speed=minimum_speed,
            timestep=self.timestep,
            wheelbase=vehicle.wheelbase if steering_assist else 0.0,
            speed_ceiling=float(vehicle.maximum_target_speed),
        )
        self.speed = 0.0
        self.replay_root = Path(replay_root)
        self.path_root = Path(path_root) if path_root is not None else default_path_root()
        self.waypoint_spacing = waypoint_spacing
        self.seed = seed
        self.saved_runs: list[str] = []
        self.saved_paths: list[str] = []
        self.shared = _Shared(rate=parse_rate(rate))
        self._record_on_start = record
        # Results come back as NumPy, packed into a few buffers (see
        # host_transfer): returning the state and info array by array cost
        # more than the physics.
        self._reset = host_jit(self.env.reset)
        self._reset_at = host_jit(self.env.reset_at)
        self._step = _WorldStep(self.env)
        self._jax = jax
        self._writer: Any = None
        self._publishers: list[threading.Thread] = []
        self._waypoints: WaypointRecorder | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._live_root = Path(tempfile.mkdtemp(prefix="roboracer-teleop-"))
        # The ZED camera's depth, for the viewer's depth panel (live and in
        # recorded drives). Rendered on the physics thread, which owns its
        # OpenGL context.
        self._depth_config = DepthCameraConfig() if depth else None
        self._depth_camera: DepthCamera | None = None
        # Depth is drawn at most DEPTH_HZ (the last image fills the frames in
        # between), and less often where one image is slow to render (no
        # GPU, software OpenGL): see _render_depth.
        self._depth_every = max(1, round(1.0 / (DEPTH_HZ * self.timestep)))
        self._depth_wait = 0
        self._depth_image: np.ndarray | None = None
        self._depth_seconds = 0.0
        self._depth_broken = False
        self._depth_sent: Any = None
        # Physics replaced by a props rebuild, freed when the car next stops.
        self._retired: list[Any] = []
        self.live_run_id = ""

    # -- setup ---------------------------------------------------------------
    def prepare(self) -> None:
        """Compile the physics and publish the run the live page loads."""

        built = self._build(self.env, self._reset, self._reset_at, self._step)
        self._install(built)

    def _build(
        self, env: Any, reset: Any, reset_at: Any, step: Any, *, keep_camera: bool = False
    ) -> dict[str, Any]:
        """Compile ``env``'s physics and write its live run; changes nothing on ``self``.

        Safe off the physics thread (a props rebuild runs here while the car
        keeps driving on the old physics). ``keep_camera`` keeps the depth
        camera that rendered the first frame, handed over to the physics
        thread (opening one there would stall the car). The reset, the placement, and the
        world step compile at the same time: XLA compiles outside the GIL, so
        three compiles take about as long as the slowest.
        """

        from concurrent.futures import ThreadPoolExecutor

        from ..training.common import REWARD_COMPONENT_NAMES, _frame, _jsonable, lidar_manifest
        from . import snapshot_track_assets, snapshot_vehicle_asset
        from .store import RolloutWriter

        track = env.track_spec
        action = np.zeros(2, dtype=np.float32)
        # Any pose compiles "place the car here" so the first placement is
        # instant; a point on the track's line is a sensible one.
        somewhere = np.asarray(track.reference_line.points, dtype=np.float32)[0, :2]
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="teleop-compile") as pool:
            placing = pool.submit(reset_at, somewhere, np.float32(0.0))
            world = pool.submit(step.build) if isinstance(step, _WorldStep) else None
            observation, state = reset(self._jax.random.PRNGKey(self.seed))
            if world is not None:
                world.result()
            # One step compiles the world's physics before the clock starts.
            step(np.int32(1), state, action)
            placing.result()
        if self.policy is not None:
            # The policy compiles on its first call too: do it now, not
            # while the page is already watching a car that will not move.
            self._jax.block_until_ready(self.policy(None, observation, state))
        depth_config = self._depth_config
        if depth_config is not None:
            camera = open_depth_camera(env.model_mujoco, depth_config)
            if camera is None:
                depth_config = None
            else:
                camera.close()
        frame0 = _frame(
            state,
            action,
            np.float32(0.0),
            None,
            vehicle_model=env.model_mujoco,
            env=env,
            model_ids=env.model_ids,
        )
        kept = None
        if depth_config is not None:
            # This may not be the physics thread: a one-off camera, or one
            # let go of here for the physics thread to take over.
            camera = DepthCamera(env.model_mujoco, depth_config)
            try:
                frame0["depth"] = camera.render(np.asarray(state.data.qpos))
                if keep_camera and camera.detach():
                    kept, camera = camera, None
            finally:
                if camera is not None:
                    camera.close()
        config = {
            "environment": _jsonable(env.config),
            "reward_component_names": list(REWARD_COMPONENT_NAMES),
            **lidar_manifest(env.config),
        }
        if depth_config is not None:
            config["sensor_observation"] = depth_config.manifest()
        writer = RolloutWriter(
            self._live_root,
            track_id=track.track_id,
            track_version=getattr(track, "version", "1"),
            track_hash=getattr(track, "content_hash", ""),
            timestep=self.timestep,
            seed=self.seed,
            policy={"name": f"{self.policy_name} (live)"},
            kind="teleop" if self.policy is None else "live",
            config=config,
        )
        snapshot_track_assets(writer, track)
        snapshot_vehicle_asset(writer, env.model_mujoco)
        writer.append(frame0)
        stored = writer.finalize(termination_reason="live")
        return {
            "env": env,
            "reset": reset,
            "reset_at": reset_at,
            "step": step,
            "observation": observation,
            "state": state,
            "frame0": frame0,
            "config": config,
            "depth_config": depth_config,
            "run_id": stored.manifest.run_id,
            "assets": stored.path / "assets",
            "camera": kept,
        }

    def _install(self, built: dict[str, Any], *, publish: bool = True) -> None:
        """Make ``built`` (from :meth:`_build`) the live physics: quick.

        ``publish`` also makes its run the live run (the page loads it) and
        sends its first frame; without, the car carries on where it is.
        """

        self.env = built["env"]
        self.track = self.env.track_spec
        self._reset, self._reset_at = built["reset"], built["reset_at"]
        self._step = built["step"]
        self._frame0 = built["frame0"]
        self._config = built["config"]
        self._depth_config = built["depth_config"]
        self._live_assets = built["assets"]
        if not publish:
            return
        self._observation, self._state = built["observation"], built["state"]
        self.live_run_id = built["run_id"]
        with self.shared.lock:
            self.shared.frames.append(
                (self.shared.frame_index, self.shared.segment, frame_json(self._frame0))
            )

    def _carry_over(self, built: dict[str, Any]) -> tuple[Any, Any] | None:
        """The car's observation and state now, as the rebuilt physics' types.

        Props add only static geoms: the car's joints, and every value the
        drive keeps (lap, progress, timers), have the same shapes. Those carry
        over; what is sized by the scene's geoms (their poses, contact
        buffers) comes from the rebuilt start state and is recomputed on the
        next step. None if the two do not line up.
        """

        def pick(old: Any, new: Any) -> Any:
            before, after = np.asarray(old), np.asarray(new)
            same = before.shape == after.shape and before.dtype == after.dtype
            return old if same else new

        tree = self._jax.tree_util

        def merge(old: Any, new: Any) -> Any:
            # Leaf by leaf, matched by path: the static parts of the two trees
            # differ (contact counts are part of MJX's data type).
            olds, _ = tree.tree_flatten_with_path(old)
            news, structure = tree.tree_flatten_with_path(new)
            if [path for path, _ in olds] != [path for path, _ in news]:
                raise ValueError("the states differ")
            leaves = [pick(a, b) for (_, a), (_, b) in zip(olds, news, strict=True)]
            return tree.tree_unflatten(structure, leaves)

        try:
            return merge(self._observation, built["observation"]), merge(
                self._state, built["state"]
            )
        except (TypeError, ValueError):
            return None

    def request_props_reload(self, track_id: str) -> dict[str, Any]:
        """Ask the physics thread to rebuild with ``track_id``'s saved props."""

        if not getattr(self, "_rebuildable", False) or track_id != self.track.track_id:
            return {
                "status": "next_launch",
                "detail": "Saved. Props are solid the next time this map is loaded.",
            }
        with self.shared.lock:
            self.shared.reload_props = True
        return {"status": "rebuilding", "detail": "Rebuilding the physics with your props…"}

    def _start_props_rebuild(self) -> None:
        """Build the physics with the saved props on a background thread.

        The car keeps driving on the old physics meanwhile (the build takes
        tens of seconds of compiling); :meth:`_poll_props_rebuild` swaps the
        new one in, on the physics thread, once it is ready. A request while
        a build runs starts one more build after it (the props may have
        changed since it read them).
        """

        if getattr(self, "_rebuild", None) is not None:
            self._rebuild_again = True
            return
        from concurrent.futures import Future

        from .. import make

        self._rebuild_again = False
        future: Future[dict[str, Any]] = Future()
        config = self.env.config

        def build() -> None:
            # Tracing the new physics is Python holding the GIL for seconds;
            # handing it over more often keeps the car driving at near real
            # time meanwhile (at the default 5 ms, a third of it, in fits).
            switch = sys.getswitchinterval()
            sys.setswitchinterval(min(switch, REBUILD_SWITCH_INTERVAL))
            try:
                env = make(config)  # reloads the map, with its props
                reset, reset_at = host_jit(env.reset), host_jit(env.reset_at)
                future.set_result(
                    self._build(env, reset, reset_at, _WorldStep(env), keep_camera=True)
                )
            except BaseException as error:  # reported on the physics thread
                future.set_exception(error)
            finally:
                sys.setswitchinterval(switch)

        self._rebuild = future
        self._event("props_rebuilding")
        threading.Thread(target=build, name="teleop-props-rebuild", daemon=True).start()

    def _poll_props_rebuild(self, *, wait: bool = False) -> bool:
        """Swap in a finished props rebuild (``wait``: block until it finishes).

        The car carries on where it is, at its speed, recordings and all: the
        props just become solid. Only if the car's state cannot carry over
        does it restart at the start line, the page reloading onto the new
        run. Returns whether it restarted.
        """

        future = getattr(self, "_rebuild", None)
        if future is None or not (wait or future.done()):
            return False
        self._rebuild = None
        try:
            built = future.result()
        except Exception as error:
            print(f"rebuilding with the props failed: {error}", flush=True)
            self._event("error", command="props", reason=str(error))
            return False
        carried = self._carry_over(built)
        # The old physics is kept until the car next stops anyway (a restart,
        # a placement): freeing it takes ~250 ms of deallocation, on any
        # thread, during which the car would freeze mid-drive.
        self._retired.extend(
            [
                self.env,
                self._reset,
                self._reset_at,
                self._step,
                self._observation,
                self._state,
                self._frame0,
            ]
        )
        if self._depth_camera is not None:
            self._depth_camera.close()
        # Rendered on the build thread and let go of: this thread takes it
        # over (None: the next frame opens one here).
        self._depth_camera = built.pop("camera", None)
        self._depth_wait = 0  # a fresh image, with the props, next frame
        if carried is not None:
            self._install(built, publish=False)
            self._observation, self._state = carried
        else:
            for finish in (self._finish_recording, self._finish_waypoints):
                try:
                    finish("props")
                except Exception as error:  # a failed save must not stop the sim
                    self._event("error", command="save", reason=str(error))
            self.driver.reset()
            self.speed = 0.0
            self._index = 0
            with self.shared.lock:
                self.shared.segment += 1
                self.shared.frame_index += 1  # the new run's first frame is sent too
            self._install(built)
            self._depth_image = None
        del built
        if carried is None:
            self._retired.clear()  # the car restarts here anyway
        if getattr(self, "gc_frozen", False):
            # serve_live froze the start-up objects out of the garbage
            # collector (its full passes over them were visible hitches): do
            # the same for the new physics. (gc.get_freeze_count() would walk
            # every frozen object: tens of ms.)
            gc.freeze()
        self._event("props_applied", count=len(self.track.props), restarted=carried is None)
        if getattr(self, "_rebuild_again", False):
            self._start_props_rebuild()
        return carried is None

    def _reload_props(self) -> None:
        """Rebuild with the saved props and swap it in now (blocking; for tests)."""

        self._start_props_rebuild()
        self._poll_props_rebuild(wait=True)

    def _event(self, event: str, /, **details: Any) -> None:
        with self.shared.lock:
            self.shared.event_count += 1
            self.shared.events.append((self.shared.event_count, {**details, "event": event}))
            self.shared.recording = self._writer is not None
            self.shared.waypoints = self._waypoints is not None

    # -- drive recording -------------------------------------------------------
    def _start_recording(self, frame: dict[str, Any]) -> None:
        from .store import RolloutWriter

        writer = RolloutWriter(
            self.replay_root,
            track_id=self.track.track_id,
            track_version=getattr(self.track, "version", "1"),
            track_hash=getattr(self.track, "content_hash", ""),
            timestep=self.timestep,
            seed=self.seed,
            policy={"name": self.policy_name},
            config=self._config,
            kind=self.recording_kind,
        )
        writer.append(frame)
        self._writer = writer
        self._event("record_started")

    def _finish_recording(self, reason: str) -> None:
        writer, self._writer = self._writer, None
        if writer is None:
            return
        if writer.frame_count * self.timestep < 1.0:
            writer.abort()
            self._event("record_discarded", reason=reason)
            return
        # Copying the track snapshot and writing the run take a moment; do it
        # off the physics thread so the car never stutters.
        thread = threading.Thread(target=self._publish, args=(writer, reason), daemon=True)
        self._publishers.append(thread)
        thread.start()
        self._event("record_saving")

    def _publish(self, writer: Any, reason: str) -> None:
        try:
            # Reuse the live run's snapshots instead of rebuilding them.
            for path in sorted(self._live_assets.rglob("*")):
                if path.is_file():
                    writer.add_asset(path, path.relative_to(self._live_assets).as_posix())
            stored = writer.finalize(termination_reason=reason)
        except Exception as error:
            writer.abort()
            print(f"saving the drive failed: {error}", flush=True)
            self._event("error", command="record_stop", reason=str(error))
            return
        run_id = stored.manifest.run_id
        self.saved_runs.append(run_id)
        seconds = round(writer.frame_count * self.timestep, 1)
        print(f"saved drive {run_id} ({seconds} s, {reason})", flush=True)
        self._event("record_saved", run_id=run_id, seconds=seconds, reason=reason)

    # -- waypoint recording ------------------------------------------------------
    def _start_waypoints(self, frame: dict[str, Any]) -> None:
        self._waypoints = WaypointRecorder(self.waypoint_spacing)
        self._waypoint_clock = 0.0
        self._waypoints.add(frame["position"], float(np.asarray(frame["speed"])), 0.0)
        self._event("waypoints_started", spacing=self.waypoint_spacing)

    def _finish_waypoints(self, reason: str = "stopped") -> None:
        recorder, self._waypoints = self._waypoints, None
        if recorder is None:
            return
        try:
            summary = recorder.save(self.path_root, self.track.track_id)
        except ValueError as error:
            self._event("waypoints_discarded", reason=str(error))
            return
        self.saved_paths.append(summary["file"])
        print(
            f"saved {summary['waypoints']} waypoints ({summary['length_m']} m) to "
            f"{summary['file']}",
            flush=True,
        )
        self._event("waypoints_saved", reason=reason, **summary)

    # -- loop --------------------------------------------------------------------
    def _with_depth(
        self,
        frame: dict[str, Any],
        state: Any,
        *,
        camera_here: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Add the ZED depth image for ``state`` (all far if rendering fails).

        ``force`` renders it now (a placement), not the last image.
        """

        config = self._depth_config
        if config is None:
            return frame
        qpos = np.asarray(state.data.qpos)
        if camera_here:
            # Setup runs on another thread than the physics: a one-off camera.
            with DepthCamera(self.env.model_mujoco, config) as camera:
                frame["depth"] = camera.render(qpos)
            return frame

        def render() -> np.ndarray:
            if self._depth_camera is None:
                self._depth_camera = DepthCamera(self.env.model_mujoco, config)
            return self._depth_camera.render(qpos)

        frame["depth"] = self._render_depth(render, force=force)
        return frame

    def _open_depth_camera(self) -> None:
        """Make the physics thread's depth camera before the clock runs.

        Its scene and OpenGL context take a few hundred ms; made on the first
        frame instead, that was a hitch just as the car pulled away.
        """

        if self._depth_config is None or self._depth_camera is not None or self._depth_broken:
            return
        try:
            self._depth_camera = DepthCamera(self.env.model_mujoco, self._depth_config)
            self._depth_camera.render(np.asarray(self._state.data.qpos))
        except Exception:  # the first frame's render reports it and goes on without
            if self._depth_camera is not None:
                self._depth_camera.close()
            self._depth_camera = None

    def _render_depth(self, render: Any, *, force: bool = False) -> np.ndarray:
        """A depth image for this frame: freshly rendered, or the last one.

        Renders every ``_depth_every`` steps (``force``: now). Where one image
        takes more than a quarter of a control interval, renders less often,
        down to 5 per second, so the camera cannot hold the sim below real
        time. If the camera cannot render at all, the frames read all far.
        """

        config = self._depth_config
        far = np.ones((config.height, config.width), dtype=np.float16)
        if self._depth_broken:
            return far
        self._depth_wait -= 1
        if self._depth_image is not None and self._depth_wait > 0 and not force:
            return self._depth_image
        started = time.perf_counter()
        try:
            image = render()
        except Exception as error:
            self._depth_broken = True
            print(
                f"depth camera unavailable here ({error}); running without it",
                flush=True,
            )
            return far
        elapsed = time.perf_counter() - started
        # The first image also builds the camera (its scene and OpenGL
        # context, a few hundred ms): that is set-up, not rendering.
        if self._depth_image is not None:
            seconds = self._depth_seconds
            self._depth_seconds = elapsed if seconds == 0.0 else 0.8 * seconds + 0.2 * elapsed
        self._depth_image = image
        slowest = max(self._depth_every, round(1.0 / (5.0 * self.timestep)))
        needed = math.ceil(self._depth_seconds / (0.25 * self.timestep))
        every = min(slowest, max(self._depth_every, needed))
        if every > self._depth_every and not getattr(self, "_depth_slow_noted", False):
            self._depth_slow_noted = True
            print(
                f"depth camera: {1000 * self._depth_seconds:.0f} ms per image on this "
                f"machine; showing it at {1.0 / (every * self.timestep):.0f} Hz to keep "
                "the sim real time (--no-depth turns it off)",
                flush=True,
            )
        self._depth_wait = every
        return image

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="teleop-physics", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._finish_recording("stopped")
        self._finish_waypoints("stopped")
        for thread in self._publishers:
            thread.join()
        shutil.rmtree(self._live_root, ignore_errors=True)

    def _restart(self, reason: str, pose: tuple[float, float, float] | None = None) -> None:
        """Back to the start line, or to ``pose`` (x, y, yaw) when placing the car."""

        # A recording never spans a jump back to the start line.
        for finish in (self._finish_recording, self._finish_waypoints):
            try:
                finish(reason)
            except Exception as error:  # a failed save must not stop the sim
                print(f"saving failed: {error}", flush=True)
                self._event("error", command="save", reason=str(error))
        if getattr(self, "_retired", None):  # the car stops here: free replaced physics
            self._retired.clear()
        self.driver.reset()
        self.speed = 0.0
        if pose is None:
            self._observation, self._state = self._reset(self._jax.random.PRNGKey(self.seed))
        else:
            x, y, yaw = pose
            self._observation, self._state = self._reset_at(
                np.asarray((x, y), dtype=np.float32), np.float32(yaw)
            )
        self._index = 0
        with self.shared.lock:
            self.shared.segment += 1

    def _handle(self, command: str, frame: dict[str, Any]) -> None:
        if command == "record_start" and self._writer is None:
            self._start_recording(frame)
        elif command == "record_stop":
            self._finish_recording("stopped")
        elif command == "waypoints_start" and self._waypoints is None:
            self._start_waypoints(frame)
        elif command == "waypoints_stop":
            self._finish_waypoints("stopped")

    def _live_payload(self, frame: dict[str, Any]) -> dict[str, Any]:
        """``frame`` for the live page, its depth image only when it is a new one.

        Depth is drawn 25 times a second or less, and the frames between
        repeat the last image; the page keeps showing that one, so sending it
        again only costs encoding, bandwidth, and decoding.
        """

        depth = frame.get("depth")
        if depth is not None and depth is self._depth_sent:
            frame = {name: value for name, value in frame.items() if name != "depth"}
        else:
            self._depth_sent = depth
        return frame_json(frame)

    def _run(self) -> None:
        try:
            self._drive()
        finally:
            if self._depth_camera is not None:
                self._depth_camera.close()
                self._depth_camera = None

    def _placed_heading(self, yaw: float) -> dict[str, float]:
        """The car's heading after placing, and how it sits against the track.

        Reported from the settled car itself (degrees, counter-clockwise from
        the map's +x axis, as in RViz), with the angle to the direction of
        travel on the nearest stretch of track.
        """

        qpos = np.asarray(self._jax.device_get(self._state.data.qpos), dtype=np.float64)
        w, x, y, z = qpos[3:7]
        heading = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        reference = self.track.reference_line
        points = np.asarray(reference.points)
        tangents = np.asarray(reference.tangents)
        nearest = int(np.argmin(np.sum((points[:, :2] - qpos[:2]) ** 2, axis=1)))
        along = math.atan2(tangents[nearest, 1], tangents[nearest, 0])
        relative = (heading - along + math.pi) % (2.0 * math.pi) - math.pi
        return {
            "x": round(float(qpos[0]), 3),
            "y": round(float(qpos[1]), 3),
            "yaw": heading,
            "heading_deg": round(math.degrees(heading), 1),
            "track_relative_deg": round(math.degrees(relative), 1),
            "requested_yaw": float(yaw),
        }

    def _drive(self) -> None:
        from ..training.common import _frame, _termination_reason

        self._index = 0
        frame: dict[str, Any] = self._frame0
        if self._record_on_start:
            self._start_recording(frame)
        self._open_depth_camera()
        deadline = time.perf_counter()
        # (wall time, simulated time) over the last second: the achieved rate.
        history: deque[tuple[float, float]] = deque()
        sim_time = 0.0
        # Above 1x the page gets 30 poses a second and interpolates between
        # them; the frames in between skip depth and packaging (unless a
        # recording needs them), leaving the time for physics.
        last_published = 0.0
        while not self._stop.is_set():
            with self.shared.lock:
                keys = dict(self.shared.keys)
                restart, self.shared.restart = self.shared.restart, False
                place, self.shared.place = self.shared.place, None
                commands, self.shared.commands = self.shared.commands, []
                rate, paused = self.shared.rate, self.shared.paused
                reload_props, self.shared.reload_props = self.shared.reload_props, False
            if reload_props:
                self._start_props_rebuild()
            if self._poll_props_rebuild():
                frame = self._frame0
                self._open_depth_camera()
                deadline = time.perf_counter()
                history.clear()
            if restart:
                self._restart("restarted")
                frame = self._frame0
            if place is not None:
                self._restart("placed", place)
                frame = self._with_depth(
                    _frame(
                        self._state,
                        np.zeros(2, dtype=np.float32),
                        np.float32(0.0),
                        None,
                        vehicle_model=self.env.model_mujoco,
                        env=self.env,
                        model_ids=self.env.model_ids,
                    ),
                    self._state,
                    force=True,
                )
                with self.shared.lock:
                    self.shared.frame_index += 1
                    self.shared.frames.append(
                        (self.shared.frame_index, self.shared.segment, frame_json(frame))
                    )
                self._event("placed", **self._placed_heading(place[2]))
            for command in commands:
                try:
                    self._handle(command, frame)
                except Exception as error:  # a failed save must not stop the sim
                    print(f"{command} failed: {error}", flush=True)
                    self._event("error", command=command, reason=str(error))
            if paused:
                # Paused: the car holds still; commands, restarts, and
                # placements still apply.
                history.clear()
                with self.shared.lock:
                    self.shared.achieved = 0.0
                time.sleep(0.02)
                deadline = time.perf_counter()
                continue
            if self.policy is not None:
                action = np.asarray(
                    self.policy(None, self._observation, self._state),
                    dtype=np.float32,
                )
            else:
                action = self.driver.update(keys, self.speed)
            self._index += 1
            self._observation, state, reward, done, info = self._step(
                np.int32(self._index), self._state, action
            )
            self._state = state
            ended = bool(np.asarray(done))
            now = time.perf_counter()
            publish = rate <= 1.0 or ended or now - last_published >= 1.0 / 30.0
            payload = None
            if publish or self._writer is not None or self._waypoints is not None:
                frame = self._with_depth(
                    _frame(
                        state,
                        action,
                        reward,
                        info,
                        vehicle_model=self.env.model_mujoco,
                        env=self.env,
                        model_ids=self.env.model_ids,
                    ),
                    state,
                )
                self.speed = float(np.asarray(frame["speed"]))
                if self._writer is not None:
                    self._writer.append(frame)
                if self._waypoints is not None:
                    self._waypoint_clock += self.timestep
                    self._waypoints.add(frame["position"], self.speed, self._waypoint_clock)
                if publish:
                    payload = self._live_payload(frame)
                    last_published = now
            else:
                self.speed = float(np.asarray(info.speed))
            sim_time += self.timestep
            history.append((now, sim_time))
            while len(history) > 2 and now - history[0][0] > 1.0:
                history.popleft()
            span = history[-1][0] - history[0][0]
            achieved = (history[-1][1] - history[0][1]) / span if span > 0.05 else 0.0
            with self.shared.lock:
                # Frame indices count simulated steps, published or not, so
                # the page keeps the sim's clock.
                self.shared.frame_index += 1
                if payload is not None:
                    self.shared.frames.append(
                        (self.shared.frame_index, self.shared.segment, payload)
                    )
                self.shared.achieved = achieved
            if ended:
                reason = _termination_reason(info, True)
                print(f"run ended: {reason}; restarting at the start line", flush=True)
                self._event("ended", reason=reason)
                # Let the end register before the car jumps back.
                time.sleep(0.0 if math.isinf(rate) else min(1.0, 1.0 / rate))
                self._restart(reason)
                frame = self._frame0
                deadline = time.perf_counter()
                history.clear()
                continue
            if math.isinf(rate):
                # As fast as it goes; let the web server thread run too.
                time.sleep(0)
                deadline = time.perf_counter()
                continue
            # Paced at `rate`; if a step overruns, carry on without bursting.
            deadline += self.timestep / rate
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = time.perf_counter()


class _WorldStep:
    """``env.step`` for one car, with the physics in MuJoCo's native engine.

    Stepping MJX's physics on a CPU took several times longer than the
    physics itself (about 7.5 ms a step on a fast desktop against 1.3 ms):
    the same car in a one-car :class:`~roboracer_sim.multi.MultiCarWorld`
    (the race engine) gives the same state, observation, reward, and
    termination from the C engine. Called as ``step(index, state, action)``;
    a state it did not return (a reset, a placement) is put into the world
    first. The environment's step is deterministic, so no key is needed.
    """

    def __init__(self, env: Any) -> None:
        self.env = env
        self.world: Any = None  # built on first use (a race never steps this)
        self._last: Any = None

    def build(self) -> None:
        """Build the world now (it compiles on its first step)."""

        if self.world is None:
            from ..multi import MultiCarWorld

            self.world = MultiCarWorld([self.env])

    def __call__(self, _index: Any, state: Any, action: Any) -> tuple[Any, ...]:
        self.build()
        world = self.world
        if state is not self._last:
            world.states[0] = state
            world._write_car(0, state)
            world._mujoco.mj_forward(world.model, world.data)
        result = world.step([np.asarray(action, dtype=np.float32)])[0]
        self._last = result.state
        done = np.bool_(result.done)
        return result.observation, result.state, result.reward, done, result.info


def parse_rate(value: Any) -> float:
    """A playback rate from the page: a positive factor, or "max" for no limit."""

    if isinstance(value, str) and value.strip().lower() in ("max", "inf", "infinity", "∞"):
        return math.inf
    rate = float(value)
    if math.isinf(rate) and rate > 0:
        return math.inf
    if not math.isfinite(rate) or not 0.01 <= rate <= 1000.0:
        raise ValueError("rate must be a factor between 0.01 and 1000, or 'max'")
    return rate


def create_live_app(session: TeleopSession, *, allow_edits: bool = False) -> Any:
    """The replay viewer plus the live WebSocket for ``session``.

    With ``allow_edits`` (a server on this machine only), the page may edit
    maps and place props; the live sim (keyboard teleop or a policy such as
    pure pursuit) can then rebuild its physics with
    newly placed props on request.
    """

    from fastapi import WebSocket, WebSocketDisconnect

    from .server import create_app

    rebuild = None
    if getattr(session, "_rebuildable", False):
        rebuild = getattr(session, "request_props_reload", None)
    app = create_app(session._live_root, allow_imports=allow_edits, on_props_applied=rebuild)

    @app.get("/api/live")
    async def live_info() -> dict[str, Any]:
        driver = getattr(session, "driver", None)
        with session.shared.lock:
            recording, waypoints = session.shared.recording, session.shared.waypoints
        with session.shared.lock:
            rate, paused = session.shared.rate, session.shared.paused
        return {
            "run_id": session.live_run_id,
            "mode": session.mode,
            "policy": session.policy_name,
            "agents": getattr(session, "agent_info", None),
            "rate": "max" if math.isinf(rate) else rate,
            "paused": paused,
            "track_id": session.track.track_id,
            "timestep": session.timestep,
            "maximum_speed": driver.maximum_speed if driver is not None else None,
            "limits": driver.limits() if driver is not None else None,
            "recording": recording,
            "waypoints": waypoints,
            "replay_root": str(session.replay_root),
            "path_root": str(session.path_root),
        }

    async def drive(socket: WebSocket) -> None:
        await socket.accept()
        tab = id(socket)
        # The newest limits change this tab sent: frames echo it, so the page can
        # tell frames sent before the sim saw the change from those after.
        tune_ack = {"seq": 0}
        with session.shared.lock:
            # Notices from before this tab opened are not news to it.
            seen_event = session.shared.event_count

        async def send_frames() -> None:
            loop = asyncio.get_running_loop()
            fresh_items = asyncio.Event()

            def wake() -> None:  # called on the sim thread
                try:
                    loop.call_soon_threadsafe(fresh_items.set)
                except RuntimeError:  # the page's loop has closed
                    pass

            with session.shared.lock:
                session.shared.frames.wakers.add(wake)
                session.shared.events.wakers.add(wake)
            try:
                await _send_loop(fresh_items)
            finally:
                with session.shared.lock:
                    session.shared.frames.wakers.discard(wake)
                    session.shared.events.wakers.discard(wake)

        async def _send_loop(fresh_items: asyncio.Event) -> None:
            nonlocal seen_event
            sent = -1
            while True:
                fresh_items.clear()
                with session.shared.lock:
                    fresh = [item for item in session.shared.frames if item[0] > sent]
                    events = [
                        event for number, event in session.shared.events if number > seen_event
                    ]
                    seen_event = session.shared.event_count
                    rate = session.shared.rate
                    state = {
                        # Which run these frames belong to: a tab left open
                        # from an earlier run reloads onto this one.
                        "session": session.live_run_id,
                        "recording": session.shared.recording,
                        "waypoints": session.shared.waypoints,
                        "rate": "max" if math.isinf(rate) else rate,
                        "paused": session.shared.paused,
                        "achieved": round(session.shared.achieved, 3),
                    }
                    driver = getattr(session, "driver", None)
                    if driver is not None:
                        state["limits"] = driver.limits()
                        state["tune_ack"] = tune_ack["seq"]
                for event in events:
                    await socket.send_json(event)
                # Every frame, in order: the page plays them back on the
                # simulation clock, so none may be skipped.
                for index, segment, frame in fresh:
                    await socket.send_json(
                        {"frame": frame, "index": index, "segment": segment, **state}
                    )
                    sent = index
                # Until the sim publishes again (or a quarter second passes,
                # for the play state: rate, pause, achieved speed).
                try:
                    await asyncio.wait_for(fresh_items.wait(), 0.25)
                except TimeoutError:
                    pass

        sender = asyncio.create_task(send_frames())
        try:
            while True:
                data = await socket.receive_json()
                with session.shared.lock:
                    if "keys" in data:
                        # Every tab reports its keys ten times a second; one
                        # left open in the background reports none held, and
                        # must not cancel the keys held in the tab in use.
                        keys = data.get("keys") or {}
                        session.shared.tab_keys[tab] = {
                            name: bool(keys.get(name, False)) for name in CONTROL_KEYS
                        }
                        _combine_keys(session.shared)
                    if data.get("restart"):
                        session.shared.restart = True
                    place = data.get("place")
                    if isinstance(place, dict):
                        try:
                            pose = tuple(float(place[name]) for name in ("x", "y", "yaw"))
                        except (KeyError, TypeError, ValueError):
                            pose = ()
                        if len(pose) == 3 and all(math.isfinite(value) for value in pose):
                            if isinstance(place.get("agent"), int):
                                pose = (place["agent"], *pose)  # a race: which car
                            session.shared.place = pose  # type: ignore[assignment]
                    if isinstance(data.get("focus"), int):
                        session.shared.focus = data["focus"]
                    if "rate" in data:
                        try:
                            session.shared.rate = parse_rate(data["rate"])
                        except (TypeError, ValueError):
                            pass
                    if isinstance(data.get("pause"), bool):
                        session.shared.paused = data["pause"]
                    tune = data.get("tune")
                    driver = getattr(session, "driver", None)
                    if isinstance(tune, dict) and driver is not None:
                        driver.tune(tune.get("speed_limit"), tune.get("sensitivity"))
                        if isinstance(tune.get("seq"), int):
                            tune_ack["seq"] = tune["seq"]
                    command = data.get("command")
                    if command in COMMANDS:
                        session.shared.commands.append(command)
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            # A closed tab must not leave the throttle held down.
            with session.shared.lock:
                session.shared.tab_keys.pop(tab, None)
                _combine_keys(session.shared)

    # Postponed annotations hide the locally imported type from FastAPI.
    drive.__annotations__["socket"] = WebSocket
    app.websocket("/api/live/drive")(drive)
    return app


def _combine_keys(shared: _Shared) -> None:
    """The car's keys: each held in at least one open tab (call under the lock)."""

    shared.keys = {
        name: any(keys.get(name, False) for keys in shared.tab_keys.values())
        for name in CONTROL_KEYS
    }


def resolve_track(name: str) -> str:
    """A track ID, bundle folder, or the name of a repository asset track.

    Real-world circuits ship in the repository's ``assets/tracks`` rather than
    the track search path, so ``--track red_bull_ring`` finds them too.
    """

    from ..tracks import load_track

    try:
        load_track(name)
    except (KeyError, FileNotFoundError, ValueError):
        for root in (Path.cwd(), Path(__file__).resolve().parents[3]):
            bundle = root / "assets" / "tracks" / name
            if (bundle / "manifest.toml").is_file():
                return str(bundle)
        raise
    return name


def main(argv: list[str] | None = None) -> None:
    from ..jax_cache import enable_compilation_cache

    enable_compilation_cache()
    parser = argparse.ArgumentParser(
        prog="roboracer-teleop",
        description="Drive the car live from the keyboard in the web viewer",
        epilog="Keys: W/↑ accelerate, S/↓ brake/reverse, A/D or ←/→ steer, "
        "Space brake hard, R restart, -/+ top speed, [/] steering sensitivity.",
    )
    parser.add_argument(
        "--track", default="flat_debug", help="track ID or bundle folder (default flat_debug)"
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=5.0,
        help="starting top speed in m/s (Top speed −/+ in the live bar change it)",
    )
    parser.add_argument(
        "--reverse-speed", type=float, default=2.0, help="top reverse speed in m/s"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--replay-root",
        default="artifacts/rollouts",
        help="where recorded drives are saved as replay runs (default artifacts/rollouts)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="start recording the drive at once (otherwise use the Record drive button)",
    )
    parser.add_argument(
        "--path-root",
        default=None,
        help="where waypoint CSVs are saved (default: the viewer's saved-path folder)",
    )
    parser.add_argument(
        "--waypoint-spacing",
        type=float,
        default=0.15,
        help="metres of travel between recorded waypoints (default 0.15)",
    )
    parser.add_argument(
        "--no-steering-assist",
        action="store_true",
        help="allow full steering lock at any speed (the car can roll over)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="where the physics runs (default cpu: steady real time beside the viewer)",
    )
    parser.add_argument(
        "--no-depth",
        action="store_true",
        help="do not render the ZED camera's depth for the viewer's depth panel",
    )
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    from ..lidar import add_lidar_arguments, lidar_config_from_args

    add_lidar_arguments(parser)
    arguments = parser.parse_args(argv)
    if arguments.max_speed <= 0 or arguments.reverse_speed < 0:
        parser.error("--max-speed must be positive and --reverse-speed non-negative")
    if arguments.waypoint_spacing <= 0:
        parser.error("--waypoint-spacing must be positive")

    import os

    # One car needs little GPU memory; do not reserve most of the card (JAX's
    # default), so teleop can run beside training or another session.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if arguments.device == "cpu":
        # One car steps as fast on the CPU (about 10 ms) as on the GPU, and
        # the CPU does not share time with the browser drawing splats, which
        # on one GPU can stretch a step past the 20 ms real-time budget.
        import jax

        jax.config.update("jax_platforms", "cpu")
    print(f"Loading {arguments.track} and compiling the physics…", flush=True)
    try:
        track = resolve_track(arguments.track)
    except (KeyError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    session = TeleopSession(
        track,
        maximum_speed=arguments.max_speed,
        minimum_speed=-arguments.reverse_speed if arguments.reverse_speed > 0 else -1e-3,
        replay_root=arguments.replay_root,
        path_root=arguments.path_root,
        waypoint_spacing=arguments.waypoint_spacing,
        record=arguments.record,
        steering_assist=not arguments.no_steering_assist,
        depth=not arguments.no_depth,
        lidar=lidar_config_from_args(arguments),
    )
    serve_live(
        session,
        host=arguments.host,
        port=arguments.port,
        open_browser=not arguments.no_browser,
    )


def serve_live(
    session: TeleopSession,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> None:
    """Compile ``session``, start it, and serve the live viewer until Ctrl+C."""

    import uvicorn

    session.prepare()
    # Everything made so far (compiled programs, models, tables) lives as long
    # as the session: freeze it out of the garbage collector, whose full passes
    # over it otherwise stall the sim for 100-350 ms now and then (a visible
    # hitch). Done here, before the sim, the server, and the page start.
    gc.collect()
    gc.freeze()
    session.gc_frozen = True  # a props rebuild freezes its new physics too
    url = f"http://{host}:{port}/?run={session.live_run_id}&live=1"
    agents = getattr(session, "agent_info", None) or []
    someone_drives = any(agent.get("keyboard") for agent in agents)
    if session.mode == "policy" or (session.mode == "race" and not someone_drives):
        how = (
            "Pause/resume and the speed (0.25x to 8x, or max) are in the page; "
            "Space pauses, R restarts, double-click a car to place it."
        )
    elif session.mode == "race":
        how = (
            "Click the 3-D view, then drive your car: W/↑ accelerate, S/↓ brake/reverse, "
            "A/D or ←/→ steer, Space brake, R restart, −/+ top speed, [/] steering "
            "sensitivity; pause and sim speed are in the page."
        )
    else:
        how = (
            "Click the 3-D view, then drive: W/↑ accelerate, S/↓ brake/reverse, "
            "A/D or ←/→ steer, Space brake, R restart, −/+ top speed, [/] steering "
            "sensitivity."
        )
    print(
        f"\nLive {session.policy_name} on {session.track.track_id}: {url}\n"
        f"{how} Ctrl+C here to quit.\n",
        flush=True,
    )
    session.start()
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        from .imports import LOOPBACK_HOSTS

        app = create_live_app(session, allow_edits=host in LOOPBACK_HOSTS)
        uvicorn.run(app, host=host, port=port, log_level="warning")
    finally:
        session.stop()
        if session.saved_runs:
            print(
                f"Saved {len(session.saved_runs)} run(s) to {session.replay_root}: "
                + ", ".join(session.saved_runs)
            )
        for path in session.saved_paths:
            print(f"Saved waypoints: {path}")


if __name__ == "__main__":  # pragma: no cover
    main()

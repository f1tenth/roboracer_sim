"""Several agents racing on one track, live in the viewer and as one replay.

A :class:`RaceSession` runs a :class:`~roboracer_sim.multi.MultiCarWorld`
(the cars share one physics world, so they collide) with one controller per
car: a policy ``policy(params, observation, state)`` returning an action in
that car's own environment's action space, or the keyboard for at most one
car. It serves the same live page as teleop and live play: pause, speed,
recording, waypoints, R to restart, and double-click any car to place it.

Each frame is car 0's full replay frame plus ``agents_*`` fields holding
every car's pose, joints, and race telemetry (leading dimension: the cars),
so a recorded race replays every car and the viewer can follow any of them.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .depth_camera import DepthCamera
from .teleop import TeleopDriver, TeleopSession, frame_json

__all__ = ["AGENT_COLOURS", "AGENT_FIELDS", "Agent", "RaceSession", "race_frame"]

# Distinct, readable colours for up to twelve cars (then they repeat).
AGENT_COLOURS = (
    "#00d1da",  # RoboRacer cyan
    "#fc00ff",  # RoboRacer magenta
    "#ff7a45",
    "#ffd23f",
    "#4da3ff",
    "#7cf29c",
    "#ff4f8b",
    "#b78cff",
    "#ff9f1c",
    "#e0e0e0",
    "#2ec4b6",
    "#9a7bff",
)

# Per-car fields every frame carries as ``agents_<name>`` (cars first).
AGENT_FIELDS = (
    "position",
    "orientation",
    "steering_angles",
    "suspension_displacements",
    "wheel_angles",
    "action",
    "reward",
    "speed",
    "target_speed",
    "track_speed",
    "slip",
    "progress",
    "lap_count",
    "current_lap_time",
    "last_lap_time",
    "best_lap_time",
    "lateral_error",
    "heading_error",
    "collision",
    "offroad",
    "offroad_fraction",
    "lidar_scan",
    "lidar_pose",
)


@dataclass
class Agent:
    """One car in a race: its environment and how it is driven."""

    name: str
    env: Any
    # policy(params, observation, state) -> action; None: the keyboard drives.
    policy: Callable[..., Any] | None = None
    params: Any = None
    kind: str = "policy"
    colour: str = ""
    # Keyboard car: its top speed (m/s); otherwise the vehicle's limit.
    speed: float | None = None
    # Starting-grid lane: metres left of the track's line (None: automatic).
    lane: float | None = None

    @property
    def keyboard(self) -> bool:
        return self.policy is None


def race_frame(frames: Sequence[dict[str, Any]], primary: int = 0) -> dict[str, Any]:
    """Car ``primary``'s frame plus every car's ``agents_*`` fields."""

    combined = dict(frames[primary])
    for name in AGENT_FIELDS:
        values = [frame.get(name) for frame in frames]
        if any(value is None for value in values):
            continue
        combined[f"agents_{name}"] = np.stack([np.asarray(value) for value in values])
    return combined


def _live_view(frame: dict[str, Any], focus: int) -> dict[str, Any]:
    """A race frame for the live page: only the followed car's lidar scan.

    The page draws one car's scan (the followed one); every car's scan in
    every message (about 30 kB at 50 Hz with four cars) only costs bandwidth
    and parsing. Recordings keep them all.
    """

    scans = frame.get("agents_lidar_scan")
    if scans is None:
        return frame
    # The scan and the pose it was taken from travel together (the page's
    # focus can switch a frame before the server's).
    view = {
        name: value
        for name, value in frame.items()
        if name not in ("agents_lidar_scan", "agents_lidar_pose")
    }
    view["lidar_scan"] = np.asarray(scans)[focus]
    poses = frame.get("agents_lidar_pose")
    if poses is not None:
        view["lidar_pose"] = np.asarray(poses)[focus]
    return view


class RaceSession(TeleopSession):
    """Live multi-agent racing: every car in one physics world, one page."""

    recording_kind = "race"

    def __init__(
        self,
        agents: Sequence[Agent],
        *,
        rate: float = 1.0,
        replay_root: str = "artifacts/rollouts",
        path_root: str | None = None,
        record: bool = False,
        seed: int = 0,
        depth: bool = True,
        car_contact_is_collision: bool = False,
    ) -> None:
        from ..multi import MultiCarWorld

        if not agents:
            raise ValueError("give at least one agent")
        if sum(agent.keyboard for agent in agents) > 1:
            raise ValueError("only one car can be driven from the keyboard")
        self.agents = list(agents)
        for index, agent in enumerate(self.agents):
            if not agent.colour:
                agent.colour = AGENT_COLOURS[index % len(AGENT_COLOURS)]
        names = ", ".join(f"{agent.name} ({agent.kind})" for agent in self.agents)
        super().__init__(
            env=self.agents[0].env,
            policy=self._never_called,
            policy_name=f"race: {names}",
            rate=rate,
            replay_root=replay_root,
            path_root=path_root,
            record=record,
            seed=seed,
            depth=depth,
        )
        self.mode = "race"
        # Props become solid in a race the next time it starts (no live rebuild).
        self._rebuildable = False
        # The page follows your car (else car 1) from behind: start it at the
        # back of the grid, so the chase camera sees the whole field from the
        # first frame instead of only the leader with everyone behind it.
        followed = next((index for index, agent in enumerate(self.agents) if agent.keyboard), 0)
        order = [index for index in range(len(self.agents)) if index != followed]
        self.world = MultiCarWorld(
            [agent.env for agent in self.agents],
            car_contact_is_collision=car_contact_is_collision,
            lanes=[agent.lane for agent in self.agents],
            grid_order=[*order, followed],
        )
        keyboard = next((agent for agent in self.agents if agent.keyboard), None)
        if keyboard is not None:
            vehicle = keyboard.env.config.vehicle
            if getattr(keyboard.env.config.action, "mode", "physical") != "physical":
                raise ValueError("the keyboard car needs physical actions")
            self.driver = TeleopDriver(
                steering_limit=vehicle.steering_limit,
                maximum_speed=float(keyboard.speed or min(5.0, vehicle.maximum_target_speed)),
                minimum_speed=float(vehicle.minimum_target_speed),
                timestep=self.timestep,
                wheelbase=vehicle.wheelbase,
                speed_ceiling=float(vehicle.maximum_target_speed),
            )
        # The car the page follows: its depth image and its waypoints.
        self.focus = next(
            (index for index, agent in enumerate(self.agents) if agent.keyboard), 0
        )
        self._speeds = [0.0] * len(self.agents)

    @staticmethod
    def _never_called(*_: Any) -> Any:  # pragma: no cover - RaceSession steps itself
        raise RuntimeError("RaceSession drives its agents directly")

    @property
    def agent_info(self) -> list[dict[str, Any]]:
        return [
            {
                "name": agent.name,
                "kind": agent.kind,
                "colour": agent.colour,
                "keyboard": agent.keyboard,
            }
            for agent in self.agents
        ]

    # -- frames ------------------------------------------------------------------
    def _car_frames(self, actions: Sequence[Any], results: Sequence[Any] | None) -> list[dict]:
        from ..training.common import _frame

        frames = []
        for index, agent in enumerate(self.agents):
            state = self.world.states[index]
            reward = results[index].reward if results else np.float32(0.0)
            info = results[index].info if results else None
            frames.append(
                _frame(
                    state,
                    np.asarray(actions[index], dtype=np.float32),
                    reward,
                    info,
                    vehicle_model=agent.env.model_mujoco,
                    env=agent.env,
                    model_ids=agent.env.model_ids,
                )
            )
        return frames

    def _with_depth(
        self,
        frame: dict[str, Any],
        state: Any,
        *,
        camera_here: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """The followed car's ZED depth, with the other cars in view."""

        config = self._depth_config
        if config is None:
            return frame
        focus = self.focus
        qpos = np.asarray(self.world.states[focus].data.qpos)
        others = []
        for index in range(len(self.agents)):
            if index == focus:
                continue
            # Its joints too, so its wheels steer, bounce, and spin in view.
            others.append(np.asarray(self.world.states[index].data.qpos))
        if camera_here:
            with DepthCamera(self.env.model_mujoco, config, others=len(others)) as camera:
                frame["depth"] = camera.render(qpos, others)
            return frame

        def render() -> np.ndarray:
            if self._depth_camera is None:
                self._depth_camera = DepthCamera(
                    self.env.model_mujoco, config, others=len(others)
                )
            return self._depth_camera.render(qpos, others)

        # Following another car shows its view at once, not the last image.
        force = force or focus != getattr(self, "_depth_focus", focus)
        self._depth_focus = focus
        frame["depth"] = self._render_depth(render, force=force)
        return frame

    def _compose(self, frames: list[dict[str, Any]], *, force: bool = False) -> dict[str, Any]:
        return self._with_depth(race_frame(frames, 0), None, force=force)

    # -- setup ---------------------------------------------------------------------
    def prepare(self) -> None:
        """Compile every car's step, grid the cars, and publish the live run."""

        from ..training.common import REWARD_COMPONENT_NAMES, _jsonable, lidar_manifest
        from . import snapshot_track_assets, snapshot_vehicle_asset
        from .depth_camera import open_depth_camera
        from .store import RolloutWriter

        zeros = [self._zero_action(agent) for agent in self.agents]
        self.world.reset()
        self.world.step(zeros)  # compiles each car's step before the clock starts
        self.world.reset()
        # The policies compile on their first call too.
        for index, agent in enumerate(self.agents):
            if agent.policy is not None:
                agent.policy(
                    agent.params, self.world.observations[index], self.world.states[index]
                )
        self._state = self.world.states[0]
        self._observation = self.world.observations[0]
        if self._depth_config is not None:
            camera = open_depth_camera(self.env.model_mujoco, self._depth_config)
            if camera is None:
                self._depth_config = None
            else:
                camera.close()
        frames = self._car_frames(zeros, None)
        self._frame0 = self._compose_here(frames)
        self._config = {
            "environment": _jsonable(self.env.config),
            "reward_component_names": list(REWARD_COMPONENT_NAMES),
            "agents": self.agent_info,
            **lidar_manifest(self.env.config),
        }
        if self._depth_config is not None:
            self._config["sensor_observation"] = self._depth_config.manifest()
        writer = RolloutWriter(
            self._live_root,
            track_id=self.track.track_id,
            track_version=getattr(self.track, "version", "1"),
            track_hash=getattr(self.track, "content_hash", ""),
            timestep=self.timestep,
            seed=self.seed,
            policy={"name": f"{self.policy_name} (live)", "agents": self.agent_info},
            kind="race",
            config=self._config,
        )
        snapshot_track_assets(writer, self.track)
        snapshot_vehicle_asset(writer, self.env.model_mujoco)
        writer.append(self._frame0)
        stored = writer.finalize(termination_reason="live")
        self.live_run_id = stored.manifest.run_id
        self._live_assets = stored.path / "assets"
        with self.shared.lock:
            self.shared.frames.append((0, 0, frame_json(self._frame0)))

    def _compose_here(self, frames: list[dict[str, Any]]) -> dict[str, Any]:
        """Like :meth:`_compose`, rendering depth on this (setup) thread."""

        return self._with_depth(race_frame(frames, 0), None, camera_here=True)

    def _zero_action(self, agent: Agent) -> np.ndarray:
        return np.zeros(int(getattr(agent.env, "action_size", 2)), dtype=np.float32)

    def _start_recording(self, frame: dict[str, Any]) -> None:
        super()._start_recording(frame)
        if self._writer is not None:
            self._writer.policy = {"name": self.policy_name, "agents": self.agent_info}

    # -- the loop ------------------------------------------------------------------
    def _restart(self, reason: str, pose: tuple[float, float, float] | None = None) -> None:
        """Every car back on the grid (R), or one car moved (``pose``: agent, x, y, yaw)."""

        if pose is None:
            for finish in (self._finish_recording, self._finish_waypoints):
                try:
                    finish(reason)
                except Exception as error:  # a failed save must not stop the sim
                    print(f"saving failed: {error}", flush=True)
                    self._event("error", command="save", reason=str(error))
            self.world.reset()
            self.driver.reset()
            with self.shared.lock:
                self.shared.segment += 1
        self._index = 0

    def _drive(self) -> None:
        jax = self._jax
        world = self.world
        count = len(self.agents)
        self._index = 0
        frame: dict[str, Any] = self._frame0
        if self._record_on_start:
            self._start_recording(frame)
        deadline = time.perf_counter()
        history: deque[tuple[float, float]] = deque()
        sim_time = 0.0
        last_published = 0.0
        actions = [self._zero_action(agent) for agent in self.agents]
        while not self._stop.is_set():
            with self.shared.lock:
                keys = dict(self.shared.keys)
                restart, self.shared.restart = self.shared.restart, False
                place, self.shared.place = self.shared.place, None
                commands, self.shared.commands = self.shared.commands, []
                rate, paused = self.shared.rate, self.shared.paused
                focus = getattr(self.shared, "focus", None)
            if focus is not None and 0 <= focus < count:
                self.focus = focus
            if restart:
                self._restart("restarted")
                frame = self._compose(self._car_frames(actions, None), force=True)
            if place is not None:
                agent_index, x, y, yaw = self._placement(place)
                world.place(agent_index, x, y, yaw)
                if self.agents[agent_index].keyboard:
                    self.driver.reset()
                frame = self._compose(self._car_frames(actions, None), force=True)
                with self.shared.lock:
                    self.shared.frame_index += 1
                    self.shared.segment += 1
                    self.shared.frames.append(
                        (self.shared.frame_index, self.shared.segment, frame_json(frame))
                    )
                self._state = world.states[agent_index]
                heading = self._placed_heading(yaw)
                self._state = world.states[0]
                self._event(
                    "placed", agent=agent_index, name=self.agents[agent_index].name, **heading
                )
            for command in commands:
                try:
                    self._handle(command, frame)
                except Exception as error:  # a failed save must not stop the sim
                    print(f"{command} failed: {error}", flush=True)
                    self._event("error", command=command, reason=str(error))
            if paused:
                history.clear()
                with self.shared.lock:
                    self.shared.achieved = 0.0
                time.sleep(0.02)
                deadline = time.perf_counter()
                continue
            for index, agent in enumerate(self.agents):
                if agent.keyboard:
                    actions[index] = self.driver.update(keys, self._speeds[index])
                else:
                    action = agent.policy(
                        agent.params, world.observations[index], world.states[index]
                    )
                    if isinstance(action, jax.Array):
                        action = jax.device_get(action)
                    actions[index] = np.asarray(action, dtype=np.float32)
            results = world.step(actions)
            self._index += 1
            for index, result in enumerate(results):
                self._speeds[index] = float(np.asarray(result.info.speed))
            now = time.perf_counter()
            ended = [index for index, result in enumerate(results) if result.done]
            publish = rate <= 1.0 or bool(ended) or now - last_published >= 1.0 / 30.0
            payload = None
            if publish or self._writer is not None or self._waypoints is not None:
                frames = self._car_frames(actions, results)
                frame = self._compose(frames)
                if self._writer is not None:
                    self._writer.append(frame)
                if self._waypoints is not None:
                    self._waypoint_clock += self.timestep
                    followed = frames[self.focus]
                    self._waypoints.add(
                        followed["position"], self._speeds[self.focus], self._waypoint_clock
                    )
                if publish:
                    payload = self._live_payload(_live_view(frame, self.focus))
                    payload["focus"] = self.focus
                    last_published = now
            sim_time += self.timestep
            history.append((now, sim_time))
            while len(history) > 2 and now - history[0][0] > 1.0:
                history.popleft()
            span = history[-1][0] - history[0][0]
            achieved = (history[-1][1] - history[0][1]) / span if span > 0.05 else 0.0
            with self.shared.lock:
                self.shared.frame_index += 1
                if payload is not None:
                    self.shared.frames.append(
                        (self.shared.frame_index, self.shared.segment, payload)
                    )
                self.shared.achieved = achieved
            for index in ended:
                from ..training.common import _termination_reason

                reason = _termination_reason(results[index].info, True)
                if results[index].car_contact and reason == "collision":
                    reason = "collision with another car"
                agent = self.agents[index]
                print(f"{agent.name}: run ended ({reason}); back to its grid slot", flush=True)
                self._event("ended", agent=index, name=agent.name, reason=reason)
                world.reset_car(index)
                if agent.keyboard:
                    self.driver.reset()
            if math.isinf(rate):
                time.sleep(0)
                deadline = time.perf_counter()
                continue
            deadline += self.timestep / rate
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                deadline = time.perf_counter()

    def _placement(self, place: tuple[float, ...]) -> tuple[int, float, float, float]:
        """``(agent, x, y, yaw)`` from a placement; older pages send no agent."""

        if len(place) == 4:
            agent, x, y, yaw = place
            index = int(agent)
        else:
            x, y, yaw = place
            index = self.focus
        if not 0 <= index < len(self.agents):
            index = self.focus
        return index, float(x), float(y), float(yaw)

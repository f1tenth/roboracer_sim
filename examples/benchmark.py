"""Where a race step's time goes on this machine.

Runs pure-pursuit cars in one world (as ``race.py`` does, without the viewer)
and times each part of a control step: the controllers, the per-car JAX
bookkeeping, the MuJoCo physics, the lidar, the replay frames, the depth
camera, and the live page's JSON. Paste its table when reporting a slow
machine::

    uv run python examples/benchmark.py
    uv run python examples/benchmark.py --agents 1 --track red_bull_ring --lidar
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", default="bristol_motor_speedway")
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--steps", type=int, default=500, help="control steps to time")
    parser.add_argument("--no-depth", action="store_true")
    from roboracer_sim.lidar import add_lidar_arguments, lidar_config_from_args

    add_lidar_arguments(parser)
    args = parser.parse_args(argv)

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax

    jax.config.update("jax_platforms", "cpu")
    from roboracer_sim.jax_cache import enable_compilation_cache

    enable_compilation_cache()
    import mujoco

    from roboracer_sim import (
        ActionConfig,
        EnvConfig,
        EpisodeConfig,
        ObservationConfig,
        ResetConfig,
        TrackConfig,
        VehicleConfig,
        make,
    )
    from roboracer_sim.multi import MultiCarWorld
    from roboracer_sim.replay.depth_camera import DepthCameraConfig, open_depth_camera
    from roboracer_sim.replay.race import race_frame
    from roboracer_sim.replay.teleop import frame_json, resolve_track
    from roboracer_sim.training.common import _frame

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_pure_pursuit import PurePursuitConfig, make_policy

    cpu = platform.processor() or platform.machine()
    system = f"{platform.system()} {platform.release()}"
    print(f"{system}, {cpu}, Python {platform.python_version()}")
    print(f"JAX {jax.__version__}, MuJoCo {mujoco.__version__}")
    print(f"Building {args.agents} car(s) on {args.track} and compiling…", flush=True)
    env = make(
        EnvConfig(
            backend="mjx",
            vehicle=VehicleConfig(
                maximum_target_speed=8.0, spawn_xy_noise=0.0, spawn_yaw_noise=0.0
            ),
            track=TrackConfig(track=resolve_track(args.track)),
            reset=ResetConfig(mode="authored", authored_spawn_index=0),
            observation=ObservationConfig(mode="state"),
            action=ActionConfig(mode="physical"),
            episode=EpisodeConfig(duration_seconds=1e6, offroad_grace_seconds=1e6),
            lidar=lidar_config_from_args(args),
        )
    )
    count = args.agents
    lanes = [((k + 1) // 2) * 0.3 * (1 if k % 2 else -1) for k in range(count)]
    policies = [
        make_policy(env, PurePursuitConfig(maximum_speed=6.0), None, lane)[0] for lane in lanes
    ]
    world = MultiCarWorld([env] * count, lanes=lanes)
    camera = None
    if not args.no_depth:
        camera = open_depth_camera(env.model_mujoco, DepthCameraConfig())
        if camera is not None:
            camera.close()
            from roboracer_sim.replay.depth_camera import DepthCamera

            camera = DepthCamera(env.model_mujoco, DepthCameraConfig(), others=count - 1)

    # Time the parts of world.step by wrapping what it calls.
    seconds: dict[str, float] = defaultdict(float)

    def timed(name: str, function: Any) -> Any:
        def call(*a: Any, **k: Any) -> Any:
            started = time.perf_counter()
            try:
                return function(*a, **k)
            finally:
                seconds[name] += time.perf_counter() - started

        return call

    controls, finish, *rest = world._compiled[id(env)]
    world._compiled[id(env)] = (
        timed("JAX: controls", controls),
        timed("JAX: step bookkeeping", finish),
        *rest,
    )

    class Physics:
        def __getattr__(self, name: str) -> Any:
            return getattr(mujoco, name)

        mj_step = staticmethod(timed("MuJoCo physics", mujoco.mj_step))

    world._lidar_sees_cars = timed("lidar (other cars)", world._lidar_sees_cars)
    observations = world.reset()
    actions = [np.zeros(2, np.float32)] * count

    def one_step(clock: bool) -> None:
        nonlocal observations, actions
        started = time.perf_counter()
        actions = [
            np.asarray(policy(None, observations[i], world.states[i]), np.float32)
            for i, policy in enumerate(policies)
        ]
        seconds["controllers (pure pursuit)"] += time.perf_counter() - started
        started = time.perf_counter()
        results = world.step(actions)
        seconds["world.step total"] += time.perf_counter() - started
        observations = [r.observation for r in results]
        started = time.perf_counter()
        frames = [
            _frame(
                world.states[i],
                actions[i],
                results[i].reward,
                results[i].info,
                vehicle_model=env.model_mujoco,
                env=env,
                model_ids=env.model_ids,
            )
            for i in range(count)
        ]
        frame = race_frame(frames, 0)
        seconds["replay frames"] += time.perf_counter() - started
        if camera is not None:
            started = time.perf_counter()
            qpos = [np.asarray(s.data.qpos) for s in world.states]
            frame["depth"] = camera.render(qpos[0], qpos[1:])
            seconds["depth image"] += time.perf_counter() - started
        started = time.perf_counter()
        frame_json(frame)
        seconds["live page JSON"] += time.perf_counter() - started
        for index, result in enumerate(results):
            if result.done:
                world.reset_car(index)

    for _ in range(30):  # compile and settle
        one_step(False)
    world._mujoco = Physics()
    seconds.clear()
    started = time.perf_counter()
    for _ in range(args.steps):
        one_step(True)
    total = time.perf_counter() - started
    budget = float(env.control_timestep)
    inner = ("JAX: controls", "JAX: step bookkeeping", "MuJoCo physics", "lidar (other cars)")
    seconds["world.step other"] = seconds["world.step total"] - sum(seconds[k] for k in inner)
    order = [
        "controllers (pure pursuit)",
        *inner,
        "world.step other",
        "replay frames",
        "depth image",
        "live page JSON",
    ]
    allowed = f"real time allows {1000 * budget:.0f} ms a step"
    print(f"\n{count} car(s), {args.steps} steps; {allowed}\n")
    print(f"{'part':<30}{'ms/step':>9}{'share':>8}")
    for name in order:
        if name in seconds:
            value = seconds[name] / args.steps
            print(f"{name:<30}{1000 * value:>9.2f}{seconds[name] / total:>8.0%}")
    step = total / args.steps
    print(f"{'total':<30}{1000 * step:>9.2f}")
    print(f"\nreal-time factor (no viewer): {budget / step:.2f}x")
    if camera is not None:
        camera.close()


if __name__ == "__main__":
    main()

"""Race several agents on one track, live in the viewer or as a saved replay.

All cars share one physics world, so they collide; each runs its own
controller and keeps its own laps, checkpoints, and termination, exactly as a
single car would. Choose the cars with ``--agent`` (once per car) or with
``--agents N --controller KIND`` (N cars of one kind, then any ``--agent``
replaces the first ones):

    pure_pursuit[:path=NAME,speed=6,lane=0.3,lookahead=0.6]   the pure-pursuit baseline
    ppo:checkpoint=DIR                               a trained PPO checkpoint
    keyboard[:speed=5]                               you (one car at most)
    python:module.or.file.py:function                your own controller
    idle                                             a parked car

A Python controller is ``function(env) -> policy`` where
``policy(params, observation, state)`` returns a physical
``[steering, target_speed]`` action (``env`` uses physical actions).

    uv run python examples/race.py --track bristol_motor_speedway --agents 4
    uv run python examples/race.py --track hallwaytest \\
        --agent keyboard --agent pure_pursuit --agent pure_pursuit:speed=3
    uv run python examples/race.py --track bristol_motor_speedway --agents 3 \\
        --record-only --duration-seconds 60
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

KINDS = ("pure_pursuit", "ppo", "keyboard", "python", "idle")
ALIASES = {"pp": "pure_pursuit", "purepursuit": "pure_pursuit", "you": "keyboard"}


def parse_agent(text: str) -> tuple[str, dict[str, str]]:
    """``kind[:key=value,...]`` (``python:target`` keeps its target whole)."""

    kind, _, rest = text.partition(":")
    kind = ALIASES.get(kind.strip().lower(), kind.strip().lower())
    if kind not in KINDS:
        raise ValueError(f"unknown controller {kind!r}; choose from {', '.join(KINDS)}")
    if kind == "python":
        if not rest:
            raise ValueError("python controllers need a target: python:module:function")
        return kind, {"target": rest}
    options: dict[str, str] = {}
    for item in filter(None, (part.strip() for part in rest.split(","))):
        key, equals, value = item.partition("=")
        if not equals:
            raise ValueError(f"option {item!r} must be key=value")
        options[key.strip().lower()] = value.strip()
    return kind, options


def _load_target(target: str) -> Any:
    """``package.module:function`` or ``path/to/file.py:function``."""

    location, _, name = target.rpartition(":")
    if not location or not name:
        raise ValueError(f"{target!r} must be module:function or file.py:function")
    if location.endswith(".py"):
        spec = importlib.util.spec_from_file_location(Path(location).stem, location)
        if spec is None or spec.loader is None:
            raise ValueError(f"cannot load {location}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(location)
    return getattr(module, name)


def main(argv: list[str] | None = None) -> None:
    from roboracer_sim.jax_cache import enable_compilation_cache

    enable_compilation_cache()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--track", default="bristol_motor_speedway")
    parser.add_argument("--agent", action="append", default=[], help="one car's controller")
    parser.add_argument("--agents", type=int, help="number of cars")
    parser.add_argument(
        "--controller", default="pure_pursuit", help="controller for --agents cars"
    )
    parser.add_argument("--rate", default="1", help="speed: real-time factor or 'max'")
    parser.add_argument(
        "--contact-ends-run",
        action="store_true",
        help="a bump between cars ends both cars' runs (default: they bump and race on)",
    )
    parser.add_argument("--replay-root", type=Path, default=Path("artifacts/rollouts"))
    parser.add_argument(
        "--record", action="store_true", help="record the live race from the start"
    )
    parser.add_argument(
        "--record-only",
        action="store_true",
        help="no viewer: race as fast as possible and save one replay with every car",
    )
    parser.add_argument(
        "--duration-seconds", type=float, default=60.0, help="for --record-only"
    )
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    from roboracer_sim.lidar import add_lidar_arguments, lidar_config_from_args

    add_lidar_arguments(parser)
    args = parser.parse_args(argv)

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.device == "cpu":
        jax.config.update("jax_platforms", "cpu")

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
    from roboracer_sim.replay.race import Agent, RaceSession
    from roboracer_sim.replay.teleop import parse_rate, resolve_track, serve_live

    try:
        specs = [parse_agent(text) for text in args.agent]
        if args.agents is not None:
            if args.agents < 1:
                raise ValueError("--agents must be at least 1")
            default = parse_agent(args.controller)
            specs = specs + [default] * max(0, args.agents - len(specs))
        if not specs:
            specs = [parse_agent("pure_pursuit"), parse_agent("pure_pursuit")]
        if sum(kind == "keyboard" for kind, _ in specs) > 1:
            raise ValueError("only one car can be driven from the keyboard")
        if args.record_only and any(kind == "keyboard" for kind, _ in specs):
            raise ValueError("--record-only races without the viewer; drop the keyboard car")
        rate = math.inf if args.record_only else parse_rate(args.rate)
        track = resolve_track(args.track)
    except (KeyError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))

    # One environment for every physical-action car (cars of one environment
    # share its compiled step); top speeds are each controller's own.
    speeds = [float(options.get("speed", 0) or 0) for _, options in specs]
    vehicle = VehicleConfig(
        minimum_target_speed=-2.0,
        maximum_target_speed=max([8.0, *speeds]),
        spawn_xy_noise=0.0,
        spawn_yaw_noise=0.0,
    )
    episode = EpisodeConfig(duration_seconds=24 * 3600.0, offroad_grace_seconds=24 * 3600.0)
    lidar = lidar_config_from_args(args)
    print(f"Building {len(specs)} cars on {track} and compiling the physics…", flush=True)
    shared_env = make(
        EnvConfig(
            backend="mjx",
            vehicle=vehicle,
            track=TrackConfig(track=track),
            reset=ResetConfig(mode="authored", authored_spawn_index=0),
            observation=ObservationConfig(mode="state"),
            action=ActionConfig(mode="physical"),
            episode=episode,
            lidar=lidar,
        )
    )

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Pure-pursuit cars without a lane spread across the track (0, +, -, ...),
    # so they can run side by side and pass instead of queueing on one line.
    followers = sum(kind == "pure_pursuit" and "lane" not in o for kind, o in specs)
    half_width = float(np.min(np.asarray(shared_env.track_spec.reference_line.widths)))
    step = min(0.45, max(0.0, (half_width - 0.3) / max(1, math.ceil((followers - 1) / 2))))
    lanes = [((k + 1) // 2) * step * (1 if k % 2 else -1) for k in range(followers)]
    agents = []
    counts: dict[str, int] = {}
    for kind, options in specs:
        counts[kind] = counts.get(kind, 0) + 1
        name = f"{kind.replace('_', ' ')} {counts[kind]}"
        if kind == "pure_pursuit":
            from run_pure_pursuit import PurePursuitConfig, make_policy

            controller = PurePursuitConfig(
                maximum_speed=float(options.get("speed", 6.0)),
                base_lookahead=float(options.get("lookahead", 0.6)),
                authored_speed_scale=float(options.get("authored_speed_scale", 0.75)),
            )
            lane = float(options.get("lane", lanes.pop(0) if lanes else 0.0))
            policy, _, _ = make_policy(shared_env, controller, options.get("path"), lane)
            if options.get("path"):
                name += f" ({options['path']})"
            agents.append(Agent(name, shared_env, policy, kind=kind, lane=lane))
        elif kind == "ppo":
            agents.append(_ppo_agent(name, options, track, episode, lidar))
        elif kind == "keyboard":
            agents.append(Agent("you", shared_env, None, kind=kind))
        elif kind == "python":
            factory = _load_target(options["target"])
            agents.append(Agent(name, shared_env, factory(shared_env), kind=options["target"]))
        else:  # idle

            def parked(_params: Any, _observation: Any, _state: Any) -> np.ndarray:
                return np.zeros(2, dtype=np.float32)

            agents.append(Agent(name, shared_env, parked, kind=kind))
    for agent, speed in zip(agents, speeds, strict=True):
        if agent.keyboard and speed:
            agent.speed = speed

    session = RaceSession(
        agents,
        rate=rate,
        replay_root=str(args.replay_root),
        record=args.record or args.record_only,
        depth=not args.no_depth,
        car_contact_is_collision=args.contact_ends_run,
    )
    if not args.record_only:
        serve_live(session, port=args.port, open_browser=not args.no_browser)
        return

    # Offline: as fast as possible for the requested simulated time.
    session.prepare()
    steps = int(round(args.duration_seconds / session.timestep))
    print(f"Racing {len(agents)} cars for {args.duration_seconds:g} s of simulated time…")
    started = time.perf_counter()
    session.start()
    try:
        while session.shared.frame_index < steps:
            time.sleep(0.2)
    finally:
        session.stop()
    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f} s ({args.duration_seconds / elapsed:.1f}x real time). "
        f"Replay: {', '.join(session.saved_runs) or 'not saved'} in {args.replay_root}"
    )


def _ppo_agent(
    name: str, options: dict[str, str], track: str, episode: Any, lidar: Any = None
) -> Any:
    """A trained PPO checkpoint driving one car, in its own training settings."""

    import dataclasses
    import json

    import jax.numpy as jnp
    from evaluate_ppo_checkpoint import _checkpoint_file, _environment_config, _mapping

    from roboracer_sim import ResetConfig, make
    from roboracer_sim.replay.race import Agent
    from roboracer_sim.training import load_ppo_checkpoint
    from roboracer_sim.training.distributions import deterministic_tanh_action
    from roboracer_sim.training.networks import PPOActorCritic
    from roboracer_sim.training.ppo import normalize_observation

    if "checkpoint" not in options:
        raise SystemExit("ppo agents need checkpoint=PATH")
    checkpoint = _checkpoint_file(Path(options["checkpoint"]))
    metadata = json.loads(checkpoint.with_suffix(checkpoint.suffix + ".json").read_text())
    training = _mapping(metadata.get("config", {}), "config")
    environments = _mapping(metadata.get("environments", {}), "environments")
    raw = _mapping(
        environments.get("evaluation", metadata.get("environment", {})), "environment"
    )
    config = _environment_config(raw)
    # Its own observation, action, and reward settings, on this race's track.
    config = dataclasses.replace(
        config,
        backend="mjx",
        track=dataclasses.replace(config.track, track=track),
        reset=ResetConfig(mode="authored", authored_spawn_index=0),
        episode=episode,
        vehicle=dataclasses.replace(config.vehicle, spawn_xy_noise=0.0, spawn_yaw_noise=0.0),
    )
    if lidar is not None and lidar.enabled and not config.lidar.in_observation:
        # The race's lidar on this car too (its policy never saw one, so the
        # scan is recorded, not fed to it).
        config = dataclasses.replace(config, lidar=lidar)
    env = make(config)
    model = PPOActorCritic(
        action_size=env.action_size,
        hidden_sizes=tuple(int(w) for w in training.get("hidden_sizes", (128, 128))),
        separate_trunks=bool(training.get("separate_actor_critic", True)),
        initial_log_std=float(training.get("initial_log_std", -0.5)),
    )
    target = model.init(
        jax.random.PRNGKey(0), jnp.zeros((env.observation_size,), dtype=jnp.float32)
    )["params"]
    restored = load_ppo_checkpoint(checkpoint, target)

    @jax.jit
    def act(params: Any, observation: Any) -> Any:
        if restored.normalize_observations:
            observation = normalize_observation(
                observation,
                restored.observation_normalization,
                epsilon=restored.observation_normalization_epsilon,
                clip=restored.observation_clip,
            )
        mean, _, _ = model.apply({"params": params}, observation)
        return deterministic_tanh_action(mean)

    def policy(params: Any, observation: Any, _state: Any) -> Any:
        return act(params, observation)

    return Agent(name, env, policy, params=restored.params, kind="ppo")


if __name__ == "__main__":
    main()

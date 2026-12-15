"""Several cars in one physics world: they collide and keep their own race state."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")


@pytest.fixture(scope="module")
def world():
    from roboracer_sim import ActionConfig, EnvConfig, EpisodeConfig, TrackConfig, make
    from roboracer_sim.multi import MultiCarWorld

    env = make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track="flat_debug"),
            action=ActionConfig(mode="physical"),
            episode=EpisodeConfig(duration_seconds=3600, offroad_grace_seconds=3600),
        )
    )
    return MultiCarWorld([env, env])


def test_cars_start_apart_on_the_ground(world) -> None:
    world.reset()
    positions = [np.asarray(state.data.qpos)[:3] for state in world.states]
    assert np.linalg.norm(positions[0][:2] - positions[1][:2]) > 0.5
    for position in positions:
        track = world.envs[0].track_spec
        ground = float(np.asarray(track.sample_height(position[None, :2])).reshape(-1)[0])
        assert 0.0 < position[2] - ground < 0.08


def test_driving_into_another_car_is_a_physical_contact(world) -> None:
    world.reset()
    x, y, yaw = world.slots[0]
    world.place(1, x, y, yaw)
    world.place(0, x - math.cos(yaw), y - math.sin(yaw), yaw)
    contact = False
    for _ in range(120):
        results = world.step([np.array([0.0, 3.0], np.float32), np.zeros(2, np.float32)])
        contact |= results[0].car_contact and results[1].car_contact
    assert contact
    ahead = np.asarray(world.states[0].data.qpos)[:2]
    other = np.asarray(world.states[1].data.qpos)[:2]
    # Car 0 did not pass through car 1: it is still behind (or beside) it.
    assert np.dot(other - ahead, (math.cos(yaw), math.sin(yaw))) > 0.2
    # A bump is not a crash by default: both keep racing.
    assert not any(bool(np.asarray(state.done)) for state in world.states)


def test_race_frames_hold_every_car() -> None:
    from roboracer_sim.replay.race import race_frame

    frames = [
        {"position": np.array((i, 0, 0), np.float32), "speed": np.float32(i)} for i in range(3)
    ]
    frame = race_frame(frames)
    assert frame["position"].tolist() == [0, 0, 0]
    assert frame["agents_position"].shape == (3, 3)
    assert frame["agents_speed"].tolist() == [0, 1, 2]


def test_race_agent_specs() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from race import parse_agent

    assert parse_agent("pp") == ("pure_pursuit", {})
    assert parse_agent("pure_pursuit:speed=6,lane=-0.3") == (
        "pure_pursuit",
        {"speed": "6", "lane": "-0.3"},
    )
    assert parse_agent("python:my.module:make") == ("python", {"target": "my.module:make"})
    with pytest.raises(ValueError):
        parse_agent("rocket")


def test_grid_order_puts_a_car_at_the_back_in_its_own_lane(world) -> None:
    from roboracer_sim.multi import grid_slots

    env = world.envs[0]
    pole_first = grid_slots(env, 3, lanes=[0.0, 0.0, 0.0])
    back_first = grid_slots(env, 3, lanes=[0.0, 0.0, 0.0], order=[1, 2, 0])
    # Same lane, so one car per row: car 0 now takes the last row.
    assert back_first[1] == pole_first[0] and back_first[2] == pole_first[1]
    assert back_first[0] == pole_first[2]
    lanes = grid_slots(env, 2, lanes=[0.3, -0.3], order=[1, 0])
    default = grid_slots(env, 2, lanes=[0.3, -0.3])
    assert lanes == default  # side by side: the order changes nothing
    with pytest.raises(ValueError):
        grid_slots(env, 2, order=[0, 0])


def test_a_reset_at_a_grid_slot_is_reused_and_identical(world) -> None:
    world.reset()
    for _ in range(5):
        world.step([np.array([0.0, 2.0], np.float32), np.zeros(2, np.float32)])
    world.reset_car(0)  # back to a grid slot: its stored settle, not a new one
    qpos = np.asarray(world.states[0].data.qpos)
    used = [
        key
        for key, (_, state) in world._settled.items()
        if np.array_equal(np.asarray(state.data.qpos), qpos)
    ]
    assert used
    _, x, y, yaw = used[0]
    reset_at = world._compiled[id(world.envs[0])][3]
    _, fresh = reset_at(np.asarray((x, y), np.float32), np.float32(yaw))
    for name in ("qpos", "qvel"):
        np.testing.assert_array_equal(
            np.asarray(getattr(world.states[0].data, name)),
            np.asarray(getattr(fresh.data, name)),
        )


def test_live_race_frames_carry_only_the_followed_cars_scan() -> None:
    from roboracer_sim.replay.race import _live_view, race_frame

    frames = [
        {
            "position": np.array((i, 0, 0), np.float32),
            "lidar_scan": np.full(4, float(i), np.float32),
            "lidar_pose": np.array((i, 0, 0, 0), np.float32),
        }
        for i in range(3)
    ]
    view = _live_view(race_frame(frames), 2)
    assert "agents_lidar_scan" not in view and "agents_lidar_pose" not in view
    assert view["lidar_scan"].tolist() == [2.0] * 4
    assert view["lidar_pose"][0] == 2.0
    assert view["agents_position"].shape == (3, 3)  # every car still drawn


def test_single_car_step_matches_env_step_from_a_given_state() -> None:
    """Teleop's physics: a state handed to a one-car world (never reset or placed)."""

    from roboracer_sim import ActionConfig, EnvConfig, TrackConfig, make
    from roboracer_sim.host_transfer import host_jit
    from roboracer_sim.replay.teleop import _WorldStep

    env = make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track="flat_debug"),
            action=ActionConfig(mode="physical"),
        )
    )
    observation, state = host_jit(env.reset)(jax.random.PRNGKey(0))
    step = _WorldStep(env)
    action = np.array((0.1, 2.0), np.float32)
    expected = state
    for index in range(25):
        observation, state, _reward, done, _info = step(index, state, action)
        _, expected, *_ = jax.jit(env.step)(jax.random.PRNGKey(0), expected, action)
    assert not bool(done)
    gap = np.linalg.norm(np.asarray(state.data.qpos[:3]) - np.asarray(expected.data.qpos[:3]))
    assert gap < 0.02
    # A placement mid-run: the next step starts from the placed state.
    observation, placed = host_jit(env.reset_at)(np.zeros(2, np.float32), np.float32(0.0))
    _, after, *_ = step(0, placed, np.zeros(2, np.float32))
    assert np.linalg.norm(np.asarray(after.data.qpos[:2])) < 0.05


def test_chassis_scraping_level_ground_is_not_a_strike(world) -> None:
    """At speed the chassis box scrapes the ground over crests; that is not a crash."""

    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    world.reset()
    env = world.envs[0]
    state = world.states[0]
    qpos = np.asarray(state.data.qpos).copy()
    qpos[2] -= 0.031  # press the upright car down: its chassis box scrapes the ground
    state = state.replace(data=state.data.replace(qpos=jnp.asarray(qpos)))
    world.states[0] = state
    world._write_car(0, state)
    mujoco.mj_kinematics(world.model, world.data)
    mujoco.mj_collision(world.model, world.data)
    chassis = world._strike_rules[0][0]
    contact = world.data.contact[: world.data.ncon]
    scraping = (contact.dist < 0) & ((contact.geom1 == chassis) | (contact.geom2 == chassis))
    assert scraping.any()
    assert not world._terrain_strikes()[0]
    # MJX applies the same rule.
    data = jax.tree.map(jnp.asarray, state.data)
    assert not bool(env._collision(mjx.forward(env.model, data)))

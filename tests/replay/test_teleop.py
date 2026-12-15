"""Live keyboard teleop: key shaping, frame JSON, and the WebSocket protocol."""

from __future__ import annotations

import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roboracer_sim.replay.teleop import TeleopDriver, _Shared, frame_json


def _driver(**overrides: float) -> TeleopDriver:
    settings = dict(steering_limit=0.38, maximum_speed=5.0, minimum_speed=-2.0, timestep=0.02)
    settings.update(overrides)
    return TeleopDriver(**settings)


def _hold(
    driver: TeleopDriver, seconds: float, speed: float | None = None, **keys: bool
) -> np.ndarray:
    """Hold ``keys``; the car's speed is ``speed``, or follows the target if None."""

    action = np.zeros(2, dtype=np.float32)
    for _ in range(round(seconds / driver.timestep)):
        actual = driver.target_speed if speed is None else speed
        action = driver.update(keys, actual)
    return action


def test_throttle_ramps_to_the_top_speed_and_coasts_back() -> None:
    driver = _driver()
    assert _hold(driver, 1.0, forward=True)[1] == pytest.approx(3.0, abs=0.05)
    assert _hold(driver, 2.0, forward=True)[1] == pytest.approx(5.0)
    assert _hold(driver, 1.0)[1] == pytest.approx(2.5, abs=0.05)  # coasting
    assert _hold(driver, 0.5, brake=True)[1] == pytest.approx(0.0)


def test_throttle_does_not_wind_up_when_the_car_cannot_follow() -> None:
    driver = _driver()
    # Pinned against a wall for 3 s: the target stays just ahead of the car.
    assert _hold(driver, 3.0, speed=0.0, forward=True)[1] <= 1.0 + 3.0 * 0.02 + 1e-6
    # Letting go stops pushing at once instead of coasting down from 5 m/s.
    assert _hold(driver, 0.02, speed=0.0)[1] == pytest.approx(0.0)
    # Braking from speed is never held back by the lead limit.
    _hold(driver, 2.0, forward=True)
    target = float(_hold(driver, 0.1, speed=3.0, brake=True)[1])
    assert target == pytest.approx(3.0 + 1.0 - 12.0 * 0.1, abs=1e-3)  # from the cap, at 12 m/s²


def test_reverse_brakes_first_then_backs_up_to_its_limit() -> None:
    driver = _driver()
    _hold(driver, 1.0, forward=True)
    assert _hold(driver, 0.5, reverse=True)[1] == pytest.approx(0.0, abs=0.05)
    assert _hold(driver, 3.0, reverse=True)[1] == pytest.approx(-2.0)


def test_steering_moves_at_a_rate_and_recentres() -> None:
    driver = _driver()
    assert _hold(driver, 0.1, left=True)[0] == pytest.approx(0.25, abs=1e-3)
    assert _hold(driver, 1.0, left=True)[0] == pytest.approx(0.38)
    # Counter-steering swings back through centre quickly.
    # (0.38 rad back to centre at 6.5 rad/s, then on at 2.5 rad/s)
    assert _hold(driver, 0.12, right=True)[0] == pytest.approx(-0.155, abs=0.01)
    assert _hold(driver, 1.0, right=True)[0] == pytest.approx(-0.38)
    assert _hold(driver, 0.2)[0] == pytest.approx(0.0, abs=1e-6)
    assert _hold(driver, 1.0, left=True, right=True)[0] == pytest.approx(0.0)


def test_steering_assist_limits_cornering_at_speed() -> None:
    driver = _driver(wheelbase=0.3302, lateral_limit=8.0)
    assert driver.steering_bound(0.5) == pytest.approx(0.38)
    steering = _hold(driver, 1.0, speed=5.0, left=True)[0]
    lateral = 5.0**2 * math.tan(steering) / 0.3302
    assert lateral == pytest.approx(8.0, rel=1e-4)
    assert _hold(_driver(), 1.0, speed=5.0, left=True)[0] == pytest.approx(0.38)


def test_top_speed_and_steering_sensitivity_tune_within_their_ranges() -> None:
    driver = _driver(speed_ceiling=10.0)
    driver.tune(speed_limit=8.0)
    assert _hold(driver, 4.0, forward=True)[1] == pytest.approx(8.0)
    driver.tune(speed_limit=3.0)  # lowering the limit caps the target at once
    assert driver.update({"forward": True}, 8.0)[1] == pytest.approx(3.0)
    driver.tune(speed_limit=50.0, sensitivity=9.0)
    assert driver.limits() == {"speed_limit": 10.0, "speed_ceiling": 10.0, "sensitivity": 2.0}
    driver.tune(speed_limit=0.0, sensitivity=0.0)
    assert driver.limits() == {"speed_limit": 0.5, "speed_ceiling": 10.0, "sensitivity": 0.25}
    driver.tune(speed_limit=float("nan"), sensitivity="x")  # ignored
    assert driver.limits()["speed_limit"] == 0.5
    # Sensitivity scales how fast a held key turns the wheels (2.5 rad/s at 1x).
    for sensitivity, expected in ((0.5, 0.025), (1.0, 0.05), (2.0, 0.1)):
        steer = _driver()
        steer.tune(sensitivity=sensitivity)
        assert _hold(steer, 0.02, left=True)[0] == pytest.approx(expected, abs=1e-6)
    # Without a ceiling the limit can only come down from the starting top speed.
    plain = _driver()
    plain.tune(speed_limit=9.0)
    assert plain.maximum_speed == 5.0


def test_frame_json_converts_numpy_values_and_drops_non_finite() -> None:
    frame = {
        "speed": np.float32(1.5),
        "position": np.asarray((1.0, 2.0, 3.0)),
        "collision": np.bool_(True),
        "best_lap_time": np.float32(np.nan),
        "flags": np.asarray((True, False)),
    }
    assert frame_json(frame) == {
        "speed": 1.5,
        "position": [1.0, 2.0, 3.0],
        "collision": True,
        "best_lap_time": None,
        "flags": [True, False],
    }


def _wait_for(condition, seconds: float = 2.0) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_live_socket_streams_every_frame_and_applies_keys(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.teleop import create_live_app

    shared = _Shared(frame_index=7)
    shared.frames.extend([(6, 0, {"speed": 1.0}), (7, 0, {"speed": 1.25})])
    session = SimpleNamespace(
        _live_root=tmp_path,
        live_run_id="run-live",
        track=SimpleNamespace(track_id="flat_debug"),
        timestep=0.02,
        driver=_driver(speed_ceiling=10.0),
        replay_root=tmp_path / "runs",
        path_root=tmp_path / "paths",
        shared=shared,
        mode="teleop",
        policy_name="keyboard teleop",
    )
    client = TestClient(create_live_app(session))
    info = client.get("/api/live").json()
    assert info["run_id"] == "run-live" and info["recording"] is False
    assert info["mode"] == "teleop" and info["rate"] == 1.0 and info["paused"] is False
    assert info["limits"] == {"speed_limit": 5.0, "speed_ceiling": 10.0, "sensitivity": 1.0}

    with client.websocket_connect("/api/live/drive") as socket:
        first, second = socket.receive_json(), socket.receive_json()
        assert [first["index"], second["index"]] == [6, 7]  # none skipped, in order
        assert second["frame"] == {"speed": 1.25} and second["segment"] == 0
        assert second["session"] == "run-live"  # a tab from an older run reloads
        assert second["recording"] is False and second["waypoints"] is False
        socket.send_json({"keys": {"forward": True, "left": True}, "restart": True})
        socket.send_json({"command": "waypoints_start"})
        socket.send_json({"command": "format_disk"})  # unknown commands are ignored
        socket.send_json({"place": {"x": "nan", "y": 1, "yaw": 0}})  # ignored
        socket.send_json({"place": {"x": 1.5, "y": -2.25, "yaw": 0.5}})
        socket.send_json({"rate": -3})  # ignored
        socket.send_json({"rate": "max", "pause": True})
        socket.send_json({"tune": {"speed_limit": 7.5, "sensitivity": 1.5, "seq": 4}})
        socket.send_json({"tune": {"speed_limit": "fast", "sensitivity": None}})  # ignored
        assert _wait_for(lambda: session.driver.maximum_speed == 7.5)
        assert session.driver.steering_sensitivity == 1.5
        assert _wait_for(lambda: shared.commands == ["waypoints_start"])
        assert _wait_for(lambda: shared.place == (1.5, -2.25, 0.5))
        assert _wait_for(lambda: shared.paused and math.isinf(shared.rate))
        with shared.lock:
            assert shared.keys["forward"] and shared.keys["left"] and not shared.keys["brake"]
            assert shared.restart
            shared.event_count += 1
            saved = {"event": "waypoints_saved", "waypoints": 12}
            shared.events.append((shared.event_count, saved))
            shared.waypoints = True
            shared.frames.append((8, 1, {"speed": 0.0}))
        assert socket.receive_json() == {"event": "waypoints_saved", "waypoints": 12}
        message = socket.receive_json()
        assert message["index"] == 8 and message["segment"] == 1 and message["waypoints"]
        assert message["rate"] == "max" and message["paused"] is True
        tuned = {"speed_limit": 7.5, "speed_ceiling": 10.0, "sensitivity": 1.5}
        assert message["limits"] == tuned and message["tune_ack"] == 4
    # Closing the page releases every key.
    with shared.lock:
        assert not any(shared.keys.values())


def test_waypoints_follow_travelled_distance_and_save_as_a_path(tmp_path: Path) -> None:
    from roboracer_sim.replay.paths import list_paths, load_path
    from roboracer_sim.replay.teleop import WaypointRecorder

    recorder = WaypointRecorder(spacing=0.15)
    for step in range(101):  # 1 m along x at 0.01 m per step, then standing still
        recorder.add((0.01 * step, 0.0, 0.05), speed=0.5 * step / 100, elapsed=0.02 * step)
    for _ in range(50):
        recorder.add((1.0, 0.0, 0.05), speed=0.0, elapsed=3.0)
    assert len(recorder.rows) == 7  # 0, 0.15, ..., 0.90 m; standing adds nothing
    assert recorder.length == pytest.approx(0.9, abs=0.011)  # within one 1 cm step

    summary = recorder.save(tmp_path, "flat_debug", name="My Lap")
    assert summary["name"] == "my_lap" and summary["waypoints"] == 7
    csv = Path(summary["file"])
    assert csv == tmp_path / "flat_debug" / "my_lap.csv"
    table = np.loadtxt(csv, delimiter=",", comments="#", ndmin=2)
    assert table.shape == (7, 5)  # x, y, z, speed, time
    assert table[1, 0] == pytest.approx(0.15, abs=0.011)
    assert table[1, 3] == pytest.approx(0.5 * table[1, 0], abs=1e-3)  # speed at that point
    # The viewer's saved-path helpers (and so `--path my_lap`) read it as is.
    assert load_path(tmp_path, "flat_debug", "my_lap")[1] == pytest.approx(list(table[1, :3]))
    assert list_paths(tmp_path, "flat_debug")[0]["name"] == "my_lap"

    with pytest.raises(ValueError, match="half a metre"):
        WaypointRecorder().save(tmp_path, "flat_debug")


def test_repository_asset_tracks_resolve_by_name() -> None:
    from roboracer_sim.replay.teleop import resolve_track

    assert resolve_track("flat_debug") == "flat_debug"
    assert Path(resolve_track("red_bull_ring")).name == "red_bull_ring"
    with pytest.raises(KeyError):
        resolve_track("no_such_track")


def test_session_reports_saved_waypoints_to_the_page(tmp_path: Path) -> None:
    from roboracer_sim.replay.teleop import TeleopSession, WaypointRecorder

    session = TeleopSession.__new__(TeleopSession)
    session.shared = _Shared()
    session.path_root = tmp_path
    session.track = SimpleNamespace(track_id="flat_debug")
    session.saved_paths = []
    session._writer = None
    session._waypoints = WaypointRecorder()
    for step in range(10):
        session._waypoints.add((0.2 * step, 0.0, 0.0), speed=1.0, elapsed=0.1 * step)

    session._finish_waypoints("stopped")

    ((_, event),) = session.shared.events
    assert event["event"] == "waypoints_saved" and event["waypoints"] == 10
    assert Path(event["file"]).is_file() and session.saved_paths == [event["file"]]
    assert session.shared.waypoints is False


def test_reset_at_places_the_car_on_the_ground_where_asked() -> None:
    jax = pytest.importorskip("jax")

    from roboracer_sim import ActionConfig, EnvConfig, TrackConfig, make

    env = make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track="flat_debug"),
            action=ActionConfig(mode="physical"),
        )
    )
    reference = np.asarray(env.track_spec.reference_line.points)
    xy = reference[len(reference) // 3, :2].astype(np.float32)
    _, state = jax.jit(env.reset_at)(xy, np.float32(1.0))
    qpos = np.asarray(state.data.qpos)
    assert np.allclose(qpos[:2], xy, atol=0.02)
    w, _, _, z = qpos[3:7]
    assert 2 * math.atan2(z, w) == pytest.approx(1.0, abs=0.02)  # heading
    ground = float(np.asarray(env.track_spec.sample_height(xy[None])).reshape(-1)[0])
    assert 0.0 < qpos[2] - ground < 0.08  # resting on its tires
    assert int(state.step) == 0 and not bool(state.done)


def test_back_on_the_throttle_never_brakes_first() -> None:
    driver = _driver()
    _hold(driver, 1.0, forward=True)
    _hold(driver, 0.3, speed=2.5)  # off the throttle, still rolling at 2.5 m/s
    assert driver.update({"forward": True}, 2.5)[1] >= 2.5


def test_live_play_rates_accept_factors_and_max() -> None:
    from roboracer_sim.replay.teleop import parse_rate

    assert parse_rate("4") == 4.0 and parse_rate(0.25) == 0.25
    assert math.isinf(parse_rate("max")) and math.isinf(parse_rate(math.inf))
    for bad in (0, -1, "nan", 5000, "fast"):
        with pytest.raises((ValueError, TypeError)):
            parse_rate(bad)


def test_placing_on_banking_keeps_the_requested_heading() -> None:
    jax = pytest.importorskip("jax")

    from roboracer_sim import ActionConfig, EnvConfig, TrackConfig, make
    from roboracer_sim.replay.teleop import resolve_track

    env = make(
        EnvConfig(
            backend="mjx",
            track=TrackConfig(track=resolve_track("bristol_motor_speedway")),
            action=ActionConfig(mode="physical"),
        )
    )
    reference = env.track_spec.reference_line
    k = len(reference.points) // 4  # mid-turn, about 26 degrees of bank
    xy = np.asarray(reference.points)[k, :2].astype(np.float32)
    yaw = math.atan2(reference.tangents[k][1], reference.tangents[k][0]) + math.radians(30)
    _, state = jax.jit(env.reset_at)(xy, np.float32(yaw))
    w, x, y, z = np.asarray(state.data.qpos)[3:7]
    heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    assert math.remainder(heading - yaw, 2 * math.pi) == pytest.approx(
        0.0, abs=math.radians(0.5)
    )


def test_a_second_tab_neither_cancels_keys_nor_steals_notices(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from roboracer_sim.replay.teleop import create_live_app

    shared = _Shared(frame_index=1)
    shared.frames.append((1, 0, {"speed": 0.0}))
    session = SimpleNamespace(
        _live_root=tmp_path,
        live_run_id="run-live",
        track=SimpleNamespace(track_id="flat_debug"),
        timestep=0.02,
        driver=_driver(speed_ceiling=10.0),
        replay_root=tmp_path / "runs",
        path_root=tmp_path / "paths",
        shared=shared,
        mode="teleop",
        policy_name="keyboard teleop",
    )
    client = TestClient(create_live_app(session))
    with (
        client.websocket_connect("/api/live/drive") as driving,
        client.websocket_connect("/api/live/drive") as idle,
    ):
        driving.receive_json()
        idle.receive_json()
        driving.send_json({"keys": {"forward": True}})
        assert _wait_for(lambda: shared.keys["forward"])
        # The idle tab's heartbeat (no keys held) leaves the throttle down.
        for _ in range(3):
            idle.send_json({"keys": {}})
        idle.send_json({"pause": False})
        assert _wait_for(lambda: shared.paused is False and len(shared.tab_keys) == 2)
        with shared.lock:
            assert shared.keys["forward"]
            shared.event_count += 1
            shared.events.append((shared.event_count, {"event": "record_saved"}))
        # Each tab gets the notice, not only the first to ask.
        assert driving.receive_json() == {"event": "record_saved"}
        assert idle.receive_json() == {"event": "record_saved"}
    with shared.lock:
        assert not any(shared.keys.values()) and not shared.tab_keys


def test_live_policy_session_makes_new_props_solid(tmp_path: Path) -> None:
    """Live pure pursuit (a policy with its own env) rebuilds with newly saved props."""

    pytest.importorskip("fastapi")
    import jax.numpy as jnp
    from fastapi.testclient import TestClient

    from roboracer_sim import (
        ActionConfig,
        EnvConfig,
        ObservationConfig,
        ResetConfig,
        TrackConfig,
        make,
    )
    from roboracer_sim.props import save_placements
    from roboracer_sim.replay.teleop import TeleopSession, create_live_app
    from roboracer_sim.tracks import load_track

    env = make(
        EnvConfig(
            track=TrackConfig(track="flat_debug"),
            reset=ResetConfig(mode="authored", authored_spawn_index=0),
            observation=ObservationConfig(mode="state"),
            action=ActionConfig(mode="physical"),
        )
    )
    session = TeleopSession(
        env=env,
        policy=lambda params, observation, state: jnp.zeros(2, jnp.float32),
        policy_name="test policy",
        replay_root=tmp_path / "runs",
        path_root=tmp_path / "paths",
        depth=False,
    )
    session.prepare()
    assert not session.track.props
    client = TestClient(create_live_app(session, allow_edits=True))
    assert client.get("/api/props/catalog").json()["live_apply"] is True

    x, y = load_track("flat_debug", props=False).spawns[0].position[:2]
    save_placements("flat_debug", [{"type": "cone", "x": float(x) + 2.0, "y": float(y)}])
    reply = client.post("/api/tracks/flat_debug/props/apply").json()
    assert reply["status"] == "rebuilding"
    # The physics thread builds the new physics in the background and keeps
    # stepping the old one meanwhile (it used to stop for the whole rebuild).
    run = session.live_run_id
    session.start()
    stepped_while_building = False
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            events = [event["event"] for _, event in session.shared.events]
            if "props_applied" in events:
                break
            if getattr(session, "_rebuild", None) is not None and not stepped_while_building:
                before = session.shared.frame_index
                time.sleep(0.3)
                building = getattr(session, "_rebuild", None) is not None
                stepped_while_building = building and session.shared.frame_index > before
            time.sleep(0.05)
    finally:
        session.stop()
    events = [event["event"] for _, event in session.shared.events]
    assert events.index("props_rebuilding") < events.index("props_applied"), events
    assert stepped_while_building
    # The car carried on where it was: no restart, the page keeps its run.
    applied = next(e for _, e in session.shared.events if e["event"] == "props_applied")
    assert applied["restarted"] is False
    assert session.live_run_id == run and session.shared.segment == 0
    assert len(session.track.props) == 1
    model = session.env.model_mujoco
    names = [model.geom(i).name for i in range(model.ngeom)]
    assert any(name.startswith("prop_") for name in names)
    save_placements("flat_debug", [])

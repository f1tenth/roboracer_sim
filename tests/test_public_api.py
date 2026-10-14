from __future__ import annotations

import math
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest

import roboracer_sim as rs
from roboracer_sim.tracks.generate import export_bundle

PUBLIC_CONFIGS = (
    "EnvConfig",
    "VehicleConfig",
    "TrackConfig",
    "ObservationConfig",
    "ActionConfig",
    "RewardConfig",
    "EpisodeConfig",
    "ResetConfig",
    "ReplayConfig",
    "WarpExecutionConfig",
)


def test_documented_public_symbols_are_exported() -> None:
    for name in (
        *PUBLIC_CONFIGS,
        "ResetMode",
        "WarpGraphMode",
        "make",
        "list_tracks",
        "load_track",
        "TrackSpec",
    ):
        assert name in rs.__all__
        assert getattr(rs, name) is not None


def test_default_config_is_a_120_second_50_hz_state_session() -> None:
    config = rs.EnvConfig()

    assert config.resolved_backend == "mjx"
    assert config.observation.mode == "state"
    assert config.vehicle.physics_timestep == pytest.approx(0.002)
    assert config.vehicle.control_decimation == 10
    assert config.vehicle.control_timestep == pytest.approx(0.02)
    assert config.episode.duration_seconds == pytest.approx(120.0)
    assert config.max_steps == 6_000
    assert config.reset == rs.ResetConfig()
    assert config.warp_execution == rs.WarpExecutionConfig()


def test_warp_execution_config_defaults_and_custom_values() -> None:
    default = rs.WarpExecutionConfig()
    custom = rs.WarpExecutionConfig(
        graph_mode="warp_staged_ex",
        contact_capacity_per_world=256,
        ccd_contact_capacity_per_world=192,
        constraint_capacity_per_world=1024,
        minimum_collision_heightfield_spacing=0.12,
    )

    assert default.graph_mode == "warp"
    assert default.contact_capacity_per_world == 128
    assert default.ccd_contact_capacity_per_world == 128
    assert default.constraint_capacity_per_world == 768
    assert default.minimum_collision_heightfield_spacing == pytest.approx(0.08)
    assert custom.graph_mode == "warp_staged_ex"
    assert custom.contact_capacity_per_world == 256
    assert custom.ccd_contact_capacity_per_world == 192
    assert custom.constraint_capacity_per_world == 1024
    assert custom.minimum_collision_heightfield_spacing == pytest.approx(0.12)
    assert rs.EnvConfig(warp_execution=custom).warp_execution is custom


@pytest.mark.parametrize(
    "construct",
    (
        lambda: rs.WarpExecutionConfig(graph_mode="jax"),
        lambda: rs.WarpExecutionConfig(contact_capacity_per_world=0),
        lambda: rs.WarpExecutionConfig(contact_capacity_per_world=True),
        lambda: rs.WarpExecutionConfig(ccd_contact_capacity_per_world=-1),
        lambda: rs.WarpExecutionConfig(ccd_contact_capacity_per_world=1.5),
        lambda: rs.WarpExecutionConfig(constraint_capacity_per_world=0),
        lambda: rs.WarpExecutionConfig(minimum_collision_heightfield_spacing=-0.01),
        lambda: rs.WarpExecutionConfig(minimum_collision_heightfield_spacing=float("nan")),
        lambda: rs.WarpExecutionConfig(minimum_collision_heightfield_spacing=True),
        lambda: rs.WarpExecutionConfig(
            contact_capacity_per_world=127,
            ccd_contact_capacity_per_world=128,
        ),
    ),
)
def test_warp_execution_config_rejects_invalid_values(construct) -> None:
    with pytest.raises(ValueError):
        construct()


def test_warp_execution_config_is_frozen() -> None:
    config = rs.WarpExecutionConfig()
    with pytest.raises(FrozenInstanceError):
        config.graph_mode = "warp_staged"


def test_reset_config_defaults_and_valid_wrapping_reference_interval() -> None:
    default = rs.ResetConfig()
    wrapped = rs.ResetConfig(
        mode="road_randomized",
        reference_fraction_start=0.8,
        reference_fraction_span=0.4,
        lateral_offset_fraction_range=[-0.2, 0.3],
        heading_error_range=[-0.1, 0.15],
    )

    assert default.mode == "authored"
    assert default.authored_spawn_index is None
    assert default.defer_task_until_start is False
    assert default.road_heading_mode == "forward"
    assert default.reference_fraction_start == 0.0
    assert default.reference_fraction_span == 1.0
    assert default.lateral_offset_fraction_range == (-0.35, 0.35)
    assert default.heading_error_range == (-0.20, 0.20)
    assert default.corridor_edge_margin == 0.05
    assert default.contact_margin == 0.005
    assert wrapped.lateral_offset_fraction_range == (-0.2, 0.3)
    assert wrapped.heading_error_range == (-0.1, 0.15)

    bidirectional = rs.ResetConfig(
        mode="road_randomized",
        road_heading_mode="bidirectional",
    )
    assert bidirectional.road_heading_mode == "bidirectional"


@pytest.mark.parametrize(
    "construct",
    (
        lambda: rs.ResetConfig(mode="unknown"),
        lambda: rs.ResetConfig(authored_spawn_index=-1),
        lambda: rs.ResetConfig(authored_spawn_index=True),
        lambda: rs.ResetConfig(mode="road_randomized", authored_spawn_index=0),
        lambda: rs.ResetConfig(defer_task_until_start=1),
        lambda: rs.ResetConfig(mode="road_randomized", defer_task_until_start=True),
        lambda: rs.ResetConfig(road_heading_mode="sideways"),
        lambda: rs.ResetConfig(road_heading_mode="bidirectional"),
        lambda: rs.ResetConfig(reference_fraction_start=-0.01),
        lambda: rs.ResetConfig(reference_fraction_start=1.0),
        lambda: rs.ResetConfig(reference_fraction_start=math.nan),
        lambda: rs.ResetConfig(reference_fraction_start="zero"),
        lambda: rs.ResetConfig(reference_fraction_span=0.0),
        lambda: rs.ResetConfig(reference_fraction_span=1.01),
        lambda: rs.ResetConfig(reference_fraction_span=math.inf),
        lambda: rs.ResetConfig(lateral_offset_fraction_range=(-1.01, 0.0)),
        lambda: rs.ResetConfig(lateral_offset_fraction_range=(0.2, -0.2)),
        lambda: rs.ResetConfig(lateral_offset_fraction_range=(0.0,)),
        lambda: rs.ResetConfig(heading_error_range=(-0.5 * math.pi, 0.0)),
        lambda: rs.ResetConfig(heading_error_range=(0.0, 0.5 * math.pi)),
        lambda: rs.ResetConfig(heading_error_range=(-0.5 * math.pi - 0.01, 0.0)),
        lambda: rs.ResetConfig(heading_error_range=(0.2, -0.2)),
        lambda: rs.ResetConfig(corridor_edge_margin=-0.01),
        lambda: rs.ResetConfig(contact_margin=math.nan),
        lambda: rs.ResetConfig(contact_margin=True),
        lambda: rs.ResetConfig(contact_margin="small"),
    ),
)
def test_reset_config_rejects_ambiguous_or_unsafe_values(construct) -> None:
    with pytest.raises(ValueError):
        construct()


@pytest.mark.parametrize("value", (math.nan, math.inf, -math.inf))
def test_configs_reject_non_finite_numeric_values(value: float) -> None:
    constructors = (
        lambda: rs.VehicleConfig(physics_timestep=value),
        lambda: rs.VehicleConfig(minimum_target_speed=value),
        lambda: rs.ObservationConfig(lookahead_distances=(0.5, value)),
        lambda: rs.RewardConfig(progress=value),
        lambda: rs.EpisodeConfig(duration_seconds=value),
    )

    for construct in constructors:
        with pytest.raises(ValueError, match="finite"):
            construct()


@pytest.mark.parametrize("value", (1.5, True))
def test_shape_and_loop_configuration_requires_non_bool_integers(value: object) -> None:
    constructors = (
        lambda: rs.VehicleConfig(control_decimation=value),
        lambda: rs.VehicleConfig(settling_steps=value),
        lambda: rs.TrackConfig(projection_window=value),
        lambda: rs.ObservationConfig(width=value),
        lambda: rs.ObservationConfig(height=value),
        lambda: rs.ReplayConfig(chunk_size=value),
        lambda: rs.EnvConfig(warp_batch_size=value),
        lambda: rs.WarpExecutionConfig(contact_capacity_per_world=value),
        lambda: rs.WarpExecutionConfig(ccd_contact_capacity_per_world=value),
        lambda: rs.WarpExecutionConfig(constraint_capacity_per_world=value),
    )

    for construct in constructors:
        with pytest.raises(ValueError, match="integer"):
            construct()


@pytest.mark.parametrize("duration_seconds", (0.0001, 0.02, 0.0201, 0.0401))
def test_max_steps_is_at_least_one_and_uses_ceiling(duration_seconds: float) -> None:
    config = rs.EnvConfig(episode=rs.EpisodeConfig(duration_seconds=duration_seconds))

    assert config.max_steps == max(
        1,
        math.ceil(duration_seconds / config.vehicle.control_timestep),
    )


def test_configs_are_frozen_and_validate_backend_observation_pairing() -> None:
    config = rs.EnvConfig()
    with pytest.raises(FrozenInstanceError):
        config.backend = "warp"

    with pytest.raises(ValueError, match="image observations require"):
        rs.EnvConfig(backend="mjx", observation=rs.ObservationConfig(mode="rgb"))
    with pytest.raises(ValueError, match="state observations use"):
        rs.EnvConfig(backend="warp")


def test_large_positive_shaping_does_not_force_large_terminal_impulses() -> None:
    config = rs.RewardConfig(
        progress=1_000.0,
        lateral_error_improvement=1_000.0,
        heading_error_improvement=1_000.0,
        checkpoint_progress=1_000.0,
        lap_arming=1_000.0,
        lap_completion=1_000.0,
        lap_time=1_000.0,
        collision=0.5,
        rollover=0.5,
        offroad_termination=0.5,
        unrecoverable=0.5,
    )

    assert config.collision == 0.5


def test_lap_time_focused_reward_preset_prioritizes_safe_completed_laps() -> None:
    default = rs.RewardConfig()
    focused = rs.RewardConfig.lap_time_focused()

    assert focused.progress == 5.0
    assert focused.cross_track < default.cross_track
    assert focused.heading < default.heading
    assert focused.lateral_error_improvement < default.lateral_error_improvement
    assert focused.heading_error_improvement < default.heading_error_improvement
    assert focused.speed_tracking == 0.0
    assert focused.lap_completion == 10.0
    assert focused.lap_time == 40.0
    assert focused.lap_time_mode == "reference_ratio"
    assert focused.offroad == 2.0
    assert focused.offroad_termination == 100.0
    assert focused.collision == 100.0
    assert focused.rollover == 100.0
    assert focused.unrecoverable == 100.0


@pytest.mark.parametrize(
    "name",
    ("collision", "rollover", "offroad_termination", "unrecoverable"),
)
@pytest.mark.parametrize("value", (0.0, -1.0, math.nan, math.inf))
def test_terminal_safety_penalties_must_be_strictly_positive(
    name: str,
    value: float,
) -> None:
    with pytest.raises(ValueError, match=name):
        rs.RewardConfig(**{name: value})


def test_reward_config_rejects_unknown_lap_time_mode() -> None:
    with pytest.raises(ValueError, match="lap_time_mode"):
        rs.RewardConfig(lap_time_mode="fastest")


@pytest.mark.parametrize("value", (0.0, -1.0, math.nan, math.inf))
def test_cross_track_cost_clip_must_be_finite_and_positive(value: float) -> None:
    with pytest.raises(ValueError, match="cross_track_cost_clip|reward weight"):
        rs.RewardConfig(cross_track_cost_clip=value)


def test_factory_selects_backend_without_initializing_optional_runtime(monkeypatch) -> None:
    import roboracer_sim.envs.mjx as mjx_module
    import roboracer_sim.envs.warp as warp_module

    created: list[tuple[str, rs.EnvConfig]] = []

    def mjx_constructor(config):
        created.append(("mjx", config))
        return "mjx-environment"

    def warp_constructor(config):
        created.append(("warp", config))
        return "warp-environment"

    monkeypatch.setattr(mjx_module, "MjxRacingEnv", mjx_constructor)
    monkeypatch.setattr(warp_module, "WarpVisionBatchEnv", warp_constructor)

    state_config = rs.EnvConfig()
    vision_config = rs.EnvConfig(observation=rs.ObservationConfig(mode="rgbd"))
    assert rs.make(state_config) == "mjx-environment"
    assert rs.make(vision_config) == "warp-environment"
    assert created == [("mjx", state_config), ("warp", vision_config)]
    with pytest.raises(TypeError, match="EnvConfig"):
        rs.make("flat_debug")


def test_track_selection_accepts_registry_ids_and_programmatic_specs() -> None:
    assert rs.list_tracks()[:4] == (
        "flat_debug",
        "repaired_terrain",
        "offroad_3d",
        "rock_garden",
    )
    track = rs.load_track("offroad_3d")
    config = rs.EnvConfig(track=rs.TrackConfig(track=track))

    assert isinstance(track, rs.TrackSpec)
    assert config.track.track is track


def test_factory_resolves_external_and_programmatic_track_sources(
    tmp_path: Path, monkeypatch
) -> None:
    import roboracer_sim.envs.mjx as mjx_module

    bundle = export_bundle("flat_debug", tmp_path / "portable")
    programmatic = rs.load_track("offroad_3d")

    def resolving_constructor(config):
        return rs.load_track(config.track.track)

    monkeypatch.setattr(mjx_module, "MjxRacingEnv", resolving_constructor)
    external_result = rs.make(rs.EnvConfig(track=rs.TrackConfig(track=bundle)))
    programmatic_result = rs.make(rs.EnvConfig(track=rs.TrackConfig(track=programmatic)))

    assert external_result.source_path == (bundle / "manifest.toml").resolve()
    assert programmatic_result is programmatic


def test_track_spec_requires_an_off_track_surface() -> None:
    track = rs.load_track("flat_debug")
    all_drivable = tuple(replace(surface, off_track=False) for surface in track.surfaces)

    with pytest.raises(ValueError, match="at least one surface must be marked off_track"):
        replace(track, surfaces=all_drivable)


def test_track_spec_requires_a_checkpoint_to_prevent_gate_oscillation_laps() -> None:
    track = rs.load_track("flat_debug")

    with pytest.raises(ValueError, match="at least one ordered checkpoint"):
        replace(track, checkpoints=())


def test_gate_spec_rejects_a_vertical_normal() -> None:
    track = rs.load_track("flat_debug")

    with pytest.raises(ValueError, match="horizontal racing direction"):
        replace(track.start_gate, normal=(0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    ("changes", "match"),
    (
        ({"center": (math.nan, 0.0, 0.0)}, "finite"),
        ({"normal": (math.inf, 0.0, 0.0)}, "finite"),
        ({"half_width": math.nan}, "finite and positive"),
        ({"half_height": math.inf}, "finite and positive"),
        ({"reference_fraction": math.nan}, "reference_fraction"),
    ),
)
def test_gate_spec_rejects_non_finite_geometry(changes: dict[str, object], match: str) -> None:
    gate = rs.load_track("flat_debug").start_gate

    with pytest.raises(ValueError, match=match):
        replace(gate, **changes)


def test_track_spec_rejects_spawn_below_terrain() -> None:
    track = rs.load_track("flat_debug")
    spawn = track.spawns[0]
    terrain_height = float(track.sample_height(spawn.position[:2]))
    invalid = replace(
        spawn,
        position=(spawn.position[0], spawn.position[1], terrain_height - 0.01),
    )

    with pytest.raises(ValueError, match="above its terrain"):
        replace(track, spawns=(invalid,))


def test_track_spec_rejects_spawn_on_off_track_surface() -> None:
    track = rs.load_track("flat_debug")
    off_track_ids = {surface.id for surface in track.surfaces if surface.off_track}
    row, column = next(
        tuple(index)
        for index in np.argwhere(np.isin(track.surface_labels, tuple(off_track_ids)))
    )
    xy = track.grid_to_world((row, column))
    terrain_height = float(track.sample_height(xy))
    invalid = replace(
        track.spawns[0],
        position=(float(xy[0]), float(xy[1]), terrain_height + 0.12),
    )

    with pytest.raises(ValueError, match="off-track surface"):
        replace(track, spawns=(invalid,))


def test_track_spec_rejects_rolled_over_spawn() -> None:
    track = rs.load_track("flat_debug")
    half_turn = math.sqrt(0.5)
    invalid = replace(
        track.spawns[0],
        quaternion_wxyz=(half_turn, half_turn, 0.0, 0.0),
    )

    with pytest.raises(ValueError, match="starts rolled over"):
        replace(track, spawns=(invalid,))

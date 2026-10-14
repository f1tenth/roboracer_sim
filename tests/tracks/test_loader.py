from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.tracks import list_tracks, load_track
from roboracer_sim.tracks.generate import export_bundle


def _renamed_export(tmp_path: Path, track_id: str = "external_debug") -> Path:
    bundle = export_bundle("flat_debug", tmp_path / "portable")
    manifest = bundle / "manifest.toml"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace('id = "flat_debug"', f'id = "{track_id}"', 1), encoding="utf-8"
    )
    return bundle


def test_explicit_bundle_round_trip_and_programmatic_identity(tmp_path: Path) -> None:
    source = load_track("offroad_3d")
    bundle = export_bundle(source, tmp_path / "offroad")
    loaded = load_track(bundle)
    assert loaded.track_id == source.track_id
    np.testing.assert_array_equal(loaded.heightfield_m, source.heightfield_m)
    np.testing.assert_array_equal(loaded.albedo_rgb, source.albedo_rgb)
    np.testing.assert_array_equal(loaded.surface_labels, source.surface_labels)
    np.testing.assert_allclose(loaded.reference_line.points, source.reference_line.points)
    np.testing.assert_allclose(loaded.reference_line.tangents, source.reference_line.tangents)
    np.testing.assert_allclose(
        loaded.reference_line.lateral_axes, source.reference_line.lateral_axes
    )
    np.testing.assert_allclose(loaded.reference_line.up_axes, source.reference_line.up_axes)
    np.testing.assert_allclose(
        loaded.to_numpy().checkpoint_lateral_axes,
        source.to_numpy().checkpoint_lateral_axes,
    )
    np.testing.assert_allclose(
        loaded.to_numpy().checkpoint_up_axes, source.to_numpy().checkpoint_up_axes
    )
    np.testing.assert_allclose(
        loaded.to_numpy().spawn_quaternions_wxyz,
        source.to_numpy().spawn_quaternions_wxyz,
    )
    assert loaded.content_hash == source.content_hash
    assert load_track(loaded) is loaded
    assert (bundle / "terrain.glb").is_file()
    assert (bundle / "albedo.png").is_file()


def test_export_preserves_full_resolution_browser_generation_metadata(
    tmp_path: Path,
) -> None:
    source = load_track("flat_debug")
    source = replace(
        source,
        metadata={**source.metadata, "browser_full_resolution": True},
    )

    bundle = export_bundle(source, tmp_path / "full-resolution")
    loaded = load_track(bundle)

    assert loaded.metadata["browser_full_resolution"] is True
    assert "[generator]" in (bundle / "manifest.toml").read_text(encoding="utf-8")
    assert loaded.mujoco_visual_obj_bytes() == source.mujoco_visual_obj_bytes()


def test_programmatic_array_change_refreshes_resolved_hashes_and_identity() -> None:
    source = load_track("flat_debug")
    labels = np.array(source.surface_labels, copy=True)
    labels[0, 0] = 2 if labels[0, 0] != 2 else 3

    changed = replace(source, surface_labels=labels)

    assert changed.content_hash != source.content_hash
    assert (
        changed.asset_hashes["resolved.surface_labels"]
        != source.asset_hashes["resolved.surface_labels"]
    )
    assert (
        changed.asset_hashes["resolved.heightfield_m"]
        == source.asset_hashes["resolved.heightfield_m"]
    )


def test_png_grid_assets_convert_top_left_images_to_lower_left_track_rows(
    tmp_path: Path,
) -> None:
    image = pytest.importorskip("PIL.Image")
    source = load_track("flat_debug")
    bundle = export_bundle(source, tmp_path / "images")

    image.fromarray(np.flipud(source.surface_labels)).save(bundle / "surface_labels.png")
    manifest = bundle / "manifest.toml"
    text = manifest.read_text(encoding="utf-8")
    text = text.replace('heightfield = "heightfield.npy"', 'heightfield = "heightfield.png"')
    text = text.replace('albedo = "albedo.npy"', 'albedo = "albedo.png"')
    text = text.replace(
        'surface_labels = "surface_labels.npy"',
        'surface_labels = "surface_labels.png"',
    )
    text = text.split("\n[hashes]\n", 1)[0] + "\n"
    manifest.write_text(text, encoding="utf-8")

    loaded = load_track(bundle)

    np.testing.assert_array_equal(loaded.heightfield_m, source.heightfield_m)
    np.testing.assert_array_equal(loaded.albedo_rgb, source.albedo_rgb)
    np.testing.assert_array_equal(loaded.surface_labels, source.surface_labels)


def test_explicit_search_paths_precede_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    explicit_root = tmp_path / "explicit"
    env_root = tmp_path / "environment"
    explicit_root.mkdir()
    env_root.mkdir()
    explicit = _renamed_export(explicit_root, "shared_track")
    environmental = _renamed_export(env_root, "shared_track")
    environmental_manifest = environmental / "manifest.toml"
    environmental_manifest.write_text(
        environmental_manifest.read_text(encoding="utf-8").replace(
            'display_name = "Flat Debug Oval"', 'display_name = "Environment Copy"'
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ROBORACER_SIM_TRACK_DIR", str(env_root))

    assert "shared_track" in list_tracks(search_paths=(explicit_root,))
    loaded = load_track("shared_track", search_paths=(explicit_root,))
    assert loaded.source_path == (explicit / "manifest.toml").resolve()
    assert loaded.display_name == "Flat Debug Oval"


def test_environment_registry_and_builtin_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _renamed_export(tmp_path, "company_track")
    monkeypatch.setenv("ROBORACER_SIM_TRACK_DIR", str(tmp_path))
    assert load_track("company_track").source_path == (bundle / "manifest.toml").resolve()

    manifest = bundle / "manifest.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            'id = "company_track"', 'id = "flat_debug"', 1
        ),
        encoding="utf-8",
    )
    assert load_track("flat_debug").source_path != manifest.resolve()


def test_declared_asset_hash_is_verified(tmp_path: Path) -> None:
    bundle = export_bundle("flat_debug", tmp_path / "portable")
    labels_path = bundle / "surface_labels.npy"
    labels = np.load(labels_path, allow_pickle=False)
    labels[0, 0] = (int(labels[0, 0]) + 1) % 4
    np.save(labels_path, labels, allow_pickle=False)
    with pytest.raises(ValueError, match="asset hash mismatch"):
        load_track(bundle)


def test_declared_browser_hash_is_verified(tmp_path: Path) -> None:
    bundle = export_bundle("flat_debug", tmp_path / "portable")
    with (bundle / "terrain.glb").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="asset hash mismatch"):
        load_track(bundle)


def test_unknown_id_and_missing_explicit_path_have_distinct_errors(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="unknown track"):
        load_track("definitely_unknown")
    with pytest.raises(FileNotFoundError, match="track manifest not found"):
        load_track(tmp_path / "missing")


def test_external_asset_cannot_escape_bundle(tmp_path: Path) -> None:
    bundle = export_bundle("flat_debug", tmp_path / "portable")
    manifest = bundle / "manifest.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace(
            'heightfield = "heightfield.npy"', 'heightfield = "../outside.npy"'
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes its bundle root"):
        load_track(bundle)


def test_world_grid_round_trip_and_sampling() -> None:
    track = load_track("offroad_3d")
    grid = np.asarray(((0.0, 0.0), (20.25, 70.5), (128.0, 160.0)))
    world = track.grid_to_world(grid)
    np.testing.assert_allclose(track.world_to_grid(world), grid, atol=1e-10)
    integer_grid = np.asarray(((0, 0), (64, 80), (128, 160)))
    integer_world = track.grid_to_world(integer_grid)
    np.testing.assert_allclose(
        track.sample_height(integer_world),
        track.heightfield_m[integer_grid[:, 0], integer_grid[:, 1]],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "track_id", ("flat_debug", "repaired_terrain", "offroad_3d", "rock_garden")
)
def test_loader_generated_gates_use_the_sampled_road_frame(track_id: str) -> None:
    track = load_track(track_id)
    reference = track.reference_line
    for gate in (track.start_gate, *track.checkpoints):
        distance = gate.reference_fraction * reference.total_length
        index = int(np.searchsorted(reference.cumulative_s, distance, side="right") - 1)
        index = max(0, min(index, len(reference.points) - 1))
        fraction = (distance - reference.cumulative_s[index]) / reference.segment_lengths[index]
        point = reference.points[index] + fraction * (
            reference.points[(index + 1) % len(reference.points)] - reference.points[index]
        )

        np.testing.assert_allclose(gate.normal, reference.tangents[index], atol=2e-6)
        np.testing.assert_allclose(gate.lateral_axis, reference.lateral_axes[index], atol=2e-6)
        np.testing.assert_allclose(gate.up_axis, reference.up_axes[index], atol=2e-6)
        np.testing.assert_allclose(
            gate.center, point + gate.half_height * reference.up_axes[index], atol=2e-6
        )


def test_loader_terrain_anchored_gates_start_at_the_physical_heightfield() -> None:
    track = load_track("rock_garden_v2")
    reference = track.reference_line
    for gate in (track.start_gate, *track.checkpoints):
        distance = gate.reference_fraction * reference.total_length
        index = int(np.searchsorted(reference.cumulative_s, distance, side="right") - 1)
        index = max(0, min(index, len(reference.points) - 1))
        fraction = (distance - reference.cumulative_s[index]) / reference.segment_lengths[index]
        point = reference.points[index] + fraction * (
            reference.points[(index + 1) % len(reference.points)] - reference.points[index]
        )
        physical_point = np.asarray(point, dtype=np.float64).copy()
        physical_point[2] = track.sample_height(physical_point[None, :2])[0]

        np.testing.assert_allclose(gate.normal, reference.tangents[index], atol=2e-6)
        np.testing.assert_allclose(gate.lateral_axis, reference.lateral_axes[index], atol=2e-6)
        np.testing.assert_allclose(gate.up_axis, reference.up_axes[index], atol=2e-6)
        np.testing.assert_allclose(
            gate.center,
            physical_point + gate.half_height * reference.up_axes[index],
            atol=2e-6,
        )

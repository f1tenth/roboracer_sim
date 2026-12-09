from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from roboracer_sim.replay import (
    ReplaySchemaError,
    ReplayStoreError,
    RolloutStore,
    RolloutSummary,
    RolloutWriter,
    snapshot_track_assets,
)


def frame(index: int) -> dict[str, np.ndarray]:
    return {
        "position": np.asarray([index * 0.5, 0.0, 0.2], dtype=np.float32),
        "orientation": np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "linear_velocity": np.asarray([2.0, 0.0, 0.0], dtype=np.float32),
        "action": np.asarray([0.1, 0.8], dtype=np.float32),
        "reward": np.asarray(1.25, dtype=np.float32),
        "progress": np.asarray(index / 10, dtype=np.float32),
        "lateral_error": np.asarray(0.05, dtype=np.float32),
        "heading_error": np.asarray(-0.01, dtype=np.float32),
        "lap_count": np.asarray(index // 4, dtype=np.int32),
        "collision": np.asarray(index == 4, dtype=np.bool_),
        "rollover": np.asarray(False, dtype=np.bool_),
        "offroad": np.asarray(index in {2, 3}, dtype=np.bool_),
    }


def write_run(root: Path, run_id: str, track_id: str = "debug_oval", count: int = 5):
    writer = RolloutWriter(
        root,
        track_id=track_id,
        track_version="2",
        track_hash="sha256:track",
        timestep=0.02,
        seed=7,
        run_id=run_id,
        chunk_size=2,
        config={"reward_component_names": ["progress", "safety"]},
        policy={"name": "unit-test", "checkpoint": "none"},
    )
    for index in range(count):
        writer.append(frame(index))
    return writer.finalize(termination_reason="time_limit")


def test_atomic_finalize_and_chunk_round_trip(tmp_path: Path) -> None:
    store = RolloutStore(tmp_path)
    writer = store.create_writer(
        track_id="debug_oval",
        timestep=0.02,
        run_id="atomic-run",
        chunk_size=2,
    )
    for index in range(5):
        writer.append(frame(index))

    assert store.list_runs() == []
    assert writer.work_path.name.startswith(".tmp-")
    result = writer.finalize(termination_reason="time_limit")

    assert result.path == tmp_path / "atomic-run"
    assert not writer.work_path.exists()
    assert result.manifest.frame_count == 5
    assert [chunk.count for chunk in result.manifest.chunks] == [2, 2, 1]
    assert result.summary.return_ == pytest.approx(6.25)
    assert result.summary.distance == pytest.approx(2.0)
    assert result.summary.completed_laps == 1
    assert result.summary.collisions == 1
    assert result.summary.offroad_frames == 2

    arrays = store.load_chunk("atomic-run", 1)
    np.testing.assert_allclose(arrays["position"][:, 0], [1.0, 1.5])
    assert arrays["position"].dtype == np.float32
    assert arrays["collision"].dtype == np.bool_
    with np.load(store.chunk_path("atomic-run", 0), allow_pickle=False) as archive:
        assert set(archive.files) == set(frame(0))

    selected = store.load_chunk_fields("atomic-run", 0, ("position", "reward"))
    assert set(selected) == {"position", "reward"}
    with pytest.raises(KeyError, match="unknown replay fields"):
        store.load_chunk_fields("atomic-run", 0, ("depth",))


def test_manifest_summary_and_assets_are_self_contained(tmp_path: Path) -> None:
    asset = tmp_path / "track.glb"
    asset.write_bytes(b"glTF-test-payload")
    writer = RolloutWriter(
        tmp_path / "runs",
        track_id="offroad_loop",
        timestep=0.05,
        run_id="with-assets",
    )
    writer.append(frame(0))
    descriptor = writer.add_asset(asset, "models/track.glb")
    result = writer.finalize(
        RolloutSummary(
            run_id="with-assets",
            return_=3.0,
            distance=4.0,
            completed_laps=0,
            duration_seconds=0.0,
            termination_reason="rollover",
            rollovers=1,
        )
    )

    manifest = json.loads((result.path / "manifest.json").read_text())
    summary = json.loads((result.path / "summary.json").read_text())
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "complete"
    assert manifest["assets"][0]["path"] == "models/track.glb"
    assert descriptor.sha256 == manifest["assets"][0]["sha256"]
    assert summary["return"] == 3.0
    assert summary["termination_reason"] == "rollover"
    stored_asset = RolloutStore(tmp_path / "runs").asset_path("with-assets", "models/track.glb")
    assert stored_asset.read_bytes() == asset.read_bytes()


def test_discovery_is_newest_first_filterable_and_ignores_partial(tmp_path: Path) -> None:
    first = write_run(tmp_path, "run-first", "oval")
    second = write_run(tmp_path, "run-second", "mountain")
    # Force deterministic creation order independent of filesystem clock precision.
    first_manifest = json.loads((first.path / "manifest.json").read_text())
    first_manifest["created_at"] = "2026-01-01T00:00:00.000000Z"
    (first.path / "manifest.json").write_text(json.dumps(first_manifest))
    second_manifest = json.loads((second.path / "manifest.json").read_text())
    second_manifest["created_at"] = "2026-01-02T00:00:00.000000Z"
    (second.path / "manifest.json").write_text(json.dumps(second_manifest))
    (tmp_path / ".tmp-hidden").mkdir()
    (tmp_path / "corrupt").mkdir()

    store = RolloutStore(tmp_path)
    assert [run.manifest.run_id for run in store.list_runs()] == ["run-second", "run-first"]
    assert store.latest().manifest.run_id == "run-second"
    assert store.latest(track_id="oval").manifest.run_id == "run-first"
    assert store.latest(track_id="missing") is None
    assert [run.manifest.run_id for run in store.list_runs(offset=1, limit=1)] == ["run-first"]


def test_discovery_hides_runs_with_missing_or_wrong_size_payloads(tmp_path: Path) -> None:
    missing = write_run(tmp_path, "missing-chunk")
    (missing.path / missing.manifest.chunks[0].file).unlink()

    wrong_size = write_run(tmp_path, "wrong-size")
    chunk_path = wrong_size.path / wrong_size.manifest.chunks[0].file
    chunk_path.write_bytes(chunk_path.read_bytes() + b"corrupt")

    store = RolloutStore(tmp_path)
    assert store.list_runs() == []
    with pytest.raises(ReplayStoreError, match="missing chunk"):
        store.get("missing-chunk")
    with pytest.raises(ReplayStoreError, match="size mismatch"):
        store.get("wrong-size")


def test_chunk_and_asset_reads_verify_sha256(tmp_path: Path) -> None:
    chunk_run = write_run(tmp_path, "bad-chunk")
    chunk_path = chunk_run.path / chunk_run.manifest.chunks[0].file
    chunk_bytes = bytearray(chunk_path.read_bytes())
    chunk_bytes[0] ^= 0xFF
    chunk_path.write_bytes(chunk_bytes)
    store = RolloutStore(tmp_path)
    assert store.get("bad-chunk").manifest.run_id == "bad-chunk"
    with pytest.raises(ReplayStoreError, match="SHA-256 mismatch"):
        store.load_chunk("bad-chunk", 0)
    with pytest.raises(ReplayStoreError, match="SHA-256 mismatch"):
        store.chunk_path("bad-chunk", 0)

    source = tmp_path / "source.glb"
    source.write_bytes(b"glTF-original")
    writer = RolloutWriter(
        tmp_path,
        track_id="oval",
        timestep=0.02,
        run_id="bad-asset",
    )
    writer.append(frame(0))
    writer.add_asset(source, "track/terrain.glb")
    asset_run = writer.finalize()
    asset_path = asset_run.path / "assets" / "track" / "terrain.glb"
    corrupted = bytearray(asset_path.read_bytes())
    corrupted[-1] ^= 0xFF
    asset_path.write_bytes(corrupted)
    assert store.get("bad-asset").manifest.run_id == "bad-asset"
    with pytest.raises(ReplayStoreError, match="SHA-256 mismatch"):
        store.asset_path("bad-asset", "track/terrain.glb")


def test_writer_refuses_schema_drift_and_finalized_mutation(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, track_id="oval", timestep=0.02, run_id="stable")
    writer.append(frame(0))
    changed = frame(1)
    changed["action"] = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    with pytest.raises(ReplaySchemaError, match="schema changed"):
        writer.append(changed)
    writer.finalize()
    with pytest.raises(ReplayStoreError, match="finalized"):
        writer.append(frame(2))
    with pytest.raises(ReplayStoreError, match="already exists"):
        RolloutWriter(tmp_path, track_id="oval", timestep=0.02, run_id="stable")


def test_context_manager_removes_unpublished_run(tmp_path: Path) -> None:
    with RolloutWriter(tmp_path, track_id="oval", timestep=0.02, run_id="aborted") as writer:
        writer.append(frame(0))
    assert not writer.work_path.exists()
    assert RolloutStore(tmp_path).list_runs() == []


def test_track_snapshot_is_self_contained_and_viewer_discoverable(tmp_path: Path) -> None:
    from roboracer_sim.tracks import load_track

    track = load_track("flat_debug")
    writer = RolloutWriter(
        tmp_path,
        track_id=track.track_id,
        track_version=track.version,
        track_hash=track.content_hash,
        timestep=0.02,
        run_id="track-snapshot",
    )
    writer.append(frame(0))
    snapshot = snapshot_track_assets(writer, track)
    result = writer.finalize()

    paths = {asset.path for asset in result.manifest.assets}
    assert {
        "track/terrain.glb",
        "track/surface_labels.glb",
        "track/albedo.png",
        "track/metadata.json",
        "track/manifest.toml",
    } <= paths
    assert snapshot.viewer_config["viewer"]["track_asset"] == "track/terrain.glb"
    assert snapshot.viewer_config["viewer"]["surface_asset"] == "track/surface_labels.glb"
    metadata = json.loads((result.path / "assets" / "track" / "metadata.json").read_text())
    assert metadata["track"]["content_hash"] == track.content_hash
    assert metadata["reference_line"] == track.reference_line.points.tolist()
    assert len(metadata["checkpoints"]) == len(track.checkpoints)
    assert metadata["assets"]["surface_labels"] == "track/surface_labels.glb"
    assert (result.path / "assets" / "track" / "terrain.glb").read_bytes()[:4] == b"glTF"
    assert snapshot.surface_labels.sha256 == next(
        asset.sha256
        for asset in result.manifest.assets
        if asset.path == "track/surface_labels.glb"
    )


def test_track_snapshot_preserves_authored_external_browser_mesh(tmp_path: Path) -> None:
    from roboracer_sim.tracks import load_track
    from roboracer_sim.tracks.generate import export_bundle

    source = load_track("repaired_terrain")
    bundle = export_bundle(source, tmp_path / "external-track")
    terrain_path = bundle / "terrain.glb"
    compact_hash = sha256(terrain_path.read_bytes()).hexdigest()
    authored = source.terrain_glb_bytes(
        max_rows=source.shape[0],
        max_columns=source.shape[1],
    )
    authored_surface = source.surface_glb_bytes(
        max_rows=source.shape[0],
        max_columns=source.shape[1],
    )
    assert authored != source.terrain_glb_bytes()
    terrain_path.write_bytes(authored)
    (bundle / "authored_surface.glb").write_bytes(authored_surface)
    manifest_path = bundle / "manifest.toml"
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest_text = manifest_text.replace(
        'albedo_texture = "albedo.png"',
        'albedo_texture = "albedo.png"\nsurface_labels_glb = "authored_surface.glb"',
    )
    manifest_path.write_text(
        manifest_text.replace(
            compact_hash,
            sha256(authored).hexdigest(),
        ),
        encoding="utf-8",
    )
    external = load_track(bundle)

    writer = RolloutWriter(
        tmp_path / "runs",
        track_id=external.track_id,
        track_version=external.version,
        track_hash=external.content_hash,
        timestep=0.02,
        run_id="authored-browser-mesh",
    )
    writer.append(frame(0))
    snapshot = snapshot_track_assets(writer, external)
    result = writer.finalize()

    replay_asset = result.path / "assets" / "track" / "terrain.glb"
    replay_surface = result.path / "assets" / "track" / "surface_labels.glb"
    assert replay_asset.read_bytes() == authored
    assert replay_surface.read_bytes() == authored_surface
    assert snapshot.terrain.sha256 == sha256(authored).hexdigest()
    assert snapshot.surface_labels.sha256 == sha256(authored_surface).hexdigest()
    assert snapshot.terrain.sha256 == external.asset_hashes["browser.terrain_glb"]
    assert snapshot.surface_labels.sha256 == external.asset_hashes["browser.surface_labels_glb"]


def test_track_snapshot_generates_assets_for_programmatic_track(tmp_path: Path) -> None:
    from roboracer_sim.tracks import load_track

    source = load_track("flat_debug")
    programmatic = replace(
        source,
        source_path=None,
        browser_assets={},
        asset_hashes={},
    )
    writer = RolloutWriter(
        tmp_path,
        track_id=programmatic.track_id,
        track_version=programmatic.version,
        track_hash=programmatic.content_hash,
        timestep=0.02,
        run_id="programmatic-browser-mesh",
    )
    writer.append(frame(0))
    snapshot = snapshot_track_assets(writer, programmatic)
    result = writer.finalize()

    assert (result.path / "assets" / "track" / "terrain.glb").read_bytes() == (
        programmatic.terrain_glb_bytes()
    )
    assert (result.path / "assets" / "track" / "albedo.png").read_bytes() == (
        programmatic.albedo_png_bytes()
    )
    assert snapshot.source_manifest is None


@pytest.mark.parametrize("path", ["../escape.glb", "/absolute.glb", "nested/../../escape"])
def test_asset_paths_cannot_escape_run(tmp_path: Path, path: str) -> None:
    asset = tmp_path / "asset.glb"
    asset.write_bytes(b"asset")
    writer = RolloutWriter(tmp_path / "runs", track_id="oval", timestep=0.02)
    with pytest.raises(ReplaySchemaError):
        writer.add_asset(asset, path)
    writer.abort()


def _set_created(run, stamp: str) -> None:
    manifest = json.loads((run.path / "manifest.json").read_text())
    manifest["created_at"] = stamp
    (run.path / "manifest.json").write_text(json.dumps(manifest))


def test_discovery_reports_track_build_and_policy(tmp_path: Path) -> None:
    write_run(tmp_path, "run-a", "oval")
    entry = RolloutStore(tmp_path).list_runs()[0].discovery_dict()
    assert entry["track_hash"] == "sha256:track"
    assert entry["policy"] == "unit-test"


def test_prune_keeps_newest_runs_per_track_and_defaults_to_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from roboracer_sim.replay.server import main

    for day, (run_id, track) in enumerate(
        [("oval-1", "oval"), ("oval-2", "oval"), ("oval-3", "oval"), ("hill-1", "hill")],
        start=1,
    ):
        _set_created(write_run(tmp_path, run_id, track), f"2026-01-0{day}T00:00:00.000000Z")
    store = RolloutStore(tmp_path)

    doomed = store.prune(keep_per_track=2)
    assert [run.manifest.run_id for run in doomed] == ["oval-1"]
    assert len(store.list_runs()) == 4  # dry run deletes nothing

    main(["prune", "--root", str(tmp_path), "--keep", "1"])
    assert "would delete 2 run(s)" in capsys.readouterr().out
    assert len(store.list_runs()) == 4

    main(["prune", "--root", str(tmp_path), "--keep", "1", "--yes"])
    assert [run.manifest.run_id for run in store.list_runs()] == ["hill-1", "oval-3"]
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".deleting-")]
    with pytest.raises(ValueError):
        store.prune(keep_per_track=-1)


def test_new_runs_get_readable_ids(tmp_path: Path) -> None:
    from datetime import datetime

    from roboracer_sim.replay.store import make_run_id

    when = datetime(2026, 12, 8, 20, 31, 41).astimezone()
    first = make_run_id("teleop", "pumptrack_3_groundnew", tmp_path, when)
    assert first == "teleop-pumptrack_3_groundnew-20261208-203141"
    (tmp_path / first).mkdir()
    # Another run started in the same second gets a suffix, not a clash.
    assert make_run_id("teleop", "pumptrack_3_groundnew", tmp_path, when) == f"{first}-2"
    assert make_run_id("bogus", "my map/v2", None, when) == "run-my_map_v2-20261208-203141"
    writer = RolloutWriter(tmp_path, track_id="oval", timestep=0.02, kind="race")
    assert writer.run_id.startswith("race-oval-")
    writer.abort()

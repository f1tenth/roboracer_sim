"""Background jobs that turn uploaded OBJ meshes into custom maps for the viewer.

Several meshes that share one coordinate frame arrive as one upload, optionally
with a Gaussian-splat file that colours them: each file is preceded by a
``# roboracer-part <file name>`` line (an OBJ comment), and the worker splits
them back into separate files, keeping each file type, before converting.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_UPLOAD_BYTES = 1 << 30
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
PART_MARKER = b"# roboracer-part "
MAX_PARTS = 32
# Meshes, plus one Gaussian splat (3DGS .ply or packaged USD) to colour them.
PART_SUFFIXES = (".obj", ".ply", ".usdz", ".usdc", ".usd")


def split_parts(upload: Path) -> list[Path]:
    """Split a multi-mesh upload into one OBJ per part, next to the upload.

    An upload without part markers is a single mesh and is returned as is.
    """

    with upload.open("rb") as handle:
        if not handle.read(len(PART_MARKER)) == PART_MARKER:
            return [upload]
    folder = upload.with_suffix("")
    folder.mkdir(exist_ok=True)
    parts: list[Path] = []
    output = None
    pending = b""  # held back so the separator newline can be dropped

    def finish() -> None:
        # The client adds one newline after each file; binary splats must not
        # keep it.
        if output is not None:
            output.write(pending[:-1] if pending.endswith(b"\n") else pending)
            output.close()

    try:
        with upload.open("rb") as handle:
            for line in handle:
                if line.startswith(PART_MARKER):
                    finish()
                    output, pending = None, b""
                    if len(parts) >= MAX_PARTS:
                        raise ValueError(f"at most {MAX_PARTS} files can be stitched")
                    label = Path(line[len(PART_MARKER) :].decode("utf-8", "replace").strip())
                    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in label.stem)
                    suffix = label.suffix.lower()
                    suffix = suffix if suffix in PART_SUFFIXES else ".obj"
                    parts.append(folder / f"{len(parts):02d}_{safe[:48] or 'mesh'}{suffix}")
                    output = parts[-1].open("wb")
                elif output is not None:
                    output.write(pending)
                    pending = line
        finish()
        output = None
    finally:
        if output is not None:
            output.close()
    return parts


@dataclass
class ImportJob:
    job_id: str
    name: str
    state: str = "queued"  # queued, running, done, failed
    stage: str = "Waiting to start"
    progress: float = 0.0
    message: str = ""
    track_id: str | None = None
    run_id: str | None = None
    lap_length_m: float | None = None
    route: str | None = None
    created: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        return asdict(self)


class ImportJobs:
    """A single worker that runs `roboracer-add-map` for one upload at a time.

    An upload may hold several meshes in one coordinate frame (see the module
    docs); they are stitched into one map.

    Each conversion runs in a child process, so a malformed or very large mesh
    cannot stall or crash the replay server. Uploads are staged under a hidden
    folder of the rollout root, which run discovery ignores.
    """

    def __init__(
        self,
        rollout_root: Path,
        *,
        track_root: Path | None = None,
        timeout_seconds: float = 1800.0,
    ) -> None:
        self.rollout_root = Path(rollout_root)
        self.track_root = track_root
        self.upload_dir = self.rollout_root / ".imports"
        self.timeout_seconds = timeout_seconds
        self._jobs: dict[str, ImportJob] = {}
        self._queue: queue.Queue[tuple[ImportJob, Path, dict[str, str]]] = queue.Queue()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def upload_path(self) -> tuple[str, Path]:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        job_id = f"import-{time.strftime('%Y%m%dT%H%M%S')}-{secrets.token_hex(3)}"
        return job_id, self.upload_dir / f"{job_id}.obj"

    def submit(self, job_id: str, mesh: Path, name: str, options: dict[str, str]) -> ImportJob:
        job = ImportJob(job_id=job_id, name=name)
        with self._lock:
            self._jobs[job_id] = job
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, daemon=True)
                self._worker.start()
        self._queue.put((job, mesh, options))
        return job

    def get(self, job_id: str) -> ImportJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def _run(self) -> None:
        while True:
            try:
                job, mesh, options = self._queue.get(timeout=60.0)
            except queue.Empty:
                return
            parts: list[Path] = []
            try:
                parts = split_parts(mesh)
                self._convert(job, parts, options)
            except (OSError, ValueError) as error:
                job.state, job.message = "failed", str(error)
            finally:
                mesh.unlink(missing_ok=True)
                for part in parts:
                    if part != mesh:
                        part.unlink(missing_ok=True)
                folder = mesh.with_suffix("")
                if folder.is_dir():
                    shutil.rmtree(folder, ignore_errors=True)
                self._queue.task_done()

    def _convert(self, job: ImportJob, meshes: list[Path], options: dict[str, str]) -> None:
        command = [
            sys.executable,
            "-m",
            "roboracer_sim.tracks.obj_import",
            *(str(mesh) for mesh in meshes),
            "--name",
            job.name,
            "--preview-root",
            str(self.rollout_root),
            "--json",
        ]
        for key in ("up", "units", "route"):
            if options.get(key):
                command += [f"--{key}", options[key]]
        if options.get("overwrite") == "true":
            command.append("--overwrite")
        elif options.get("unique") == "true":
            command.append("--unique")
        if self.track_root is not None:
            command += ["--output-root", str(self.track_root)]
        job.state, job.stage = "running", "Starting converter"
        try:
            process = subprocess.Popen(  # noqa: S603 - fixed module, validated options
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except OSError as error:
            job.state, job.message = "failed", f"could not start converter: {error}"
            return
        deadline = time.monotonic() + self.timeout_seconds
        assert process.stdout is not None
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if "stage" in event:
                job.stage = str(event["stage"])
                job.progress = float(event.get("progress", job.progress))
            if "error" in event:
                job.message = str(event["error"])
            if event.get("done"):
                job.track_id = event.get("track_id")
                job.run_id = event.get("run_id")
                job.route = event.get("route")
                job.lap_length_m = event.get("lap_length_m")
            if time.monotonic() > deadline:
                process.kill()
                job.message = "conversion timed out"
                break
        code = process.wait()
        if code == 0 and job.track_id:
            job.state, job.stage, job.progress = "done", "Ready", 1.0
        else:
            job.state = "failed"
            job.message = job.message or f"converter exited with status {code}"


def custom_maps(track_root: Path | None, store: Any) -> list[dict[str, Any]]:
    """Custom maps in the user track folder, newest first, with their latest run."""

    import tomllib

    import numpy as np

    from ..tracks.loader import user_track_dir

    root = Path(track_root) if track_root is not None else user_track_dir()
    if not root.is_dir():
        return []
    # Newest run per track in one pass over the store (not one pass per map).
    latest_runs: dict[str, Any] = {}
    for run in store.list_runs():
        latest_runs.setdefault(run.manifest.track.id, run)
    maps = []
    for bundle in root.iterdir():
        manifest = bundle / "manifest.toml"
        if not manifest.is_file():
            continue
        try:
            document = tomllib.loads(manifest.read_text(encoding="utf-8"))
            with np.load(bundle / "reference_line.npz", allow_pickle=False) as archive:
                points = np.asarray(archive["points"], dtype=np.float64)
        except (OSError, ValueError, KeyError):
            continue
        closed = np.vstack((points, points[:1]))
        track_id = str(document.get("id", bundle.name))
        latest = latest_runs.get(track_id)
        maps.append(
            {
                "track_id": track_id,
                "display_name": str(document.get("display_name") or track_id),
                "description": str(document.get("description", "")),
                "lap_length_m": round(
                    float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum()), 1
                ),
                "created": manifest.stat().st_mtime,
                "latest_run_id": latest.manifest.run_id if latest is not None else None,
            }
        )
    maps.sort(key=lambda item: -item["created"])
    return maps

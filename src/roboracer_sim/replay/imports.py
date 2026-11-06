"""Background jobs that turn uploaded OBJ meshes into custom maps for the viewer."""

from __future__ import annotations

import json
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_UPLOAD_BYTES = 1 << 30
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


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
            try:
                self._convert(job, mesh, options)
            finally:
                mesh.unlink(missing_ok=True)
                self._queue.task_done()

    def _convert(self, job: ImportJob, mesh: Path, options: dict[str, str]) -> None:
        command = [
            sys.executable,
            "-m",
            "roboracer_sim.tracks.obj_import",
            str(mesh),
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
        latest = store.latest(track_id=track_id)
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

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).parents[2] / "src" / "roboracer_sim" / "replay" / "static"
FRONTEND = STATIC.parent / "frontend"
SOURCE = FRONTEND / "src"


def test_frontend_exposes_all_requested_controls() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    required_ids = {
        "viewport",
        "track-filter",
        "rollout-select",
        "play-toggle",
        "restart",
        "step-back",
        "step-forward",
        "timeline",
        "playback-speed",
        "loop-toggle",
        "camera-mode",
        "trail-length",
        "toggle-reference",
        "toggle-checkpoints",
        "toggle-surface",
        "toggle-frustum",
        "speed-chart",
        "error-chart",
        "reward-chart",
        "download-run",
    }
    found = set(re.findall(r'id="([^"]+)"', html))
    assert required_ids <= found
    assert '<option value="1" selected>1×</option>' in html
    assert '<input id="loop-toggle" type="checkbox"' in html
    # Off by default, and not restored by the browser on reload.
    assert '<input id="toggle-surface" type="checkbox" autocomplete="off" />' in html
    assert "https://" not in html
    assert "importmap" not in html


def test_player_contract_is_latest_autoplay_non_looping_and_lazy() -> None:
    app = (SOURCE / "app.ts").read_text(encoding="utf-8")
    player = (SOURCE / "player.ts").read_text(encoding="utf-8")
    api = (SOURCE / "api.ts").read_text(encoding="utf-8")
    scene = (SOURCE / "scene.ts").read_text(encoding="utf-8")
    coordinates = (SOURCE / "coordinates.ts").read_text(encoding="utf-8")
    assert "runs = response.runs" in app
    assert "visible[0]?.run_id" in app  # server order is newest first
    assert "this.playing = manifest.frame_count > 1" in player
    assert "this.speed = 1" in player
    assert "this.loop = false" in player
    assert "this.playing = false" in player  # stop at end
    assert "this.load(descriptor.index + 1)" in api  # lazy prefetch at chunk edge
    assert "new Float32Array(this.frameCount * 3)" in scene  # persistent trail buffer
    assert "this.fallbackSurface.visible = false" in scene
    assert "(x, z, -y)" in coordinates


def test_dependency_versions_are_exact_and_built_output_is_local() -> None:
    package = json.loads((FRONTEND / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((FRONTEND / "package-lock.json").read_text(encoding="utf-8"))
    assert package["dependencies"] == {
        "@sparkjsdev/spark": "2.4.0",
        "three": "0.180.0",
        "uplot": "1.6.31",
    }
    assert package["devDependencies"]["typescript"] == "5.9.2"
    assert package["devDependencies"]["vite"] == "7.3.6"
    assert package["devDependencies"]["vitest"] == "4.1.11"
    assert package["devDependencies"]["happy-dom"] == "20.11.6"
    assert lock["lockfileVersion"] == 3
    assert lock["packages"]["node_modules/three"]["version"] == "0.180.0"
    assert lock["packages"]["node_modules/uplot"]["version"] == "1.6.31"

    manifest = json.loads((STATIC / "vite-manifest.json").read_text(encoding="utf-8"))
    files = []
    for entry in manifest.values():
        files.extend([entry["file"], *entry.get("css", [])])
    assert files
    for relative in files:
        path = STATIC / relative
        assert path.is_file()
        if path.suffix in {".js", ".css", ".html"}:  # fonts and images are binary
            assert "https://cdn.jsdelivr.net" not in path.read_text(encoding="utf-8")


def test_frontend_typechecks_and_builds_when_node_modules_are_available(tmp_path: Path) -> None:
    if shutil.which("npm") is None or not (FRONTEND / "node_modules").is_dir():
        pytest.skip("run npm ci in replay/frontend to enable frontend build coverage")
    result = subprocess.run(
        ["npm", "run", "build"],
        cwd=FRONTEND,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "tsc --noEmit" in result.stdout
    assert "built in" in result.stdout
    report_path = tmp_path / "vitest.json"
    subprocess.run(
        ["npm", "run", "test:runtime", "--", "--reporter=json", f"--outputFile={report_path}"],
        cwd=FRONTEND,
        check=True,
        capture_output=True,
        text=True,
    )
    # CI reporters and ANSI colors change human-readable summaries. Validate
    # the machine-readable results, including that tests actually ran.
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["success"] is True
    assert report["numTotalTests"] > 0
    assert report["numPassedTests"] == report["numTotalTests"]
    assert report["numFailedTests"] == 0
    subprocess.run(
        ["npm", "run", "test:dist"],
        cwd=FRONTEND,
        check=True,
        capture_output=True,
        text=True,
    )

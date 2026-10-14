"""CPU physics imports must not require an OpenGL runtime."""

from __future__ import annotations

import os
import subprocess
import sys


def test_cpu_imports_without_opengl() -> None:
    code = """
import sys

class NoOpenGL:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'OpenGL', 'glfw'}:
            raise ImportError('OpenGL is unavailable on this headless runner')

sys.meta_path.insert(0, NoOpenGL())
import mujoco
from roboracer_sim.envs.mjx import MjxRacingEnv
from roboracer_sim.training import load_ppo_checkpoint

assert callable(load_ppo_checkpoint)
assert MjxRacingEnv is not None
model = mujoco.MjModel.from_xml_string('<mujoco/>')
data = mujoco.MjData(model)
mujoco.mj_step(model, data)
assert data.time > 0
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "MUJOCO_GL": "disable", "JAX_PLATFORMS": "cpu"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

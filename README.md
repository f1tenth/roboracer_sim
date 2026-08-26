# RoboRacer Sim

RoboRacer Sim is a MuJoCo racing simulator with a functional JAX/MJX training
API, native MuJoCo-Warp vision batches, versioned 3D track bundles, lap timing,
local rollout persistence, and a synchronized Three.js replay viewer.

The first release models one car per world. A track is static for a compiled
batch: parallel worlds can have independent keys and actions, but they cannot
mix maps inside one `vmap` or Warp `nworld` allocation.

## Install

Python 3.13 is required. The lockfile is the reproducible development path:

```bash
uv sync --locked --extra dev --extra viewer --extra training
```

For native Warp rendering on Linux with an NVIDIA CUDA 13-capable driver:

```bash
uv sync --locked --extra cuda --extra viewer --extra training
```

The extras are intentionally separate:

- core: JAX, Flax data structures, MJX, MuJoCo, tracks, and state environments
- `cuda`: CUDA JAX plus MuJoCo-Warp vision
- `training`: Optax, Distrax, Orbax, and the PPO/SAC training examples
- `viewer`: FastAPI/Uvicorn replay server
- `wandb`: optional experiment logging
- `notebook` and `dev`: interactive and contributor tools

## Functional MJX API

`make()` selects MJX for state observations. Reset is explicit, stepping never
hides an autoreset, and all mutable state is returned as a fixed PyTree.

```python
import jax
import jax.numpy as jnp

from roboracer_sim import EnvConfig, TrackConfig, make

env = make(EnvConfig(track=TrackConfig(track="offroad_3d")))
key = jax.random.key(0)
observation, state = env.reset(key)
observation, state, reward, done, info = env.step(key, state, jnp.array([0.0, 0.5]))

keys = jax.random.split(key, 4)
reset_batch = jax.jit(jax.vmap(env.reset))
step_batch = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0)))
observations, states = reset_batch(keys)
outputs = step_batch(keys, states, jnp.zeros((4, 2)))
```

The default normalized action is `[steering, target_speed]` in `[-1, 1]²`.
It maps to ±0.38 rad and −2 to 5 m/s. Set
`ActionConfig(mode="physical")` to provide those physical quantities directly;
values are still clipped to configured limits.

The default state observation is egocentric: body-frame linear and angular
velocity, gravity, steering/wheel/suspension state and rates, previous action,
reference-relative error and target speed, plus fixed-distance 3D lookahead.
Absolute world pose is not exposed. `StepInfo` retains reward components,
reference errors, progress, surface coefficients, event flags, and lap telemetry.

For training-only autoreset while preserving the terminal transition:

```python
from roboracer_sim.envs import AutoResetWrapper

training_env = AutoResetWrapper(env)
# info.final_observation and info.final_state retain terminal pose and lap data.
```

The physical step is 2 ms. Default decimation is 10, giving 50 Hz controls and
6,000 control steps in the default 120-second timed session. Valid laps require
ordered, forward checkpoint crossings followed by a forward start-gate crossing.
Collision, rollover, invalid numeric state, or sustained off-track driving can
end a session early.

## Native Warp vision batches

Image observations select `WarpVisionBatchEnv`; this backend owns one native
MuJoCo-Warp `nworld` allocation and must not be wrapped in `jax.vmap`.

```python
import numpy as np

from roboracer_sim import EnvConfig, ObservationConfig, make

env = make(
    EnvConfig(
        observation=ObservationConfig(mode="rgbd", width=128, height=128),
        warp_batch_size=16,
    )
)
observation, state = env.reset(0)
observation, state, reward, done, info = env.step(1, state, np.zeros((16, 2), dtype=np.float32))
```

RGB is HWC `uint8`, depth is metric HWC `float32` with one channel, and compact
proprioception is batched alongside it. Modes are `rgb`, `depth`, and `rgbd`;
128×128 is the default. Warp vision requires Linux/NVIDIA. MJX state tests and
training smokes run on CPU.

## Tracks and terrain

The stable built-in registry contains:

- `flat_debug`: flat oval for debugging and deterministic checks
- `repaired_terrain`: the original scan with corrected physical scale and holes
  repaired
- `offroad_3d`: a distinct procedural loop with elevation, banking, roughness,
  variable target speeds, and multiple surfaces

Selection accepts a registry ID, an external bundle path, or a materialized
`TrackSpec`:

```python
from pathlib import Path

from roboracer_sim import EnvConfig, TrackConfig, list_tracks, load_track, make

print(list_tracks())
external = load_track(Path("/data/tracks/my_loop"))
env = make(EnvConfig(track=TrackConfig(track=external)))

# Or resolve an external ID from explicit roots:
env = make(EnvConfig(track=TrackConfig(track="my_loop", search_paths=(Path("/data/tracks"),))))
```

`ROBORACER_SIM_TRACK_DIR` adds platform-separated registry search roots. Each
schema-v1 bundle supplies one coordinate convention, heightfield/extents,
albedo and surface labels, 3D reference line, corridor widths and target speeds,
directed gates, spawns, surface physics, browser assets, and hashes. See
[Track bundles](docs/tracks.md) for the manifest and programmatic interfaces.

## Rollout history and web replay

PPO/SAC evaluation can export a replay automatically. A custom evaluator can
record control-frequency numeric frames with `RolloutWriter`:

```python
import numpy as np

from roboracer_sim.replay import RolloutWriter

with RolloutWriter(
    "artifacts/rollouts",
    track_id="flat_debug",
    timestep=0.02,
    seed=7,
    policy={"name": "controller"},
) as writer:
    writer.append(
        position=np.zeros(3, np.float32),
        orientation=np.array([1, 0, 0, 0], np.float32),  # MuJoCo wxyz
        action=np.zeros(2, np.float32),
        reward=np.float32(0),
    )
    completed = writer.finalize(termination_reason="time_limit")
```

Frames are compressed into chunks. `manifest.json` and `summary.json` are
written in a hidden temporary run directory, then the complete directory is
published with one atomic rename. The viewer never discovers partial runs.
Evaluator-produced runs snapshot both the selected track and
`vehicle/vehicle.glb`, derived from the packaged MJCF. The vehicle snapshot
retains the named body/joint hierarchy, original chassis and suspension mesh
detail, and MJCF wheel geometry. Replay frames record the actual front steering,
four suspension, and four wheel joint positions, so browser playback animates
the detailed model instead of substituting a rigid box car. Those fields are
`steering_angles`, `suspension_displacements`, and `wheel_angles`, respectively.

```bash
uv run roboracer-viewer --root artifacts/rollouts
# Open http://127.0.0.1:8765
```

The viewer selects the newest completed run, starts at frame zero, autoplays at
1× simulated time, and stops at the end unless loop is enabled. The same player
can select historical runs and offers seek, single-step, restart, 0.25–4× speed,
chase/driver/orbit/top-down cameras, trail/overlay controls, downloads, and
cursor-synchronized metrics. The packaged TypeScript/Vite bundle contains pinned
Three.js and uPlot versions, so playback does not depend on a runtime CDN. Set
`ROBORACER_SIM_ROLLOUT_DIR` to change the default local history directory. See
[Replay integration](docs/replay.md). Older/custom replays without the vehicle
asset or joint fields remain compatible and use the viewer's rigid fallback.

## PPO, SAC, and vision examples

The reference trainers use the same state environment, track, task, evaluation,
checkpoint, and local replay plumbing:

```bash
uv run python -m roboracer_sim.training.ppo \
  --track flat_debug --num-envs 4 --rollout-steps 32 --updates 2

uv run python -m roboracer_sim.training.sac \
  --track flat_debug --num-envs 4 --steps 512
```

PPO uses a tanh-bounded Gaussian, summed action log probabilities, GAE, clipped
updates, vmapped worlds, and scanned rollouts. SAC uses a bounded actor, twin
critics and targets, learned temperature, and an on-device replay buffer. These
are deterministic runnable examples and smoke-test references, not converged
checkpoints or performance claims.

Warp rollout/encoder/inference smoke (vision training is outside this release):

```bash
uv run python -m roboracer_sim.training.vision \
  --track repaired_terrain --mode rgbd --batch-size 4 --resolution 128
```

Equivalent thin scripts live in `examples/`.

A curated full-run reference checkpoint for `repaired_terrain` 1.1.1 is included
under
[`examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7`](examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7/README.md).
It completes seven deterministic evaluation laps in 120 seconds. The model card
records its exact configuration, normalization state, hashes, evaluation metrics,
selection criterion, and limitations. The large checkpoint history and replay
chunks remain ignored local artifacts.

## Containers and tests

The default image installs the locked training/viewer environment and serves
rollouts on port 8000:

```bash
docker build -t roboracer-sim .
docker run --rm -p 8000:8000 \
  -v "$PWD/artifacts/rollouts:/data/rollouts:ro" roboracer-sim
```

Build CUDA dependencies explicitly and pass through the GPU when needed:

```bash
docker build \
  --build-arg 'ROBORACER_EXTRAS=--extra training --extra viewer --extra cuda' \
  -t roboracer-sim:cuda .
docker run --rm --gpus all -p 8000:8000 roboracer-sim:cuda
```

The equivalent `build_container.sh` and `run_container.sh` helpers default to a
CPU image and publish the viewer on port 8000. Set
`ROBORACER_SIM_USE_GPU=1` only after building the CUDA extra; the image, host
port, and rollout source can be overridden with `ROBORACER_SIM_IMAGE`,
`ROBORACER_SIM_VIEWER_PORT`, and `ROBORACER_SIM_ROLLOUT_DIR`.

```bash
uv run pytest -m "not gpu and not slow"
uv run pytest -m slow                 # longer CPU transforms/training checks
uv run pytest -m gpu                  # NVIDIA/CUDA 13 host only
uv run ruff check .
uv build

cd src/roboracer_sim/replay/frontend
npm ci && npm run build && npm test    # Node 20.19+; TypeScript + browser runtime
npx playwright install chromium        # one-time pinned browser download
npm run test:browser                    # real packaged-viewer Chromium acceptance
```

The manual CUDA workflow uses a labeled self-hosted NVIDIA runner. Large
256/1,024-lane MJX checks validate completion and finite outputs without a
brittle throughput threshold. See [Architecture and test matrix](docs/architecture.md).

# RoboRacer Sim

RoboRacer Sim is a MuJoCo racing simulator with a functional JAX/MJX training
API, functional MJX-Warp vision batches, versioned 3D track bundles, lap timing,
local rollout persistence, and a synchronized Three.js replay viewer.

The first release models one car per world. A track is static for a compiled
batch: parallel worlds can have independent keys and actions, but they cannot
mix maps inside one state-environment `vmap` or fixed MJX-Warp batch.

## Install

Python 3.13 is required. The lockfile is the reproducible development path:

```bash
uv sync --locked --extra dev --extra viewer --extra training
```

For functional MJX-Warp rendering on Linux with an NVIDIA CUDA 13-capable driver:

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

The accelerator lock pins JAX/JAXlib/CUDA plugin/PJRT 0.11.1, MuJoCo/MJX/
MJWarp 3.12.0, Warp 1.16.0, Optax 0.2.6, and Flax 0.12.9. Flax 0.12.5 is
not usable with JAX 0.11.1 because it still calls the removed
`jax.core.get_opaque_trace_state` API; 0.12.9 is the compatible patch release.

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

## Functional MJX-Warp vision batches

Image observations select `WarpVisionBatchEnv`; this backend owns one native
MJX-Warp world batch and must not be wrapped in an additional `jax.vmap`.
Its public state is explicit and functional even though the leading world count
is fixed when the environment is built.

```python
import jax
import jax.numpy as jnp

from roboracer_sim import EnvConfig, ObservationConfig, WarpExecutionConfig, make

env = make(
    EnvConfig(
        observation=ObservationConfig(
            mode="rgbd",
            width=128,
            height=128,
            array_backend="jax",
        ),
        warp_execution=WarpExecutionConfig(graph_mode="warp"),
        warp_batch_size=16,
    )
)
key = jax.random.key(0)
observation, state = env.reset(key)
key, step_key = jax.random.split(key)
observation, state, reward, done, info = env.step(
    step_key,
    state,
    jnp.zeros((16, 2), dtype=jnp.float32),
)
```

RGB is HWC `uint8`, depth is metric HWC `float32` with one channel, and compact
proprioception is batched alongside it. Modes are `rgb`, `depth`, and `rgbd`;
128×128 is the default. Physics, token-ordered rendering, and time stepping are
compiled together through JAX FFI: the environment owns the internal world
`vmap`, while callers or the trainer use `lax.scan` over time. Warp vision
requires Linux/NVIDIA. MJX state tests and training smokes run on CPU.

For accelerator-resident terrain observations, select the dedicated camera and
JAX array boundary:

```python
vision = ObservationConfig(
    mode="depth",
    camera="terrain_depth",
    width=96,
    height=64,
    depth_min=0.1,
    depth_max=4.0,
    array_backend="jax",
)
```

`reset_where(key, state, mask)` resets selected native worlds without advancing
the others. `privileged_observation(state)` supplies the local state vector used
by an asymmetric training critic; it is not an actor input. With
`array_backend="jax"`, observations, rewards, done flags, telemetry, and
privileged observations stay on the selected CUDA device. The default NumPy
boundary preserves interactive compatibility and intentionally synchronizes
array leaves to the host, so it should not be used for training.

Direct `graph_mode="warp"` is the default and avoids staging copies. Explicit
`"warp_staged"` and `"warp_staged_ex"` modes can stabilize CUDA graph pointers
at the cost of device-to-device copies and extra memory; select them only after
profiling or to diagnose repeated graph capture. The unsupported MJWarp `JAX`
graph mode is not part of the public configuration.

## Tracks and terrain

The stable built-in registry contains:

- `flat_debug`: flat oval for debugging and deterministic checks
- `repaired_terrain`: the original scan with corrected physical scale and holes
  repaired
- `offroad_3d`: a distinct procedural loop with elevation, banking, roughness,
  variable target speeds, and multiple surfaces
- `rock_garden`: a non-oval technical circuit with alternating hairpins,
  substantial elevation change, washboard, ruts, off-camber terrain, and
  avoidable rocky line-choice obstacles
- `rock_garden_v2`: a separate 113-by-129 extreme variant with at least 3×
  local obstacle relief, pervasive in-road undulation, tire-diameter boulders,
  a vehicle-width bypass, and recalibrated loose-rock traction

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

### Real-world tracks

[`assets/tracks/`](assets/tracks/README.md) ships three real circuits, scaled 1:10:
`red_bull_ring`, `spa_francorchamps`, and the banked NASCAR oval
`bristol_motor_speedway`. Each has real elevation, land-cover surfaces, and a
high-resolution aerial-photo texture for the viewer. Load one by path, or set
`ROBORACER_SIM_TRACK_DIR=$PWD/assets/tracks` and use its ID:

```bash
uv run python examples/run_pure_pursuit.py --track assets/tracks/red_bull_ring --duration-seconds 240
```

### Your own map, step by step

1. **Import a map** from a coloured `.obj` (for example a ZED scan) or a
   Gaussian-splat capture (USD folder or 3DGS `.ply`; needs `uv sync --extra splat`):

   ```bash
   uv run roboracer-add-map ~/scans/mesh.obj --name my_map      # ZED/Blender meshes are Y-up
   uv run roboracer-add-map floor.obj walls.obj --name office   # stitch files in one frame
   uv run roboracer-add-map floor.obj walls.obj hallway.ply --name office   # + splat colours
   uv run roboracer-add-map ~/scans/hallway --name hallway      # USD Gaussian splats
   ```

   Or click **+ Add Custom Map** in the viewer. The map (elevation, surfaces, a
   verified route, and a photo texture) is saved in
   `~/.local/share/roboracer_sim/tracks`, which every `--track` option searches.
   Several `.obj` files that share one coordinate frame are stitched into one
   map (select them together in the pop-up); walls become solid obstacles, a
   walls-only export gets a flat floor, and hallways get a `corridor` route
   along their middle. A Gaussian splat (`.ply`/USD) of the same place, given
   with the meshes, colours the map. The up axis is detected automatically;
   use `--up`, `--units cm`, or `--route drivable|corridor` to override.

   The new map opens as a car-free preview to explore. On custom maps,
   **Erase bumps** in the viewer flattens marked debris or poles (also
   `python -m roboracer_sim.tracks.terrain_edit MAP x,y,radius`).

2. **Drive it** with the pure-pursuit baseline and record a replay:

   ```bash
   uv run python examples/run_pure_pursuit.py --track my_map --duration-seconds 60
   ```

3. **Watch it**: `uv run roboracer-viewer --root artifacts/rollouts`, then open
   http://127.0.0.1:8765 (see [web replay](#rollout-history-and-web-replay)).

4. **Edit a raceline**: double-click the reference line in the viewer. Drag
   waypoints, double-click one to delete it, double-click the line to add one,
   set the waypoint count, and **Save path** with a name. Paths are stored as
   `x,y,z` CSVs in `~/.local/share/roboracer_sim/paths/<track>/<name>.csv`
   (`ROBORACER_SIM_PATH_DIR` overrides). **Quick Load Recent Saved Paths**
   reopens one for editing.

5. **Follow the saved path** (a saved name or any CSV); laps still count on the
   track's own line, and the viewer draws the followed path in lime:

   ```bash
   uv run python examples/run_pure_pursuit.py --track my_map --path fast_line --replay-root artifacts/rollouts
   ```

These bundles are third-party-derived data under their own licences (see the
folder README). `roboracer_sim.tracks.centerline_import` builds more circuits from
TUMFTM or OpenStreetMap centre lines, `roboracer_sim.tracks.mesh_import`
stitches several scanned meshes into one map, and
`roboracer_sim.tracks.splat_import` converts Gaussian splats ([docs](docs/tracks.md)).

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
uv run roboracer-viewer prune --root artifacts/rollouts          # dry run: newest 5 runs per map kept
uv run roboracer-viewer prune --root artifacts/rollouts --yes    # delete the rest
```

The viewer selects the newest completed run, starts at frame zero, autoplays at
1× simulated time, and stops at the end unless loop is enabled. The same player
can select historical runs per map and offers seek, single-step, restart,
0.25–4× speed with smooth interpolated motion, chase/driver/orbit/top-down
cameras, a trail-length slider, overlays (reference line, followed path,
checkpoints, surfaces, sensor frustum), a **Photorealistic terrain** toggle, an
elevation profile, downloads, and cursor-synchronized metrics. Map import and
path saving are allowed only when the viewer is bound to localhost (or started
with `--allow-imports`). Vision-policy replays additionally show the current
downward depth input in a playhead-synchronized viewport; older rollouts without
recorded depth retain full playback with an explicit not-recorded state. The
packaged TypeScript/Vite bundle contains pinned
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

Device-resident RGB, depth, and RGB-D encoder/inference smoke:

```bash
uv run python -m roboracer_sim.training.vision \
  --track repaired_terrain --mode rgbd --batch-size 4 --resolution 128
```

Equivalent thin scripts live in `examples/`. See [training](docs/training.md)
for state-policy training and the pure-pursuit baseline.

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

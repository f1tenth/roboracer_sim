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

## Quick start: the main commands, step by step

Run these from the repository root. Each step's section below has the details.

1. **Install** (once):

   ```bash
   uv sync --locked --extra dev --extra viewer --extra training
   export ROBORACER_SIM_TRACK_DIR=$PWD/assets/tracks   # use the shipped tracks by ID
   ```

2. **Drive a car yourself** (keyboard teleop, opens http://127.0.0.1:8766):

   ```bash
   uv run roboracer-teleop --track bristol_motor_speedway
   uv run roboracer-teleop --track bristol_motor_speedway --lidar   # with the 2-D LiDAR
   ```

   Click the 3-D view, then **W/S** throttle and brake, **A/D** steer, **R**
   restart. **Record waypoints** saves the line you drive as a path.

3. **Import your own map** (optional): a `.obj` scan, several `.obj` files, or
   a Gaussian splat. It then works as `--track my_map` everywhere.

   ```bash
   uv run roboracer-add-map ~/scans/mesh.obj --name my_map
   ```

4. **Watch a controller drive live** (pure pursuit, Pause and Speed in the bottom bar):

   ```bash
   uv run python examples/run_pure_pursuit.py --track bristol_motor_speedway --live
   uv run python examples/run_pure_pursuit.py --track my_map --path NAME --live   # follow a saved path
   ```

5. **Race several cars** (yourself included with `--agent keyboard`):

   ```bash
   uv run python examples/race.py --track bristol_motor_speedway --agents 4
   uv run python examples/race.py --track bristol_motor_speedway \
     --agent keyboard --agent pure_pursuit --agent pure_pursuit:speed=3
   ```

6. **Record runs and replay them** in the viewer (http://127.0.0.1:8765):

   ```bash
   uv run python examples/run_pure_pursuit.py --track bristol_motor_speedway \
     --duration-seconds 60 --replay-root artifacts/rollouts
   uv run roboracer-viewer --root artifacts/rollouts
   ```

   In the viewer, **Edit Map** erases bumps and sets **friction zones**, and
   double-clicking the reference line edits and saves paths. Zones apply to
   runs started after you save them.

7. **Train** a policy (small smoke runs; raise the sizes for real training):

   ```bash
   uv run python -m roboracer_sim.training.ppo --track flat_debug --num-envs 4 --rollout-steps 32 --updates 2
   uv run python -m roboracer_sim.training.sac --track flat_debug --num-envs 4 --steps 512
   ```

8. **Test** before you commit:

   ```bash
   uv run pytest -m "not gpu and not slow"
   uv run ruff check .
   ```

The first launch of teleop, live play, a race, or training compiles the physics
(about 30–40 s) and saves it in `~/.cache/roboracer_sim/jax`; later launches on
the same machine with the same track and settings start in about 15 s. Each
machine builds its own cache, and a JAX upgrade or new flags compile once again
(`ROBORACER_SIM_JAX_CACHE=off` disables it, or set it to another folder).

Add `--lidar` to steps 2, 4, and 5 to simulate the F1TENTH-gym laser scanner
([2-D LiDAR](#2-d-lidar)); `--path NAME` takes any path saved in the viewer or
recorded with **Record waypoints**.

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
end a session early. A collision is the chassis striking terrain, or a tyre
striking a wall (terrain rising over `EpisodeConfig.wall_height`, 0.5 m, within
one cell: scanned walls, not climbable rocks) head-on. The car is off track only when all four wheels are on
off-track surfaces; with any wheel still on the track it is on track (laps,
checkpoints, and progress still count), and the reward's off-road term
penalises each wheel over the edge.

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
   Indoor (hallway) maps are levelled: slow scan drift that makes a flat floor
   rise and fall over the length of a hallway is removed from the floor, walls,
   and splats alike, while sills and bumps are kept (`--no-level-floor` keeps
   the floor as scanned; `--level-floor` levels other maps).

   The new map opens as a car-free preview to explore. On custom maps,
   **Erase bumps** in the viewer flattens marked debris or poles (also
   `python -m roboracer_sim.tracks.terrain_edit MAP x,y,radius`).

   **Friction zones** (the second tab of **Edit Map**) give parts of the track
   their own grip: drag a rectangle over the track, type its friction μ
   (ordinary track is 1.0; 0.05 to 3.0), and **Save zones**. While editing,
   each zone is tinted on the ground in its grip colour (blue low, green
   ordinary, red high) with a μ tag; click a zone or its row to select it and
   retype its μ, or remove it. A rectangle changes the track inside it and
   the ground along any waypoint path you saved for the map (Record
   waypoints, or the path editor), as far either side as the track's own
   half-width there, so a line driven off the detected track can be given its
   grip too. Walls never change, and a zone changes only grip: ground off the
   track still counts as off the track. The tint shows exactly the cells that
   change (save a new path, then reopen the panel to see it included). Each friction becomes a surface of the map, so
   the physics picks it up like any other: every control step each wheel
   samples the surface under it and its tyre friction becomes that μ, so a
   car with two wheels on a slippery patch feels the split. This holds for
   training, pure pursuit, live play, teleop, and races alike. Zones can be
   changed or cleared any time; the map keeps its surfaces from before them.
   From the command line:
   `python -m roboracer_sim.tracks.friction_zones MAP x0,y0,x1,y1,mu ...`
   (no zones clears them).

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
0.25–4× speed with smooth interpolated motion, chase, driver view (the ZED
camera's view), orbit, and top-down cameras, a trail-length slider, overlays (reference line, followed path,
checkpoints, surfaces, sensor frustum), a **Photorealistic terrain** toggle, an
elevation profile (the reference line's height, plus the height the car
actually drove, so climbs on banking show even where the centre line is level),
downloads, and cursor-synchronized metrics. Map import and
path saving are allowed only when the viewer is bound to localhost (or started
with `--allow-imports`). Vision-policy replays additionally show the current
downward depth input in a playhead-synchronized viewport; older rollouts without
recorded depth retain full playback with an explicit not-recorded state.
Every new replay (pure pursuit, PPO/SAC evaluations, recorded teleop drives)
records the depth image of the car's ZED camera (lens 0.16 m up, 70° vertical
field of view, 128×72, 0.1–10 m), rendered by MuJoCo from the physics scene
every frame (read straight from the renderer's depth buffer, not estimated
from an RGB image; it sees the physics geometry, not the splats or photo), so the depth panel plays along on every map; teleop also shows it
live. `--no-depth` (or `evaluate_policy(..., depth_camera=None)`) turns it off;
runs recorded before this have none. The
packaged TypeScript/Vite bundle contains pinned
Three.js and uPlot versions, so playback does not depend on a runtime CDN. Set
`ROBORACER_SIM_ROLLOUT_DIR` to change the default local history directory. See
[Replay integration](docs/replay.md). Older/custom replays without the vehicle
asset or joint fields remain compatible and use the viewer's rigid fallback.

### Live keyboard teleop

Drive the car yourself on any track and watch it live in the same viewer:

```bash
uv run roboracer-teleop --track bristol_motor_speedway        # opens http://127.0.0.1:8766
uv run roboracer-teleop --track hallwaytest --max-speed 3      # any built-in, asset, or custom map
```

Click the 3-D view, then drive with **W/↑** accelerate, **S/↓** brake then
reverse, **A/D** or **←/→** steer, **Space** brake hard, and **R** restart at
the start line. The physics runs in real time on your machine; the page only
sends keys and draws the frames it receives, so every camera (chase, driver view,
orbit, top-down) and the photorealistic splats work live. The page plays
the streamed frames on the simulation clock, a few frames behind, so motion
stays smooth. Inputs ramp smoothly, and a steering assist limits cornering to
8 m/s² at speed so a held key does not roll the 1/10 car
(`--no-steering-assist` allows full lock at any speed). Driving off the track
is allowed; a rollover or crash restarts at the start line.

**Place the car anywhere** (like RViz's 2-D pose estimate): double-click the
car and it lifts and follows the cursor over the map. Click to drop it there
with its current heading, or press, drag toward where it should face (an
arrow and a live **yaw** readout show it), and release; **Esc** cancels. Yaw is
measured against the track: 0° points forward along it, and by the right-hand
rule about the up axis positive turns left (counter-clockwise), negative right. The sim resets the car at exactly that point, tilted
to the ground (banking included) and resting on its tires; on or off the
track both work. Like a restart, placing ends any running recording.

Two buttons in the top bar record only when you ask:

- **● Record drive** saves the drive as a normal replay run in
  `artifacts/rollouts` (`--replay-root` to change, `--record` to start
  recording at launch) for review in `roboracer-viewer`.
- **Record waypoints** counts down 3-2-1, then samples your trajectory every
  0.15 m (`--waypoint-spacing`) until **■ Stop waypoint record**. The CSV
  (`x_m,y_m,z_m,speed_mps,time_s`) is saved with the viewer's saved paths in
  `~/.local/share/roboracer_sim/paths/<track>/teleop_<date>_<time>.csv`
  (`--path-root` to change), and the race engineer confirms its name and file.
  Pure pursuit follows it, including the recorded speeds, by name or file:

  ```bash
  uv run python examples/run_pure_pursuit.py --track assets/tracks/bristol_motor_speedway \
    --path teleop_20261119_175859 --authored-speed-scale 1.0
  ```

  Drive a full lap before stopping: controllers treat the waypoints as a
  closed loop. A crash or restart also stops and saves both recordings.

The physics runs on the CPU by default (`--device gpu` to change): one car
steps in about 10 ms either way, and the CPU keeps a steady 50 Hz while the
browser uses the GPU to draw the splats. The target speed never leads the car's
real speed by more than 1 m/s and releasing the throttle stops pushing at once,
so the car answers keys within a frame or two.

Other options: `--reverse-speed`, `--port`, `--host`, `--no-browser`, `--no-depth`.

### Live play of a policy

Watch a controller drive live instead of recording a replay first:

```bash
uv run python examples/run_pure_pursuit.py --track bristol_motor_speedway --live
uv run python examples/run_pure_pursuit.py --track hallwaytest --live --rate 4
uv run python examples/run_pure_pursuit.py --track my_map --path fast_line --live --rate max
```

The page opens in live mode with the policy driving. The bar at the bottom has
**⏸ Pause / ▶ Resume** (or **Space**), a **Speed** menu (0.25×–8×, or **∞ max**
to run as fast as the machine can), and the real-time factor the sim actually
achieves, in red while it is below the requested speed. The side panel's
speed, error, and reward charts scroll live over the last 30 s of the car
you follow. The page plays at that achieved pace, so the car moves smoothly even
when a requested speed is beyond what the machine can step: one car's physics
step takes about 5–10 ms, so expect roughly 2–3× at most. **R** restarts and double-clicking the car places it anywhere, so you
can watch the controller recover. **● Record run** saves what you watch as a
normal replay (`--record` from the start), and **Record waypoints** works as in
teleop. Other options: `--port` (8766), `--device gpu`, `--no-browser`,
`--no-depth`; a live episode lasts an hour (`--duration-seconds`) before it
restarts. Your own controller can do the same:

```python
from roboracer_sim.replay.teleop import TeleopSession, serve_live

session = TeleopSession(env=env, policy=policy, policy_name="my controller", rate=1.0)
serve_live(session)  # policy(params, observation, state) -> physical action
```

### Multi-agent racing

Race several cars on one track. They share one physics world, so they push,
block, and bump each other; each keeps its own laps, checkpoints, off-track
time, and termination, exactly as a single car would, so any single-car
controller can drive any car:

```bash
uv run python examples/race.py --track bristol_motor_speedway --agents 4
uv run python examples/race.py --track hallwaytest \
  --agent keyboard --agent pure_pursuit --agent pure_pursuit:speed=3
uv run python examples/race.py --track bristol_motor_speedway \
  --agent pure_pursuit:speed=6 --agent pure_pursuit:speed=5,lane=0.4 \
  --agent ppo:checkpoint=examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7
uv run python examples/race.py --track bristol_motor_speedway --agents 3 \
  --record-only --duration-seconds 60      # no viewer: save one replay, fast
```

Give one `--agent` per car, or `--agents N --controller KIND` for N alike
(any `--agent` then replaces the first ones). Controllers:

| `--agent`                                        | drives with                                   |
| ------------------------------------------------ | --------------------------------------------- |
| `pure_pursuit[:path=NAME,speed=6,lane=0.3,lookahead=0.6]` | the pure-pursuit baseline; `lane` (m, + left) offsets its line; `path` is a line you saved for that map in the path editor (or a CSV file) |
| `ppo:checkpoint=DIR`                             | a trained PPO checkpoint, in its own training settings |
| `keyboard[:speed=5]`                             | you, with the teleop keys (one car)          |
| `python:module_or_file.py:function`             | your own: `function(env)` returns `policy(params, observation, state)` |
| `idle`                                           | a parked car                                  |

Pure-pursuit cars without a lane spread across the track so they can pass
each other, and every car starts in its own lane on a staggered grid. The car
the page follows first (yours, else car 1) starts at the back, so the chase
camera has the whole field in view from the first frame. The live
page draws every car in its colour with a name tag; the chips above the bottom
bar show each car's lap and speed, and clicking one makes the camera,
telemetry, and depth image follow it. Pause, speed (up to ∞ max), **● Record
run**, waypoints, **R** (everyone back to the grid), and double-clicking any
car to place it work as in live play. Several tabs can watch one race; keys
held in any of them drive your car, so a tab left open in the background never
cancels them, and a tab left open from an earlier run reloads onto the new one. A bump between cars is reported but the
cars race on (`--contact-ends-run` makes it end both runs, like hitting a
wall); a car whose run ends restarts on the nearest free grid slot. Recorded
races replay every car in `roboracer-viewer`, with the same chips to follow
any of them (the depth image is car 1's).

Physics for all cars runs in MuJoCo's C engine; each car's laps, reward, and
lidar run in JAX from the C world's own kinematics and contacts. A 4-car race
steps in about 4 ms per 20 ms control interval on a desktop CPU (about 3×
real time at ∞ max, 2.4× with lidar), with results identical to re-running
MJX's collision detection per car.

From Python, `roboracer_sim.multi.MultiCarWorld(envs)` steps the shared world
(`reset()`, `step(actions)`, `place(car, x, y, yaw)`), and
`roboracer_sim.replay.race.RaceSession` serves it live.

### 2-D LiDAR

A planar laser scanner, simulated exactly as the
[F1TENTH gym](https://github.com/f1tenth/f1tenth_gym) does
(`laser_models.py`'s `ScanSimulator2D`): each beam ray-marches over a distance
transform of an occupancy map; beams run from -fov/2 to +fov/2 in
`num_beams - 1` equal steps through the gym's 2000-entry angle table; ranges
are capped at the maximum range; and N(0, 0.01 m) noise is added, unclipped.
One refinement is on by default: the gym's march stops wherever it lands
inside a wall cell, up to a cell deep, which scatters a straight wall into a
ripple a cell wide; here each beam ends where it entered that cell, so walls
read as their faces (`--lidar-gym-exact`, or `LidarConfig(surface_hits=False)`,
reproduces the gym beam for beam).
Walls come from the map's terrain cells (8 cm on imported maps), so a
scanned wall that runs slightly off the grid, or has a one-cell bump, shows a
one-cell step in the scan, exactly where the car's physics meets it too.
In races each scan is also cut short by the other cars: by default where the
beam meets the car's own meshes at the scanner's height (MuJoCo's native
`mj_multiRay` against each car's posed parts), so a car reads as its outline at
that height rather than a rectangle; with `--lidar-gym-exact`, by the gym's
footprint rectangles. The occupancy map is the track's terrain: a cell is an obstacle
when it rises more than `obstacle_height` (0.1 m) above its neighbours, so
walls, barriers, and posts show up, and the scan follows the car over hills.
It is off unless you ask for it:

```bash
uv run python examples/run_pure_pursuit.py --track hallwaytest --live --lidar
uv run roboracer-teleop --track hallwaytest --lidar
uv run python examples/race.py --track bristol_motor_speedway --agents 3 --lidar
uv run python examples/run_pure_pursuit.py --track my_map --lidar --lidar-preset sick_tim5xx
```

`f1tenth` (default) is the gym's scanner: 1080 beams over 4.7 rad (269
degrees), 30 m. `sick_tim5xx` uses the SICK TiM5xx's 270-degree view (the
-135..+135 degree span of SICK's `sick_scan_xd` driver); set `--lidar-beams`,
`--lidar-range`, and `--lidar-noise` to match your unit's datasheet. The
viewer draws the returns as a coloured point cloud (**Overlays → LiDAR scan**)
and a top-down scan panel beside the depth image, for replays and live play.
Recorded runs keep every frame's `lidar_scan` (metres) and `lidar_pose`
(world x, y, heading, z) for offline use. From Python,
`EnvConfig(lidar=LidarConfig(enabled=True))` puts each step's scan in
`info.lidar_scan`; `in_observation=True` also appends it (divided by the
maximum range) to the state observation for training.

Why not MuJoCo's own ray casting? Its native options were measured on the same
maps (hallway, per scan or image):

| | here | MuJoCo native |
| --- | --- | --- |
| lidar | 0.3 ms, distance-transform march (JAX) | 300 ms `mj_multiRay` on the terrain, 3 ms on the walls alone (2.7 ms as one BVH mesh), 540 ms `mjx.ray`, 0.2 ms MuJoCo Warp on the GPU |
| depth | 0.4 ms, MuJoCo's OpenGL depth render | 430 ms, a `rangefinder` sensor on the camera |

The native depth matches the rendered image to within 1 cm on 99.9% of pixels,
and the refined lidar matches native rays on the walls to within 2 cm on most
beams, so the faster paths stay. In races the depth image shows the other cars
as the car itself, every part posed from that car's joints (wheels steer,
bounce, and spin), not as boxes.

There is no localization: controllers read the car's exact pose from the
physics. The lidar and depth camera are there for policies, or for your own
estimator (for example a particle filter over the scan and the map).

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

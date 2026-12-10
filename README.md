# RoboRacer Sim

A MuJoCo racing simulator for 1/10-scale cars, with a JAX/MJX training API and
a browser viewer.

**What it has**

- **Physics**: MuJoCo/MJX car with steering, suspension, and per-wheel tyre
  friction from the surface under each wheel; laps, checkpoints, rewards.
- **Tracks**: built-in test tracks, three real circuits at 1:10 (Red Bull Ring,
  Spa, Bristol), and your own maps imported from `.obj` scans or Gaussian splats.
- **Map editing**: erase bumps, paint friction zones, draw and save racing lines.
- **Live modes**: drive with the keyboard, watch a controller drive, or race
  several cars that can bump each other.
- **Sensors**: F1TENTH-gym 2-D lidar and a depth camera (both optional).
- **Viewer**: replays and live sessions in 3-D (chase, driver, orbit, top-down
  cameras, photorealistic splats), with telemetry charts.
- **Training**: PPO and SAC examples, batched MJX worlds, MJX-Warp vision batches.

## Install

**Linux / macOS**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # install uv (once), then open a new terminal
git clone -b v0.1 https://github.com/f1tenth/roboracer_sim.git && cd roboracer_sim && uv sync
uv run roboracer-teleop --track bristol_motor_speedway
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # install uv (once), then open a new terminal
git clone -b v0.1 https://github.com/f1tenth/roboracer_sim.git; cd roboracer_sim; uv sync
uv run roboracer-teleop --track bristol_motor_speedway
```

`uv sync` installs the simulator, viewer, training and test tools (Python 3.13 is
fetched automatically), and the circuits in `assets/tracks` work by name. Runs on
the CPU on Linux, macOS and Windows; optional `uv sync --extra cuda` (Linux +
NVIDIA GPU) and `--extra splat` (Gaussian-splat import). The first launch compiles
the physics (~30–40 s); later launches take ~15 s.

## Quick start

| I want to… | Command |
| --- | --- |
| Drive a car myself | `uv run roboracer-teleop --track bristol_motor_speedway` |
| Watch pure pursuit drive live | `uv run python examples/run_pure_pursuit.py --track bristol_motor_speedway --live` |
| Race 4 cars | `uv run python examples/race.py --track bristol_motor_speedway --agents 4` |
| Race against controllers myself | `uv run python examples/race.py --track bristol_motor_speedway --agent keyboard --agent pure_pursuit --agent pure_pursuit:speed=3` |
| Record a run | `uv run python examples/run_pure_pursuit.py --track bristol_motor_speedway --duration-seconds 60` |
| Watch saved runs | `uv run roboracer-viewer --root artifacts/rollouts` → http://127.0.0.1:8765 |
| Import my own map | `uv run roboracer-add-map ~/scans/mesh.obj --name my_map` |
| Follow a saved line | add `--path NAME` to pure pursuit (or `pure_pursuit:path=NAME` in a race) |
| Turn on the lidar | add `--lidar` to any of the live commands above |
| Train | `uv run python -m roboracer_sim.training.ppo --track flat_debug --num-envs 4 --rollout-steps 32 --updates 2` |

Live sessions open at http://127.0.0.1:8766. The first launch compiles the
physics (30–40 s) and caches it in `~/.cache/roboracer_sim/jax`, so later
launches start in about 15 s (`ROBORACER_SIM_JAX_CACHE=off` disables the cache).

## Live sessions

All three share one page: click the 3-D view for keys, double-click a car to
place it anywhere (drag to set its heading), **R** restarts.

**Teleop** (`roboracer-teleop`): **W/S** throttle and brake/reverse, **A/D**
steer, **Space** brake. **Top speed** and **Steering sensitivity** boxes in the
live bar (or **−/+** and **[/]**) tune the car as you drive: top speed in 0.5 m/s
steps up to 10 m/s, sensitivity 0.25×–2×. A steering assist stops a held key
from rolling the car (`--no-steering-assist` turns it off). Options: `--max-speed`, `--lidar`,
`--no-depth`, `--port`, `--no-browser`.

**Live play** (`run_pure_pursuit.py --live`): the bottom bar has **Pause**
(Space), **Speed** (0.25×–8× or ∞ max), and the achieved real-time factor (red
while below the speed you picked).

**Races** (`examples/race.py`): every car shares one physics world, keeps its
own laps and penalties, and starts on a staggered grid. Click a car's chip to
follow it. A car that crashes goes back to the grid.

| `--agent` | Drives with |
| --- | --- |
| `pure_pursuit[:path=NAME,speed=6,lane=0.3,lookahead=0.6]` | pure pursuit (`lane` offsets its line, metres left) |
| `ppo:checkpoint=DIR` | a trained PPO checkpoint |
| `keyboard[:speed=5]` | you |
| `python:file.py:function` | your own: `function(env)` returns `policy(params, observation, state)` |
| `idle` | a parked car |

Use `--agents N` for N pure-pursuit cars, `--record-only` to save a replay
without the viewer, and `--contact-ends-run` to end runs on car contact.

**Recording**: **● Record** saves what you watch as a replay; **Record
waypoints** saves the line you drive (with speeds) as a path CSV that pure
pursuit can follow by name.

## Tracks and maps

- Built in: `flat_debug`, `repaired_terrain`, `offroad_3d`, `rock_garden`, `rock_garden_v2`.
- Real circuits in [`assets/tracks/`](assets/tracks/README.md): `red_bull_ring`,
  `spa_francorchamps`, `bristol_motor_speedway` (real elevation, banking, aerial photo).
- Your own maps:

  ```bash
  uv run roboracer-add-map ~/scans/mesh.obj --name my_map              # one scan
  uv run roboracer-add-map floor.obj walls.obj --name office           # several files, one frame
  uv run roboracer-add-map floor.obj walls.obj hallway.ply --name office   # coloured by splats
  uv run roboracer-add-map ~/scans/hallway --name hallway              # USD Gaussian splats
  ```

  Or use **+ Add Custom Map** in the viewer. Maps are saved in
  `~/.local/share/roboracer_sim/tracks` and then work as `--track my_map`
  everywhere. Walls become obstacles, hallways get a route down the middle, and
  scan drift is levelled out of indoor floors (`--up`, `--units`, `--route`,
  `--no-level-floor` override).

**Editing in the viewer** (custom maps):

- **Edit Map → Erase bumps**: flatten debris or poles.
- **Edit Map → Friction zones**: drag a rectangle, type its grip μ (1.0 is
  normal, 0.05–3.0). Each wheel feels the zone it is on, in every mode.
- **Racing lines**: double-click the reference line to edit waypoints, then
  **Save path**. Paths live in `~/.local/share/roboracer_sim/paths/<track>/`.

**Trackside assets** (any map, built-in ones too): **Edit Map → Assets** has
20 props: three trees, RoboRacer flags (purple, white) and banners (black,
white), a timing tower, a five-light start gantry, red and white tyre stacks
(1, 2, 3), concrete and metal barriers, a cone, and 3- and 5-step stairs. Click
one, then click the map to place it (drag to aim), or drag its card onto the
map; drag placed props to move them, **Q/E** turn, **Del** removes. They save
per map in `~/.local/share/roboracer_sim/props` and are solid wherever the map
is used (teleop, races, training) as a few collision boxes each, which the
lidar sees too (`TrackConfig(props=False)` leaves them out). In teleop, **Make
solid now** rebuilds the running sim with them. The meshes are generated by
`python -m roboracer_sim.props.build_assets`.

Command-line versions: `python -m roboracer_sim.tracks.terrain_edit MAP x,y,r`
and `python -m roboracer_sim.tracks.friction_zones MAP x0,y0,x1,y1,mu`.
See [Track bundles](docs/tracks.md) for the format.

## Sensors

**2-D lidar** (`--lidar`): the [F1TENTH gym](https://github.com/f1tenth/f1tenth_gym)
scan model. Each beam marches across a distance map of the walls; 1080 beams
over 269°, 30 m, 1 cm noise. Two changes from the gym, both on by default:
beams stop on the wall's face (the gym stops up to a cell inside it), and other
cars are hit as their real 3-D shape using MuJoCo's ray casting (the gym uses a
rectangle). `--lidar-gym-exact` restores the gym exactly. `--lidar-preset
sick_tim5xx`, `--lidar-beams`, `--lidar-range`, `--lidar-noise` match other units.

**Depth camera**: a 128×72 depth image (0.1–10 m) from the car's ZED camera,
rendered by MuJoCo's OpenGL renderer, read straight from its depth buffer.
It sees the physics world (ground, walls, other cars as their real meshes),
not the photo or splats. Recorded every frame; `--no-depth` turns it off.

The viewer shows the lidar as a point cloud (**Overlays → LiDAR scan**) and a
top-down panel, next to the depth image. In Python, `info.lidar_scan` holds
each step's scan; `LidarConfig(in_observation=True)` adds it to the observation.
There is no localization: controllers get the exact pose from the physics.

## Viewer

```bash
uv run roboracer-viewer --root artifacts/rollouts                 # http://127.0.0.1:8765
uv run roboracer-viewer prune --root artifacts/rollouts --yes     # keep the newest 5 runs per map
```

Pick a map and run, then play, seek, step, change speed (0.25–4×), switch
cameras, toggle overlays (reference line, path, checkpoints, surfaces, lidar),
and read synced charts and telemetry. Map import and editing are allowed on
localhost only (or with `--allow-imports`). See [Replay](docs/replay.md).

## Python API

```python
import jax, jax.numpy as jnp
from roboracer_sim import EnvConfig, TrackConfig, make

env = make(EnvConfig(track=TrackConfig(track="offroad_3d")))
key = jax.random.key(0)
observation, state = env.reset(key)
observation, state, reward, done, info = env.step(key, state, jnp.array([0.0, 0.5]))

# Batched: jax.jit(jax.vmap(env.reset)), jax.jit(jax.vmap(env.step))
```

- Actions: `[steering, target speed]` in `[-1, 1]` (±0.38 rad, −2 to 5 m/s), or
  physical units with `ActionConfig(mode="physical")`.
- Control runs at 50 Hz (2 ms physics, 10 substeps). Episodes end on collision,
  rollover, invalid state, or sustained off-track driving (all four wheels off).
- `AutoResetWrapper(env)` adds training autoreset and keeps the terminal step.
- Image observations (`ObservationConfig(mode="rgb" | "depth" | "rgbd")`) use the
  MJX-Warp batch backend (NVIDIA only).

Multi-car: `roboracer_sim.multi.MultiCarWorld(envs)` with `reset()`,
`step(actions)`, `place(car, x, y, yaw)`.

## Training

```bash
uv run python -m roboracer_sim.training.ppo --track flat_debug --num-envs 4 --rollout-steps 32 --updates 2
uv run python -m roboracer_sim.training.sac --track flat_debug --num-envs 4 --steps 512
uv run python -m roboracer_sim.training.vision --track repaired_terrain --mode rgbd --batch-size 4
```

These are small runnable examples. A trained reference checkpoint is in
[`examples/pretrained/`](examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7/README.md).
See [Training](docs/training.md).

## Tests and containers

```bash
uv run pytest -m "not gpu and not slow"
uv run ruff check .
cd src/roboracer_sim/replay/frontend && npm ci && npm run build && npm test

docker build -t roboracer-sim . && docker run --rm -p 8000:8000 \
  -v "$PWD/artifacts/rollouts:/data/rollouts:ro" roboracer-sim
```

Add `--build-arg 'ROBORACER_EXTRAS=--extra training --extra viewer --extra cuda'`
and `--gpus all` for a CUDA image. See [Architecture](docs/architecture.md).

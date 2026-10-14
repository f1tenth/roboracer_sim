# Replay integration

## Storage contract

`RolloutWriter` captures one completed control-frequency run. Its first frame
fixes the numeric field schema; all later frames must preserve field names,
shapes, and dtypes. Standard viewer fields include:

- `position[3]`, `orientation[4]` in MuJoCo XYZ/wxyz, and velocity;
- actual joint qpos in `steering_angles[2]` (FL, FR),
  `suspension_displacements[4]` (FL, FR, BL, BR), and `wheel_angles[4]`
  (FL, FR, BL, BR), in radians/metres as appropriate;
- `action[2]`, scalar reward, and named reward components;
- projected, physical, and reward-credited progress; continuity validity;
- lateral/vertical and heading/pitch error, track/target speed, slip, off-road
  wheel fraction, and surface ID/physics;
- lap count and current/last/best lap time;
- collision, rollover, and off-road event flags.
- optional `depth[H,W]` policy-camera input, stored as normalized `float16` for
  vision-policy evaluation rollouts.

Arbitrary additional numeric fields are retained. Frames are stored as
compressed `chunks/frames-NNNNNN.npz`. A run contains:

- `manifest.json`: schema/run identity, complete status, timestamp, exact track
  identity/hash, policy, seed, timestep, field schema, chunks, assets, and config;
- `summary.json`: return, distance, laps/times, event totals, duration, and reason;
- `assets/`: optional run-local GLB, texture, or geometry snapshots. Track
  snapshots include both the immutable albedo terrain and a geometry-matched,
  surface-label-colored GLB used by the viewer overlay. Evaluator-produced runs
  also include `vehicle/vehicle.glb`, derived from the packaged MJCF and retaining
  its named body/joint hierarchy, authored chassis and suspension STL meshes,
  and MJCF wheel geometry. `config.viewer.vehicle_asset` points to that immutable
  run-local vehicle snapshot.

Custom recorders can create the same conventional asset and viewer entry with
`snapshot_vehicle_asset(writer, model)`. The default snapshot path is
`vehicle/vehicle.glb`.

All data is written beneath a hidden sibling directory. Finalization fsyncs
metadata and atomically renames it to the immutable completed-run ID. Discovery
ignores hidden, partial, corrupt, and unsupported-schema directories. A writer
never reopens or overwrites a completed run.

`RolloutStore` offers `list_runs(track_id=...)`, `latest(track_id=...)`, `get()`,
`load_chunk()`, and asset lookup. The default root is
`~/.local/share/roboracer_sim/rollouts`; override it with
`ROBORACER_SIM_ROLLOUT_DIR` or an explicit constructor/server argument.

## Local server

Install the `viewer` extra and run:

```bash
uv run roboracer-viewer --root artifacts/rollouts
# Open http://127.0.0.1:8765
```

The local defaults are `127.0.0.1:8765`. The container explicitly binds
`0.0.0.0:8000`, matching its exposed and published port. The REST surface is
read-only:

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | readiness and read-only status |
| `GET /api/tracks` | maps represented in completed history |
| `GET /api/runs` | newest-first discovery, filtering, and pagination |
| `GET /api/runs/latest` | latest completed run, optionally by track |
| `GET /api/runs/{id}/manifest` | immutable schema/config metadata |
| `GET /api/runs/{id}/summary` | compact completed-run metrics |
| `GET /api/runs/{id}/chunks/{index}` | lazy JSON or compressed NPZ frames |
| `GET /api/runs/{id}/chunks/{index}/depth` | lazy browser-ready binary depth frames |
| `GET /api/runs/{id}/assets/{path}` | hash-indexed run-local assets |
| `GET /api/runs/{id}/download` | self-contained ZIP export |

## Player behavior

The initial list is newest-first, so with no `?run=` selection the newest
completed rollout is selected. Each load resets to frame zero, speed 1×, loop
off, and autoplay on when the run has more than one frame. Playback uses the
recorded timestep as simulated time and stops on the last frame. Enabling loop
wraps the playhead explicitly.

The UI supports historical and map-filtered selection, play/pause, restart,
forward/back single-step, scrub, 0.25/0.5/1/2/4× speed, chase/driver/orbit/top
cameras, trail length, reference/checkpoint/surface/sensor overlays, and ZIP
download. Chase mode is interactive while it follows the vehicle: left-drag
orbits around the car, right-drag pans, and the mouse wheel or a pinch gesture
zooms; the resulting camera rig remains vehicle-relative during playback.
Depth-enabled vision rollouts also show the current policy-camera
channel at the playhead using the camera's native recorded resolution. The
browser receives exact policy-normalized values, applies a fixed warm-near to
cool-far Turbo map, and shows a five-tick optical-axis depth colorbar in metres.
Depth chunks are cached and prefetched independently of telemetry; legacy and
state-only runs remain playable and show an explicit
`Depth input was not recorded` message. The Surface toggle blends the categorical `SurfaceMaterial.color_rgb`
layer above the base terrain; it never hides the terrain itself. Metric cards
and uPlot charts read the same lazily loaded chunk and cursor as the Three.js
scene. The trail reuses one persistent buffer geometry.

When `config.viewer.vehicle_asset` is present, Three.js loads the raw MuJoCo
Z-up GLB, converts its coordinate frame once, and replaces the simple fallback
car only after the asset loads successfully. Named MJCF joint nodes carry their
joint axis and type. On every frame the player applies the recorded front
steering angles, four suspension slide displacements, and four wheel angles to
those nodes, preserving the nested suspension/steering/wheel motion. Runs that
predate these fields remain playable with a rigid vehicle pose.

Live WebSocket following, hosted multi-user access, and remote experiment-store
history are deliberately outside this release.

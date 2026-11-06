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
`0.0.0.0:8000`, matching its exposed and published port. Replay endpoints are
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

## Run history and retention

The viewer reads runs from the rollout root on the machine that runs
`roboracer-viewer`; browsers only display that server's list. Anyone opening
the same server URL sees the same runs, and a different machine or `--root`
has its own history. Completed runs are immutable and are never deleted
automatically.

The **Map** list shows each map's run count and opens on the newest run's
map. The **Historical rollout** list shows the newest 5 runs of each map
(older runs stay on disk) and groups them by track build:
the content hash, which changes whenever a track is rebuilt even when its ID
and version stay the same. "All maps" groups by map instead.

To keep the store small, prune old runs explicitly. It is a dry run unless
`--yes` is given:

```bash
uv run roboracer-viewer prune --root artifacts/rollouts --keep 5        # list only
uv run roboracer-viewer prune --root artifacts/rollouts --keep 5 --yes  # delete
```

## Adding a custom map from the browser

When the server listens on loopback (the default `127.0.0.1`), the top bar
shows **+ Add Custom Map**. In the pop-up:

1. Choose a coloured `.obj` mesh. The map name is filled in from the file
   name and can be edited.
2. Choose the up axis, units, and route mode.
3. Press **Create map**. A progress bar follows the upload and each
   `roboracer-add-map` stage.
4. When it finishes, the new map opens in the viewer with the car at the start
   line. The pop-up shows the `--track <name>` to use in examples.

Uploads are at most 1 GiB and are converted one at a time in a separate
process. Network-facing servers (for example the container's `0.0.0.0`)
disable the panel unless started with `--allow-imports`; `--no-imports`
disables it everywhere.

| Endpoint | Purpose |
| --- | --- |
| `POST /api/maps/import?name=…&up=y\|z&units=m\|cm\|mm&route=auto\|path-colour\|drivable&unique=true` | upload the raw `.obj` body and start a job |
| `GET /api/maps/import/{job_id}` | job stage and progress |
| `GET /api/maps` | custom maps and their latest run |
| `POST /api/maps/{track_id}/preview` | record a map-preview run |

## Editing a raceline or centre line

**Double-click the centre line** in the 3D view to start editing it. Playback
pauses and a **Path editor** panel opens on the left:

- **Waypoints across the path** respaces the loop to that many evenly spaced
  waypoints along a smooth curve through the current shape. Editing starts at
  about one waypoint per 2 m, between 12 and 150.
- **Drag** a waypoint to move it. It follows the terrain surface.
- **Double-click** a waypoint to delete it, or the path between waypoints to
  insert one.
- **Save as** stores the loop with a name, as a *Raceline* or *Centerline*,
  for the run's track. Saved paths can be reopened from the panel.
- **Done** or `Esc` leaves edit mode; **Reset to centre line** starts over.

Paths are saved as `~/.local/share/roboracer_sim/paths/<track>/<name>.csv`
(`x,y,z` rows; `ROBORACER_SIM_PATH_DIR` overrides the folder) with a JSON
summary. That is the same format `roboracer-add-map --route` reads.
Saving is available on local servers (the same rule as map uploads):
`POST /api/tracks/{track}/paths`, `GET /api/tracks/{track}/paths`, and
`GET /api/tracks/{track}/paths/{name}`.

## Scene and telemetry extras

- **Smooth playback** blends the car's pose between recorded frames on every
  rendered frame. Wheel spin shown on screen is limited to a steady rate per
  rendered frame, so 2× and 4× playback stay smooth instead of strobing.
- **Trail** (scene toolbar slider) draws the car's driven path behind it, as
  a share of the whole run; 0 hides it.
- **Photorealistic terrain** (scene toolbar switch, on by default and remembered per
  browser) drapes the run's `albedo.png` over the terrain. Imported tracks
  ship aerial or scan imagery finer than the heightfield grid. Switched off,
  the terrain shows one colour per grid cell. Vertex colours are decoded from
  sRGB, so both views show true colours.
- **Elevation profile** (telemetry panel, below Speed) plots reference-line
  height against lap distance. It marks the car using recorded `progress`,
  falling back to the nearest point to `position`. It highlights the next 12 %
  of the lap (5–40 m). The readout shows the current height and grade.

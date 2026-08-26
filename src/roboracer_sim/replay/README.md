# RoboRacer replay format

Each completed run is an immutable directory named by `run_id`. Writers stage data
in a hidden sibling directory and publish with one atomic rename after
`manifest.json` and `summary.json` have been flushed. Discovery ignores hidden,
partial, corrupt, and unsupported-version directories.

Frame arrays are stored in `chunks/frames-NNNNNN.npz`. The first frame fixes the
numeric field schema. The viewer recognizes these standard fields while preserving
any additional numeric arrays:

| Field | Per-frame shape | Meaning |
| --- | --- | --- |
| `position` | `(3,)` | MuJoCo world XYZ position |
| `orientation` | `(4,)` | MuJoCo WXYZ quaternion |
| `linear_velocity` | `(3,)` | World velocity |
| `steering_angles` | `(2,)` | Actual front steering-joint positions in radians, ordered FL, FR |
| `suspension_displacements` | `(4,)` | Actual suspension slide positions in metres, ordered FL, FR, BL, BR |
| `wheel_angles` | `(4,)` | Actual wheel-hinge positions in radians, ordered FL, FR, BL, BR |
| `action` | `(2,)` | Steering and speed/throttle action |
| `reward` | scalar | Total reward |
| `reward_components` | `(K,)` | Components named by `config.reward_component_names` |
| `progress`, `lateral_error`, `heading_error`, `slip` | scalar | Racing metrics |
| `surface` / `surface_id` | scalar integer | Surface class |
| `lap_count`, lap-time fields | scalar | Lap state |
| `collision`, `rollover`, `offroad` | scalar bool | Event flags |

Use `RolloutStore.create_writer(...)`, call `append(...)` at control frequency,
then call `finalize(...)`. A run may snapshot GLB, textures, or JSON geometry with
`add_asset`; these are hash-indexed in the manifest and served only from that run.
`snapshot_track_assets(writer, track)` snapshots a `TrackSpec`'s generated terrain,
albedo, compact reference/checkpoint metadata, and source manifest at conventional
paths that the viewer discovers automatically.

Evaluator-produced runs also contain `vehicle/vehicle.glb`, derived from the
packaged `models/vehicle.xml`. It preserves the named MJCF body/joint hierarchy,
the authored chassis and suspension STL geometry, and the MJCF wheel visuals;
`config.viewer.vehicle_asset` identifies the run-local snapshot. Programmatic
recorders can add the same asset with `snapshot_vehicle_asset(writer, model)`.
The GLB joint nodes carry their MJCF joint axis and type, so the viewer can apply
`steering_angles`, `suspension_displacements`, and `wheel_angles` directly at
each replay frame. These values are the simulated joint qpos values, not the
steering or speed command. The asset remains in raw MuJoCo Z-up coordinates and
is converted once when loaded by Three.js.

Older or custom runs may omit the vehicle asset or articulation fields. The
viewer keeps its simple rigid fallback car in that case; a successfully loaded
MJCF-derived asset replaces the fallback.

The browser source is a pinned TypeScript/Vite project in `frontend/`. Rebuild the
packaged, offline-capable files served by FastAPI with `cd frontend && npm ci &&
npm run build`.

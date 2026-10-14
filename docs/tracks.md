# Track integration

## Selecting a track

All consumers use the same immutable `TrackSpec`: MuJoCo scene generation, MJX
and Warp task logic, replay identity/assets, and the browser coordinate boundary.

```python
from pathlib import Path

from roboracer_sim import EnvConfig, TrackConfig, load_track, make

# Stable package ID
package_env = make(EnvConfig(track=TrackConfig(track="offroad_3d")))

# Exact external directory or manifest.toml
spec = load_track(Path("/srv/tracks/enduro_loop/manifest.toml"))
path_env = make(EnvConfig(track=TrackConfig(track=spec)))


# Programmatically supplied materialized TrackSpec
def build_env(track_spec):
    return make(EnvConfig(track=TrackConfig(track=track_spec)))
```

For registry lookup, set `ROBORACER_SIM_TRACK_DIR` to one or more roots separated
by the platform path separator, or pass `TrackConfig.search_paths`. Explicit
search paths take priority over the environment. Packaged IDs cannot be shadowed;
passing an exact path still loads exactly that bundle.

## Schema-v1 bundle

A bundle contains `manifest.toml` and either asset paths or a deterministic
generator declaration. The manifest validates:

- right-handed, Z-up, metre units and wxyz quaternions;
- physical XYZ bounds and heightfield grid shape;
- contiguous surface IDs with traction, rolling resistance, off-track state,
  and display color;
- one closed 3D reference line with left/right widths and target speeds;
- a directed road-aligned start gate, sorted directed checkpoints, and one or
  more road-aligned spawns;
- browser assets and declared SHA-256 hashes where supplied.

Asset-backed bundles use heightfield, RGB albedo, surface-label, and reference
line files. The reference `.npz` uses `points`, `widths`, and `target_speeds`;
CSV rows use `x,y,z,left_width,right_width,target_speed`. Paths cannot escape the
bundle directory. `load_track()` returns copied, validated, read-only arrays and
a computed content hash.

Loading derives a terrain-anchored road frame for every reference segment. Its
axes are tangent `T`, track-left `L`, and road-up `U`, with `T × L = U`.
Heightfield normals are sampled and circularly smoothed before being projected
orthogonal to the 3D tangent; a parallel-transport fallback handles degenerate
hints without Frenet-frame flips. The resulting `ReferenceLine.tangents`,
`.lateral_axes`, and `.up_axes` include the closed seam and are read-only.

Manifest gates default to the frame at `reference_fraction`: the directed plane
normal is `T`, and its finite width/height use `L`/`U`. Explicit `normal`,
`lateral_axis`, and `up_axis` values remain available. Generated spawn
quaternions align vehicle +X/+Y/+Z with `T`/`L`/`U`; their vertical position is
adjusted against four nominal wheel-footprint height samples so no tire begins
inside terrain and one starts at the small contact margin.

The coordinate convention deliberately treats grid row zero as `y_min` and
column zero as `x_min`. PNG helpers perform the one necessary vertical flip at
the image boundary. Browser GLB remains Z-up; MuJoCo Z-up/wxyz is converted to
Three.js only by the frontend.

## Array and generated-asset boundary

`TrackSpec.to_numpy()` and `.to_jax()` expose a stable `TrackArrays` tuple with
terrain/albedo/labels, bounds and cell size, reference geometry and `T/L/U`
frames, road-aligned gate axes, checkpoints, spawns, and dense surface-physics
arrays. A configured program can
sample `TrackSpec.sample_height(xy)` and `sample_surface(xy)` before constructing
an environment.

The same spec produces in-memory backend assets:

```python
track = load_track("repaired_terrain")
mujoco_assets = {"track_heightfield.png": track.heightfield_png_bytes()}
mjcf_asset_fragment = track.scene_asset_xml()
terrain_glb = track.browser_asset_bytes("terrain_glb")
surface_glb = track.surface_glb_bytes()
albedo_png = track.browser_asset_bytes("albedo_texture")
```

`surface_glb_bytes()` uses the same decimated positions and triangle topology
as `terrain_glb_bytes()`, but colors every vertex from `surface_labels` and the
corresponding `SurfaceMaterial.color_rgb`. Replay snapshots preserve both GLBs,
and the viewer renders the label mesh as a translucent, slightly offset overlay.

Export a packaged/generated spec as an external, portable bundle:

```bash
uv run python -m roboracer_sim.tracks.generate offroad_3d /tmp/offroad_bundle
```

The exporter refuses to overwrite an existing destination.

## Rock Garden built-in

`rock_garden` v1.0.0 is a deterministic 113-by-129 heightfield rather than a
decorative browser mesh. Native MuJoCo, MJX, MuJoCo-Warp collision and depth,
rollout snapshots, and Three.js all consume the same samples. Its approximately
59 m non-oval route combines left and right hairpins, a chicane, a climbing
turn, and a descending switchback across more than 1.8 m of reference-line
elevation change.

Rock-garden, washboard, loose-climb, off-camber, rutted-descent, and boulder-
slalom sectors are authored directly into the heightfield. Obstacles remain
smooth and raceable by the stock 0.10 m wheels, with a connected avoidance line;
the map intentionally does not model overhangs or freestanding boulders. Its
albedo encodes surface appearance only. The centerline and checkpoints remain
independent viewer overlays.

The 2.0--4.5 m/s reference profile supplies task context and the reference-time
normalizer. It is not a speed limit, and the lap-time PPO preset assigns the
per-step speed-tracking term a zero weight.

### Rock Garden V2

`rock_garden_v2` v2.0.2 preserves V1 as a reproducible built-in and provides a
separate extreme transfer and training task. Its 113-by-129 heightfield is used
at full resolution by physics and the packaged browser GLB. This sampling keeps
the stock chassis footprint below MuJoCo's per-pair heightfield collision-
candidate limit during large randomized batches. Measured rock,
washboard, rut, and slalom relief are all at least three times their V1 values;
the nominally flatter sectors also contain deterministic multi-band physical
undulation.

The tallest 16--30 cm rocks exceed the stock tire radius and therefore force
line choice instead of forming unavoidable steps. A compact vehicle-width
bypass removes only their infinite Gaussian tails while retaining washboard,
ruts, camber, and rolling surface relief. Loose-rock traction and rolling
resistance are `0.62` and `0.06`, respectively, so the harder geometry does not
reduce the climb to the V1 low-traction wheel-spin equilibrium.

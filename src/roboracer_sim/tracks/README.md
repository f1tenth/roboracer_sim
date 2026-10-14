# RoboRacer track bundles

`load_track()` accepts a packaged ID, an explicit bundle directory or
`manifest.toml`, an already-created `TrackSpec`, or a registry ID discovered in
`ROBORACER_SIM_TRACK_DIR`. The environment variable uses the platform path
separator and may contain bundle directories or directories of bundles. Code
that already has search roots can pass `search_paths=(...)`; those roots are
checked before the environment.

```python
from roboracer_sim.tracks import list_tracks, load_track

print(list_tracks())
track = load_track("offroad_3d")
arrays = track.to_jax()
surface_ids = arrays.surface_labels
```

The packaged IDs are `flat_debug`, `repaired_terrain`, `offroad_3d`,
`rock_garden`, and `rock_garden_v2`.
Packaged IDs cannot be shadowed by an environment registry entry, though an
explicit path always loads that exact path. Generated built-ins are materialized
directly in memory and do not write a cache.

## Coordinate and array contract

All schema-v1 bundles are right-handed, Z-up, measured in metres, and use wxyz
quaternions. Grid row zero is `y_min`, column zero is `x_min`, and rows/columns
increase with +y/+x. `world_to_grid()` and `grid_to_world()` are the canonical
conversion functions. PNG helpers flip rows once at the image boundary.

`TrackSpec.to_numpy()` and `TrackSpec.to_jax()` return the same stable
`TrackArrays` fields:

- `heightfield_m[H,W]`, `albedo_rgb[H,W,3]`, `surface_labels[H,W]`
- `bounds_xy[2,2]`, `origin_xy[2]`, `cell_size_xy[2]`
- `reference_points[N,3]`, `reference_cumulative_s[N]`,
  `reference_segment_lengths[N]`, `reference_tangents[N,3]`,
  `reference_lateral_axes[N,3]`, `reference_up_axes[N,3]`,
  `reference_widths[N,2]`, and `target_speeds[N]`
- directed start/checkpoint centers, normals, lateral/up axes, half extents,
  and sorted `checkpoint_s[K]`
- `spawn_positions[S,3]` and `spawn_quaternions_wxyz[S,4]`
- dense, surface-ID-indexed traction, rolling-resistance, and off-track arrays

The last reference point connects to the first implicitly; it is not duplicated.
Reference frames use tangent/track-left/road-up axes with `T × L = U`. The
loader samples and circularly smooths heightfield normals, then constructs a
terrain-anchored Darboux frame with a parallel-transport fallback. Default gate
planes and spawn quaternions use that frame instead of global Z. Spawn heights
are checked at all four nominal wheel footprints and shifted to a small
near-contact margin.
The NumPy source arrays are copied, validated, and marked read-only when the
frozen spec is built. `project_to_reference(..., previous_segment=i)` performs a
wrapped local search, which avoids jumps at overpasses and self-near sections.
`advance_lap_progress()` is the reference implementation for ordered,
directional checkpoint and start-gate semantics.

## Manifest schema

Every bundle starts with a versioned `manifest.toml` containing identity,
coordinate convention, physical bounds, grid shape, surfaces, directed gates,
and spawns. It then contains either:

- an `[assets]` table naming `heightfield`, `albedo`, `surface_labels`, and
  `reference_line` (`.npz` keys: `points`, `widths`, `target_speeds`); or
- a packaged `[generator]` table for deterministic cache-free generation.

NPY/CSV reference tables use columns
`x,y,z,left_width,right_width,target_speed`. Optional `[hashes]` entries are
verified while every loaded track exposes computed SHA-256 hashes through
`asset_hashes`. Relative paths in external bundles may not escape the bundle.

Browser and MuJoCo assets are available without image libraries:

```python
assets = {"track_heightfield.png": track.heightfield_png_bytes()}
xml = track.scene_asset_xml(heightfield_file="track_heightfield.png")
geom_position = track.mujoco_geom_position

terrain_glb = track.browser_asset_bytes("terrain_glb")
albedo_png = track.browser_asset_bytes("albedo_texture")
```

The generated GLB remains Z-up; the web scene owns the sole conversion to
Three.js coordinates. To snapshot any configured spec as a portable asset-backed
bundle:

```bash
python -m roboracer_sim.tracks.generate offroad_3d /tmp/offroad_bundle
```

The exporter refuses to overwrite an existing destination.

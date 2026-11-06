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

## Importing a real-world circuit

Prebuilt Red Bull Ring, Spa-Francorchamps, and Bristol Motor Speedway bundles are
in [`assets/tracks/`](../assets/tracks/README.md). Pass `--no-browser-mesh` to omit
`terrain.glb` from shared bundles; replays regenerate it. `--imagery basemap-at`,
`wallonia`, or `usgs-naip` adds an aerial-photo viewer texture.

`roboracer_sim.tracks.centerline_import` converts a closed centerline with
per-point widths into an asset-backed bundle. The input uses the
[TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database) CSV
layout, `x_m,y_m,w_tr_right_m,w_tr_left_m`, in metres, ordered in the racing
direction with the first row on the start line.

```bash
uv run python -m roboracer_sim.tracks.centerline_import --tumftm Spielberg \
    --id red_bull_ring --display-name "Red Bull Ring (1:10)" \
    --width-scale 1.5 --elevation srtm --land-cover --anchor 47.2197,14.7647 \
    external_tracks/red_bull_ring
```

The importer scales positions by `--scale` (default 1:10, matching the vehicle)
and widths by `scale * --width-scale`. It smooths and arc-length-resamples the
line at 0.15 m and rasterizes asphalt, kerb, gravel run-off, and grass on a
0.15 m grid. It also derives target speeds from curvature with lateral and
longitudinal acceleration limits, places evenly spaced checkpoints, and
validates the result with `load_track()`. A local CSV path or URL can replace
`--tumftm`. Omit `--elevation` (or pass `flat`) for a flat circuit.

### Real elevation

TUMFTM centerlines are in an unreferenced local frame. With `--elevation srtm`,
`roboracer_sim.tracks.georeference` downloads OpenStreetMap `highway=raceway`
ways within 2 km of `--anchor`, then registers the centerline to them. A coarse
search maximizes the number of centerline points near any mapped way, which is
robust to pit lanes, kart tracks, and alternative layouts. Trimmed ICP then
refines the rigid transform. The importer prints the rotation and residuals,
and `source.json` in the bundle records them.

SRTM 1-arc-second elevation (about 30 m resolution) is sampled along the
aligned centerline and smoothed over 30 m to form the road profile. The road is
level across its width, and its run-off blends over 1.5 m into the
Gaussian-smoothed hillside. Heights use the horizontal scale (times
`--vertical-scale`), so real gradients are preserved: the Red Bull Ring's
roughly 60 m climb becomes about 6 m at 1:10. SRTM is a surface model, so tree
canopy and earthworks can add a few metres of error before smoothing; it cannot
resolve banking. Downloads are cached under
`$XDG_CACHE_HOME/roboracer_sim/geodata`. OSM data is used only for alignment
(ODbL); SRTM is public domain.

### OpenStreetMap centerlines and banking

Circuits missing from TUMFTM can use a closed OpenStreetMap
`highway=raceway` way as the centerline. Banked ovals get a progressive bank
cross-section:

```bash
uv run python -m roboracer_sim.tracks.centerline_import --osm-centerline \
    --osm-name "Bristol Motor Speedway" --anchor 36.5157,-82.2570 \
    --track-width 12.2 --width-scale 1.5 --turn-banking 24,28 \
    --straight-banking 7 --land-cover --id bristol_motor_speedway \
    --display-name "Bristol Motor Speedway (1:10)" external_tracks/bristol_motor_speedway
```

`--osm-centerline` picks the longest closed raceway near the anchor, or the
one named by `--osm-name`. It keeps the way's node order, which is the travel
direction for `oneway=yes` ways. The loop is densified with the constant
`--track-width`, and the start line goes mid-way along its straightest
section. No alignment is needed because the line is already georeferenced.

`--turn-banking INNER,OUTER` sets the corner bank angle at the inner and outer
track edge, interpolated linearly across the width. `--straight-banking` sets
the straights. The bank angle blends from straight to turn with curvature,
measured over about 20 real metres. The surface always falls toward the
inside of the loop's overall turning direction, and stays level beyond the
track edges before blending into the surroundings. Angles are preserved at
any scale. Satellite elevation cannot resolve banking, so angles come from
published track specifications. Stadium ovals should also stay
`--elevation flat`: SRTM measures the tops of surrounding grandstands.

### Real land cover

`--land-cover` replaces the default grass beyond the run-off with real
surfaces: forest, shrub, farmland, paved area, building, gravel, water, and
grass. Each has its own traction, rolling resistance, and color, and all are
off-track. OpenStreetMap area polygons (buildings, car parks, gravel traps,
woods, meadows, and so on) take priority. Elsewhere, the ESA WorldCover 2021
10 m map fills in. The importer reads WorldCover tiles directly from its
public cloud-optimized GeoTIFFs with HTTP range requests, so only a few hundred
kilobytes are downloaded. The road, kerbs, and run-off always come from the
centerline. Land cover is flat; trees and buildings are not raised. WorldCover
is CC BY 4.0 (ESA WorldCover project 2021; contains modified Copernicus
Sentinel data).

### Terrain appearance

The importer colours terrain to make real gradients readable:

- a north-west hillshade, exaggerated by `hillshade_relief` (4×);
- an elevation tint on vegetation, darker in valleys and lighter on hilltops;
- contour lines every `--contour-interval` metres (0.5 m by default; every
  fifth line is darker; `0` disables them).

These cues change only the albedo, never the heightfield or surface labels.
The browser mesh normally decimates to at most 129×129 vertices. Imported
bundles instead set `browser_grid_stride` in `[generator]` (`--display-stride`,
default 2), so the viewer mesh keeps every second sample and contours and kerbs
survive. Any bundle may set this key.

TUMFTM data is LGPL-3.0, so bundles derived from it are written to the
git-ignored `external_tracks/` directory rather than packaged. Load one by path,
or register the directory:

```bash
uv run python examples/run_pure_pursuit.py --track external_tracks/red_bull_ring \
    --duration-seconds 240 --replay-root artifacts/rollouts
ROBORACER_SIM_TRACK_DIR=external_tracks uv run python -c \
    "from roboracer_sim import load_track; print(load_track('red_bull_ring'))"
```

## Adding your own map from OBJ files

The simplest route from a coloured mesh, such as a ZED spatial-mapping export,
to a map every example can drive:

```bash
uv run roboracer-add-map ~/scans/mesh.obj --name pump_track
uv run roboracer-add-map floor.obj walls.obj --name office --up z
uv run python examples/run_pure_pursuit.py --track pump_track
```

`roboracer-add-map` (also `examples/add_custom_map.py`) runs the scanned-mesh
pipeline below on one file, or on several files that share one coordinate
frame (for example a floor and its walls exported separately), which are fused
as they are, without alignment:

1. Read the meshes (`--up y|z`, `--units m|cm|mm`).
2. Build the elevation map. Large triangles are sampled densely enough for the
   8 cm grid, and anything standing 0.1-0.4 m above the floor (walls,
   furniture) becomes a solid, blocked obstacle; overhangs such as table tops
   stay open.
3. Choose a route. `--route auto` follows a distinct grey path when there is
   one, and otherwise keeps the longer of the largest verified drivable loop
   (narrowing the track until one fits) and the `corridor` route. The corridor
   route follows the middle of hallways around rooms, keeps the car body clear
   of walls, and marks all floor connected to it as track.
4. Render the 2 cm photorealistic viewer texture.
5. Save the bundle to `~/.local/share/roboracer_sim/tracks/<name>`
   (`ROBORACER_SIM_USER_TRACK_DIR` overrides the folder).

`load_track`, `list_tracks`, and every `--track` option search that folder after
explicit search paths and `ROBORACER_SIM_TRACK_DIR`. A custom map is therefore
used by name, like a packaged one, and can never shadow a packaged ID.
`--preview-root DIR` also records a physics-free map-preview replay so the map
appears in the viewer immediately. The viewer's **+ Add Custom Map** button does all
of this from the browser (see [replay](replay.md)).

## Importing a scanned mesh

`roboracer_sim.tracks.mesh_import` stitches coloured mesh sections, such as
ZED SDK spatial-mapping exports, into one heightfield track:

```bash
uv run python -m roboracer_sim.tracks.mesh_import external_tracks/skatepark \
    ~/scans/skatepark_*/mesh.obj --id skatepark --display-name "Skatepark (ZED scan)"
```

Meshes are read as right-handed Y-up (ZED, glTF; pass `--up z` otherwise) and
must be gravity-aligned, as ZED meshes are when the IMU is enabled. Sections
recorded separately then differ only by a yaw and a 3-D translation. The
scan is used at real size; no scaling is applied.

**Registration.** Every pair of sections is matched as follows:

1. A coarse search over yaw (2° steps) and shift correlates rasters of height
   gradient, normalized luminance texture, and chroma.
2. The best candidates are refined with trimmed ICP.
3. The winning placement is polished with colour-aware ICP against a dense
   2 cm sampling of the target surface, which avoids snapping to the vertex
   lattice.

A pair is accepted only with at least 30 m² of surface matched within 6 cm
and both luminance (≥ 0.65) and chroma (≥ 0.60) correlation of the matched
points. Concrete floors and walls repeat, so geometry alone gives confident
false matches; paint and vegetation make colour the deciding evidence.
Accepted pairs form a maximum-score spanning tree from the reference section
(`--reference`, default: the largest). Sections that cannot be connected are
reported and left out, never guessed. Every pair's evidence and every pose
are saved to the bundle's `source.json`.

**Fusion.** Triangles are sampled and binned on a `--cell-size` grid (0.08 m
by default):

- each cell keeps the top of its lowest continuous surface, split at 0.5 m
  gaps, so canopy over scanned ground is dropped while walls stay solid;
- sections are averaged where they agree within 15 cm, otherwise the lower
  surface wins;
- the long-range fringe is trimmed by opening the coverage mask;
- green raised cells with no ground beneath are removed;
- holes are filled by multi-scale normalized convolution.

**Route.** Without `--route x,y.csv`, the importer traces the longest closed
loop inside the drivable area: slopes under `--max-slope` (12°), at least
0.35 m from steeper ground, with narrow necks removed. It verifies that the
whole track band (`--half-width`, 0.6 m) is drivable and never touches its
other lane. Surfaces are labelled `track` (the route band, on-track),
`ground`, `steep_ground` (≥ 20°), `grass` (by colour), and `unscanned`;
everything except `track` is off-track. The albedo is the scan colour with a
light hillshade.

The heightfield is single-valued, so overhangs, rails, and the undersides of
ledges cannot be represented, and anything the scanner missed is
interpolated.

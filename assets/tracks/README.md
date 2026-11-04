# Real-world track assets

Ready-to-use schema-v1 track bundles built from real circuits. Each one loads like any
packaged map, so every environment, training script, example, and the replay viewer
can use it.

| Folder | Circuit | Lap (1:10) | Character |
|---|---|---|---|
| `red_bull_ring/` | Red Bull Ring, Spielberg (AT) | 432 m | ~6 m of real climb, max grade ~15 % |
| `spa_francorchamps/` | Spa-Francorchamps (BE) | 700 m | ~10.5 m of climb (Eau Rouge/Raidillon) |
| `bristol_motor_speedway/` | Bristol Motor Speedway (US) | 85 m | Short NASCAR oval, 24–28° banked turns |

All three are scaled 1:10 to the RoboRacer vehicle, with track widths ×1.5. Heights use
the same scale, so real gradients and bank angles are preserved.

## Using them

Load a bundle by its path, run from the repository root:

```bash
uv run python examples/run_pure_pursuit.py --track assets/tracks/red_bull_ring \
    --duration-seconds 240 --replay-root artifacts/rollouts
uv run python examples/train_ppo.py --track assets/tracks/bristol_motor_speedway
```

```python
from roboracer_sim import EnvConfig, TrackConfig, make

env = make(EnvConfig(track=TrackConfig(track="assets/tracks/spa_francorchamps")))
```

Alternatively, register the folder once and use plain track IDs:

```bash
export ROBORACER_SIM_TRACK_DIR=$PWD/assets/tracks
uv run python examples/run_pure_pursuit.py --track red_bull_ring
```

Laps are long compared with the packaged maps: about 165 s at the Red Bull Ring and
265 s at Spa with the pure-pursuit baseline. Raise episode durations accordingly.
Bristol's 85 m lap (about 31 s) suits short training episodes.

## What a bundle contains

| File | Purpose |
|---|---|
| `manifest.toml` | Identity, bounds, surfaces, gates, spawns, and SHA-256 hashes of every file |
| `heightfield.npy` | Terrain heights in metres (physics) |
| `surface_labels.npy` | Surface ID per cell: asphalt, kerb, run-off, grass, forest, buildings… |
| `albedo.npy` | One colour per grid cell |
| `reference_line.npz` | Closed 3-D centre line, widths, and target speeds |
| `albedo.png` | High-resolution aerial-photo texture for the viewer (display only) |
| `source.json` | Provenance: sources, georeferencing quality, licences |

The viewer's 3-D terrain mesh is not stored; replays generate it from the heightfield.
`load_track()` verifies every hash, so modified files are rejected.

## Rebuilding

The bundles were produced with `roboracer_sim.tracks.centerline_import` (see
`docs/tracks.md`). Downloads are cached under `~/.cache/roboracer_sim/geodata`.

```bash
M="uv run python -m roboracer_sim.tracks.centerline_import"
$M --tumftm Spielberg --id red_bull_ring --display-name "Red Bull Ring (1:10)" \
   --width-scale 1.5 --elevation srtm --land-cover --imagery basemap-at \
   --no-browser-mesh --anchor 47.2197,14.7647 assets/tracks/red_bull_ring
$M --tumftm Spa --id spa_francorchamps --display-name "Spa-Francorchamps (1:10)" \
   --width-scale 1.5 --elevation srtm --land-cover --imagery wallonia \
   --no-browser-mesh --anchor 50.4372,5.9714 assets/tracks/spa_francorchamps
$M --osm-centerline --osm-name "Bristol Motor Speedway" --anchor 36.5157,-82.2570 \
   --track-width 12.2 --width-scale 1.5 --turn-banking 24,28 --straight-banking 7 \
   --land-cover --imagery usgs-naip --no-browser-mesh --id bristol_motor_speedway \
   --display-name "Bristol Motor Speedway (1:10)" assets/tracks/bristol_motor_speedway
```

## Licences and attribution

These files are **data derived from third-party sources**. The MIT licence of the code
does not apply to them; each source's licence does. All data were scaled, resampled,
rasterized, and composited, and the sim road and kerbs are painted over the imagery.

| Source | Used for | Licence |
|---|---|---|
| [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database) | Red Bull Ring and Spa centre lines and widths | LGPL-3.0 (texts in `licenses/`) |
| © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors | Bristol centre line, georeferencing, land-cover polygons | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| SRTM 1-arc-second (NASA/USGS, via AWS Terrain Tiles) | Elevation (Red Bull Ring, Spa) | Public domain |
| © ESA WorldCover project 2021 / contains modified Copernicus Sentinel data (2021) | Land cover | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Datenquelle: [basemap.at](https://basemap.at) | Red Bull Ring imagery | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Service public de Wallonie (SPW) - Orthophotos - Vues aériennes les plus récentes ([Géoportail de la Wallonie](https://geoportail.wallonie.be)) | Spa imagery | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| USDA NAIP via USGS The National Map | Bristol imagery | Public domain |

Bristol's bank angles (24–28° turns, 7° straights) and 12.2 m width follow published
track specifications. The NAIP photograph shows the oval in its dirt-racing
configuration; the sim paints its own asphalt over the racing surface.

When you redistribute these bundles or images rendered from them, keep this
attribution. Derived databases of the OpenStreetMap-based Bristol geometry must remain
under the ODbL.

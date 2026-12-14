# `valma view`: design

`valma view` starts a local Python server and opens a browser map. MapLibre GL
draws the base map (OpenFreeMap Positron), and deck.gl draws the links on the
GPU. The README describes how to use it. This note covers how it is built.

## Geometry and values travel separately

A country network has 4.3 M links and about 8.5 M directed edges. That rules
out GeoJSON. The geometry is cut into vector tiles, once per link layer, and
cached. Results such as volumes, speeds and differences are sent as one
Float32 array indexed by link. Switching the run or the measure only recolours
on the GPU, with no new tiles and no geometry to reload.

```
valma view --links output/network.gpkg --mode bike --run output/
   │
   ├─ prepare, once per layer, cached under .cache/viewer/
   │    GeoPackage layer → GeoParquet (EPSG:3857, link_id, tags)
   │
   ├─ FastAPI + uvicorn                                   viewer/server.py
   │    GET  /api/meta                        runs, measures, counters, options
   │    GET  /tiles/links/{z}/{x}/{y}.mvt     geometry + link index only (disk cache)
   │    GET  /api/attr/{run}/{measure}.bin    Float32 array indexed by link
   │    GET  /api/link/{i}                    tags and speed breakdown, both directions
   │    GET  /api/counters                    observed vs modelled (GeoJSON)
   │    GET  /api/counter-flow/{i}            select-link flows through a counter (cached)
   │    POST /api/counter-flow/{i}            compute them
   │    GET  /api/route                       shortest path between two points
   │    POST /api/calibrate                   model route vs a dragged route
   │    POST /api/calibrate/save              append the case to route_observations.jsonl
   │    GET  /api/municipalities              bike-km ÷ bike-hours per municipality
   │    GET  /api/municipality/{i}            its outline and bounds
   │    GET  /api/trip-lengths                trips by network length: country, region,
   │                                          municipality
   │
   └─ static/ (index.html, app.js, style.css): plain JavaScript, no build step
        MapLibre GL 4.7.1 + deck.gl 9.0.38 from unpkg
        MVTLayer: getColor/getWidth read attr[link_index]
```

The server needs `fastapi`, `uvicorn`, `mapbox-vector-tile` and `pyarrow`.
They are not in `requirements.txt`, because a model run does not need them.
The map libraries load from a CDN, so the browser needs an internet
connection.

Value arrays follow the graph's edge order, the same order as
`link_volume_frame` and `write_edges_gpkg`. `link_volumes_*.npz` carries
`link_id` and `direction`, so runs built from an older graph still line up.
Older files without them are matched on `u` and `v`.

## Modules

| module | role |
|---|---|
| `data.py` | links, run volumes and counters held in memory. The layer key is the layer's own stamp, and island crossings are filtered out |
| `tiles.py` | vector tiles: geometry and link index only, simplified at low zoom |
| `route.py` | point-to-point routing on the same travel times `assign` uses |
| `calibrate.py` | splits the cost of two routes by cause, and finds each parameter's break-even value |
| `select.py` | select-link flows through a counter, searching only origins that can reach it within `--max-minutes` |
| `municipalities.py` | per-municipality speed and its fit against modal share |
| `trip_lengths.py` | trip-length distributions |

## Implemented

- volume map, by direction, with a minimum-volume filter;
- run comparison as A − B;
- speed map and roadworks;
- link inspector;
- counters coloured by model ÷ observed, with select-link flows on click;
- routes and calibration from a dragged route;
- municipality speeds and modal share;
- trip lengths.

## Not built

These were in the original plan, and nothing exists for them yet:

- A ÷ B comparison;
- screenlines;
- isochrones;
- QA layers (unsnapped zones, overrides);
- OD desire lines;
- export of a PNG, a CSV or the view state;
- offset two-way lines;
- a PMTiles export, built once with tippecanoe and range-read by the browser,
  as an alternative to tiles made on the fly.

The main risk is that Python vector-tile encoding is slow at detailed zooms.
The disk cache and low-zoom filtering keep it usable. PMTiles is the fallback.

# valma_bike_and_walk (käpy)

Walking and cycling travel times and link volumes for Finland, routed on a
network built from a local OpenStreetMap extract. From one network it gives:

- an origin–destination **travel-time matrix**, and the distances along the same routes;
- an **all-or-nothing assignment** of OD demand onto link volumes;
- a **GeoPackage** of either, for GIS.

It is built for the country-scale case: about 10 000 zones across all of
Finland. It is also how the VALMA model system gets its walk and bike LOS and
volumes (see [From VALMA](#from-valma)).

There are two stages, with an editable GeoPackage between them:

```
finland.osm.pbf ──extract──▶ network.gpkg ──matrix · assign──▶ results
                             (walk, bike)
                                  ▲
                            edit in QGIS
```

The network GeoPackage has one layer per mode, `walk` and `bike`. Everything
about a mode is in its layer: links, elevation, car volumes and island
connectors. It is the file VALMA takes with `--bike-and-walk-network`.

## Design in brief

- **The network is a table you can edit.** Each row is a stretch of way
  between two junctions, with its geometry, OSM tags and derived speed. Length
  and speed are recomputed from the row on every build, so an edit in QGIS
  takes effect with nothing else to change. Every row keeps its `link_id`
  through the graph, so volumes come back on the rows you edited.
- **Speed comes from `highway` and `surface`, not `maxspeed`.** `maxspeed` is
  the speed limit for cars. The profiles are in [speeds.py](speeds.py) (see
  [How travel time is built](#how-travel-time-is-built)).
- **Routing is Numba-compiled Dijkstra over flat arrays** ([routing.py](routing.py)).
  A search costs only what it explores. It stops once it has found every
  destination it needs, and builds the zone rows or loads the demand in the
  same compiled loop. Nodes are in Hilbert-curve order, so nodes near each other
  on the map are near each other in memory. Worker threads share one copy of
  the graph.

## Install

The package is in `valma-model-system`, in `Scripts/valma_bike_and_walk`:

- this README;
- settings files, in `scenarios/`;
- design notes, in `docs/`;
- helper scripts, in `scripts/`.

Its tests are in `Scripts/tests/bike_and_walk`. It is not pip-installed.
Commands run from `Scripts`, which puts the package on the path.

Use Python 3.11 (EMME 25's). From `Scripts`:

```bash
pip install -r requirements.txt   # what a model run needs (what VALMA-UI installs)
pipenv install --dev              # + osmium, truststore, networkx, pytest:
                                  #   building networks, and the tests
pip install fastapi uvicorn mapbox-vector-tile pyarrow   # only for `valma view`
```

Commands are written here as `valma <command>`. Run them from `Scripts` as
`python -m valma_bike_and_walk.cli <command>`. Each command prints the path it
wrote and the next command to run; `--help` lists every option.

To build a network you need an OSM extract. [Geofabrik](https://download.geofabrik.de/europe/finland.html)
publishes `finland-latest.osm.pbf` (about 740 MB) daily. Only `valma dem`
downloads anything, to fill its elevation tile cache.

## Quick start

```bash
# 1. OSM -> network GeoPackage, a layer per mode
valma extract --pbf finland.osm.pbf --mode bike --bbox 24.5 60.1 25.1 60.4
valma extract --pbf finland.osm.pbf --mode walk --bbox 24.5 60.1 25.1 60.4
#    -> output/network.gpkg, layers bike and walk

# 2. Optional, each in place on both layers (--mode for one)
valma dem     --links output/network.gpkg        # elevation; needs MML_API_KEY
valma traffic --links output/network.gpkg --volumes data/link_volumes.gpkg
valma connect --links output/network.gpkg        # keep islands routable

#    ... edit output/network.gpkg in QGIS ...

# 3. Route and assign
valma matrix --links output/network.gpkg --mode bike \
             --zones taz.gpkg --id-column zone_id --max-minutes 90 --distance
valma assign --links output/network.gpkg --mode bike \
             --zones taz.gpkg --id-column zone_id \
             --demand demand.omx --demand-matrix bike --gpkg
```

`--zones` takes zone polygons (see [Zones as polygons](#zones-as-polygons)).
`--centroids points.csv` takes one point per zone instead. Every routing
command accepts either.

If you do not need to edit anything, `build`, `matrix` and `assign` also take
`--pbf` and run the extract themselves.

## Outputs and caches

Each command writes what it names to `--output-dir` (default `output/`).
What a command builds for itself goes in `--cache-dir` (default `.cache/`),
which is always safe to delete. That includes the graph built from `--links`
and any extract a `--pbf` run makes.

A cached graph records what it was built from:

- its mode's layer, from that layer's `last_change` and row count in
  `gpkg_contents`. This is read through the SQLite `-wal` file, where QGIS
  keeps edits it has not checkpointed yet;
- the mode;
- a digest of the code that builds it.

When any of these changes, the next run rebuilds the graph and logs why. Saving
in QGIS, running `dem`, `traffic` or `connect`, or changing a speed profile all
take effect on the next `matrix` or `assign`. Writing one mode's layer does not
make the other mode's graph stale.

`valma build --links output/network.gpkg --mode bike` writes a named graph,
`output/network_bike.npz`. Later commands can load it with `--network` and
skip the link layer. That file is used as given: a warning says when
`--links` has changed since the graph was built.

An existing `valma extract` output is never overwritten without
`--force-reload`, because it may hold your edits.

## The network GeoPackage

Which commands use a layer:

| command | layer |
|---|---|
| `extract` | writes the `--mode` layer and keeps the other |
| `dem`, `traffic`, `connect` | rewrite every layer in place, or only the `--mode` layer |
| `build`, `matrix`, `assign`, `view` | read the `--mode` layer |

### Columns

[links.py](links.py)'s module docstring has the full contract. The main
columns:

| column | meaning |
|---|---|
| `link_id` | the row's identity; results join back on it |
| `u`, `v` | OSM node ids of the two ends; the graph's topology |
| `osm_way_id` | the way the link came from |
| `highway`, `surface` | set the speed |
| `oneway`, `oneway_bicycle`, `junction` | set the direction (bike only; walking is always two-way) |
| `bicycle`, `bicycle_forward`, `bicycle_backward` | on a road with `use_sidepath`, or with `cycleway*=separate` on that side, bikes ride `SIDEPATH_FACTOR` (2) times slower in that direction. The path beside the road then wins. It is a penalty, not a ban |
| `under_construction` | read through `highway=construction` as what it will become (for example `construction=cycleway`). `--no-include-construction` drops roadworks instead |
| `length_m`, `speed_kmh`, `speed_reverse_kmh`, `travel_time_s`, `travel_time_reverse_s` | derived; recomputed on every build |
| `signal_wait_s`, `signal_wait_reverse_s` | derived, for information: the part of the travel time spent at traffic lights |
| `signal_entry*`, `signal_cross_*`, `crossing_node_at_*`, `crossing_way_share`, `crossing` | where lights and crossings are charged (see [Lights and crossings](#lights-and-crossings)) |
| `z_u`, `z_v`, `ascent_m`, `descent_m` | after `valma dem` (see [Elevation](#elevation)) |
| `car_volume`, `adjacent_car_volume`, `car_volume_offset_m` | after `valma traffic` (see [Car traffic volumes](#car-traffic-volumes)) |
| `kind`, `u_part_nodes`, `v_part_nodes` | on connectors, after `valma connect` (see [Islands](#islands)) |
| `speed_override_kmh`, `ascent_override_m`, `descent_override_m`, `car_volume_override` | **empty, for you**: a value here wins |

### Editing

- **Change `highway` or `surface`**: the speed follows.
- **Set `speed_override_kmh`**: the link uses that speed, whatever its tags.
- **Move or reshape a geometry**: `length_m`, and so the time, follows.
- **Delete a row**: the link is gone. The build keeps only the largest
  connected part of the network: strongly connected for bike, weakly for walk.
  If a deletion cuts the network in two, check the build's log line.
- **Draw a new row with `u` and `v` empty**: each end joins the nearest
  existing link end within 2 m. An end near nothing gets a new negative node
  id.

Lengths are measured in EPSG:3067 metres, whatever CRS the layer is in.

### Islands

The largest connected part leaves out every island's roads. Zones on an
island would then be dropped, or snapped across the water to the mainland.
`valma connect` adds one straight connector per island to its layer. Each
connector runs from the island's nearest node to the nearest node of another
part.

```bash
valma connect --links output/network.gpkg     # every layer; --mode for one
```

- Connectors are links in the layer with `highway = connector` and negative
  `link_id`s. Each run of `valma connect` removes the last run's connectors and
  lays them afresh, so none outlives the part it joined. If nothing has
  changed, the layer is left as it was. **Do not give a hand-drawn link
  `highway = connector`**: the next run would delete it. To keep a connector you
  redrew, give it another `highway`.
- A connector runs at `--speed-kmh` (default 0.1 km/h, so 100 m costs an hour).
  It keeps an island routable within itself without making the water
  crossable: a trip that needs one is beyond any sensible cutoff.
- A connector shorter than `--gap-m` (default 50 m) is a `gap`, not an
  island crossing. A gap is usually a path a few metres short of the street it
  obviously meets. Gaps run at the mode's normal speed. The `kind` column says
  `gap` or `island`.
- Only parts of at least `--min-nodes` nodes (default 20) are joined. Smaller
  ones are mostly data errors, and would pull zones off real streets.
- Each island joins its nearest other part, so a chain of islands is joined
  island to island.
- `assign --gpkg` leaves island crossings off the map. Their volumes, normally
  none, are still in `link_volumes_<mode>.npz`.
- An island with no roads in OSM has nothing to join. Its zones are dropped by
  `--max-snap-distance`.

Run `valma connect` again after an edit that joins or splits parts of the
network. `valma pipeline` does not rerun it after a hand edit.

### Network files from earlier versions

Each mode used to have a file of its own, `<mode>_links.gpkg`, with one layer
called `links`. To convert them, copy each mode into one file, then run
`valma connect` on it. From `Scripts`:

```python
from pathlib import Path
from valma_bike_and_walk.links import LINKS_LAYER, read_links, write_links

for mode in ("walk", "bike"):
    old = Path(f"output/{mode}_links.gpkg")
    write_links(read_links(old, LINKS_LAYER), Path("output/network.gpkg"), mode)
```

The old `<mode>_connectors` files and layers are no longer read. Delete them.

## Travel-time matrix

```bash
valma matrix --links output/network.gpkg --mode bike \
             --centroids centroids.csv --id-column id --max-minutes 90 --workers 8
```

- `--centroids` reads `lon`/`lat` columns by default. Use `--x-column`,
  `--y-column` and `--centroid-crs` for other columns or a different CRS. Any
  vector format GeoPandas reads works too.
- A point further than `--max-snap-distance` (default 1000 m) from the network
  is dropped. It is not routed from somewhere else.
- The run writes two files to `--output-dir`:
  - `travel_times_<mode>.npz`: `ids` and a float32 `seconds` matrix, in `ids`
    order. Unreachable pairs are `inf`.
  - `travel_times_<mode>.omx`: the same matrix in minutes, with a `units`
    attribute. Name the file with `--omx`, and the matrix and lookup inside it
    with `--omx-matrix-name` and `--omx-mapping-name` (defaults: the mode, and
    `zone_number`). The OMX file is skipped if the ids are not integers.
- `--distance` also measures each route's length. The npz file gains a
  `metres` array, and `travel_distances_<mode>.omx` holds the same values in
  km. The distance is measured **along the route the time chose**, not along
  the shortest route by length. A time and a distance from different routes
  would imply a speed nobody rides at. `--distance` adds about 10 % to the run
  time, and leaves the times unchanged.

### Filling a full zone system: `valma overlay`

`matrix` has values only for zones that snapped to the network, and only for
pairs within `--max-minutes`. `valma overlay` writes those values over a
baseline OMX matrix, so the result has the baseline's zones and a value in
every cell:

```bash
# Times over VALMA's bike times (minutes)
valma overlay --mode bike --baseline data/time_vrk.omx --baseline-matrix bike \
              --max-minutes 90 --out output/skim_time_vrk.omx
# Walk times over a distance matrix (km), converted at the mode's base speed
valma overlay --mode walk --baseline data/dist_vrk.omx --baseline-matrix bike \
              --baseline-speed-kmh --max-minutes 90 --out output/skim_time_vrk.omx
# Distances (needs a --distance matrix run) over VALMA's distances
valma overlay --mode bike --quantity distance --baseline data/dist_vrk.omx \
              --baseline-matrix bike --max-km 28 --out output/skim_dist_vrk.omx
```

A cell takes the routed value when both zones were routed and the value is
finite and within the cutoff. Otherwise the cell keeps the baseline. Zones that
are only in the routed matrix are ignored. The routed matrix is read from
`<output-dir>/travel_times_<mode>.npz`, or from the file given with `--model`.

- `--baseline-speed-kmh` with no value converts the baseline's km at the
  mode's base speed. Give it a number to use another speed.
- Several runs can write to one `--out` file: each writes its own matrix,
  named after the mode.

## Assignment

`valma assign` loads OD demand onto shortest paths and sums it per link. This
is all-or-nothing assignment, with no congestion. Footpaths and cycle lanes
essentially never reach the capacity that would make people reroute.
[assignment.py](assignment.py) explains when that stops holding.

`--demand` can be any of these, chosen by file extension:

| file | contents | options |
|---|---|---|
| `.csv`, `.tsv` or other | one `origin_id, destination_id, demand` row per nonzero pair | `--origin-column`, `--destination-column`, `--demand-column` |
| `.npz` | `ids` and a dense `demand` array | — |
| `.omx` | Open Matrix | `--demand-matrix` (required), `--demand-mapping` (default `zone_number`) |

Ids are matched to the zone ids in any order. Demand with unmatched ids is
dropped with a warning, and repeated pairs are summed. Demand is kept sparse
throughout. Unreachable pairs, including pairs beyond `--max-minutes`, are
dropped and counted in the log. `--min-demand` drops small cells before
routing.

The run writes these outputs:

- `link_volumes_<mode>.npz`: one row per directed edge, with `u`, `v`,
  `link_id`, `direction`, `length_m`, `travel_time_s` and `volume`.
- With `--gpkg`, also `<mode>_volumes.gpkg`: the same rows drawn on the link
  layer's geometry, without the island crossings. A two-way link with traffic
  both ways has two rows sharing one shape.
- With `--select-link LINK_ID ...` (`--centroids` only), also:
  - `select_link_<mode>_od.csv`: the OD pairs whose route uses those links;
  - `select_link_<mode>_zones.gpkg`: each zone's trips;
  - `select_link_<mode>.gpkg`: where those trips go on the rest of the network.

With `--centroids`, trips within a zone have no path and are dropped. With
`--zones`, they are assigned.

## Zones as polygons

Routing every trip from one centroid node per zone causes three problems:

- volumes pile up on the links at the centroid;
- short trips come out wrong;
- trips within a zone come out at zero and are not assigned.

For walking and cycling, short and intrazonal trips are a large share of all
travel.

With `--zones`, each zone is represented by several weighted **access
points** inside it. Trips are routed between points, and the results are
averaged back to zones with the points' weights. A point layer works too: a
zone with one point is the single-centroid method, with the snap distance
charged for.

**Rows that share an id are one zone.** A model's zone layer is often a fine
grid, with one column per submodel naming the analysis zone of each cell. With
`--id-column uusimaa`, the grid is merged into the `uusimaa` zones. Rows with
no id are dropped with a warning.

### Where the access points go

- **`--weights` given**: a point or polygon layer, sized by `--weight-column`.
  Building footprints sized by floor area are best, because they place homes
  and workplaces alike. A population grid places only residents.
- **No `--weights`**: street length. Each street node in the zone is weighted
  by the length of street meeting it. Streets are roads of every class,
  service roads and pedestrian streets. Paths, cycleways and connectors are not
  streets: a park full of footways would otherwise weigh as much as a block of
  flats. A zone with no street uses its path nodes. A zone with no nodes at all
  uses its own representative point.

Do not take the weights from the zone grid itself. Where an analysis zone is a
single grid cell, which is common in the detailed part of a model, the grid
offers only one candidate point. Multiple points would then make no difference
exactly where the model is most detailed.

The candidates are reduced to `--points-per-zone` (default 8) points. A grid
is laid over the zone and coarsened until at most that many cells are
occupied. Each occupied cell's weighted centroid becomes a point. This is
deterministic, and it keeps the zone's weighted mean position: with
`--points-per-zone 1` the point is the weighted centroid. Accuracy saturates
quickly, so 8 is normally as good as 50. Use `--zone-points-gpkg` to write the
points out and check them for any new zone layer or weight layer.

### Two tiers: `--near-minutes`

A single centroid underestimates the mean distance between two zones of
radius R that are d apart, by about R²/2d². The error is 12 % at d = 2R and
0.5 % at d = 10R. It is unbounded within a zone. Multiple points therefore
only matter at short range, and `--near-minutes` splits the run:

- **near tier**: every access point, searched up to `--near-minutes`;
- **far tier**: one representative point per zone, searched up to
  `--max-minutes`.

A near value wins where one exists. A zone pair counts as reached by the near
tier only if every access-point pair is within the cutoff. A pair that is only
partly reached falls through to the far tier, so the near tier's reach is
roughly `--near-minutes` minus the time to cross two zones. The log reports
the share the near tier resolved. A good setting is about five zone radii.

`assign --near-minutes` splits the same way. Whatever the near tier *reports*
it could not reach is assigned from representative points. Total demand is
conserved.

### What else changes with zones

- **Access legs are charged.** Each point carries the time to walk or ride its
  snap distance, at `--access-speed-kmh` (default: the mode's base speed).
  `--no-access-time` turns this off.
- **Intrazonal demand is assigned**, spread over pairs of the zone's points.
  The share that starts and ends at the same point cannot be routed. It is
  counted in the log, not loaded.
- **Intrazonal travel times are real numbers.** Pairs of different points are
  routed. A pair at the same point is priced from how spread out that point's
  candidates were: `1.3 × 0.9054 × r`, where r is the radius of a disc with the
  same weighted spread. Where routing gives nothing, the time falls back to
  `0.9054 × √(area/π)` at the base speed. `--zone-points-gpkg` writes
  `cell_radius_m` and `intracell_m` for each point.

## How travel time is built

Each link's time in each direction is its length over its speed, plus
penalties. Walking and cycling use the same machinery with different profiles.
Everything below is read when the graph is built, so changing a constant
takes effect without re-extracting.

### Speed

From [speeds.py](speeds.py):

| | walking | cycling |
|---|---|---|
| baseline | 4.8 km/h | 14 km/h |
| cycleway (segregated or untagged) | 4.8 km/h | 18 km/h |
| shared cycleway (`segregated=no`) | 4.8 km/h | 17.1 km/h |
| forest path | 4.3 km/h | 11 km/h |
| steps | 1.2 km/h | 1.2 km/h (pushing) |
| mud, relative to asphalt | ×0.70 | ×0.40 |
| clamped to | 0.8–6 km/h | 1–30 km/h |

For cycling, the speed is also divided by the link's per-km disutility,
relative to a separated path on a local street. The disutility scale is from
Tarkkala et al. (2024):

```
divisor = (road class + facility + traffic) / (4.96 + 2.61)
traffic = TRAFFIC_COEFFICIENT (0.014) × car_volume / 5.6
```

Tarkkala et al. estimate the volume term once per route, so it is spread
over their average route length of 5.6 km.

- Links that are not carriageways start from the reference value, 7.57. That
  covers cycleways, paths, and quiet `service` and `unclassified` roads.
- A road that scores below the reference rides at its nominal speed, not
  faster.
- A missing volume adds nothing.

Walking has no traffic term.

### Direction

For bikes, `oneway`, `oneway_bicycle` and `junction` set the direction. A
cycle lane or track on one side of the road (`cycleway:right` or
`cycleway:left`) only speeds up its own direction. Walking ignores one-way
rules: modelling them would invent detours nobody walks. The walk network
keeps `highway=cycleway` unless it is tagged `foot=no` or `foot=use_sidepath`.
In Finland, cycleways are usually shared with pedestrians, and are often the
road's separately mapped pavement.

### Hills

After `valma dem`, the climb in each direction adds time (`links._grade_penalty`):

| grade in the direction of travel | added time |
|---|---|
| under 5 % | 5.50 s per metre climbed (`GRADE_LOW_FACTOR`, `GRADE_MODERATE_FACTOR`) |
| 5 % to 20 % | 4.49 s per metre climbed (`GRADE_STEEP_FACTOR`) |
| 20 % or more | none: treated as a DEM error |

Going downhill adds nothing. The reverse direction climbs the link's
`descent_m`. The rule is the same for walking and cycling.

### Lights and crossings

OSM maps a signalled junction as many nodes. `valma extract` groups signal
nodes within 30 m of each other into junctions ([signals.py](signals.py)).
Each way through a junction then pays its light once:

- **A road** pays on the link that enters the junction (`signal_entry`,
  `signal_entry_reverse`).
- **A cycleway or footway** pays on the link that steps onto a signalled
  crossing (`signal_cross_end`, `signal_cross_start`). A crossing over a
  divided road is one crossing. Turning right along the path, without
  crossing, is free.
- **A path or service road that joins the junction's roads inside it** pays
  as a road does, so riding the cycleway into the junction does not skip the
  light.

The wait depends on the junction's largest road. The values start from the
average wait for a random arrival and were tuned slightly below it:

| largest road | wait | constant |
|---|---|---|
| trunk, primary | 19 s | `PRIMARY_SIGNAL_WAIT_S` |
| secondary | 14 s | `SECONDARY_SIGNAL_WAIT_S` |
| tertiary | 10 s | `TERTIARY_SIGNAL_WAIT_S` |
| unclassified, residential | 7 s | `MINOR_SIGNAL_WAIT_S` |
| mid-block pedestrian light | 8 s | `MIDBLOCK_SIGNAL_WAIT_S` |

Walkers and cyclists pay the same waits.

**Unsignalled crossings cost cyclists 2 s**
(`UNSIGNALLED_CROSSING_PENALTY_SECONDS`), charged on the path, not on the road
it crosses. Crossing nodes split links. A crossing way (`footway=crossing`)
shares one charge between its pieces, split by length. A zero-length
`crossing_entry` link joins a path to a signalled junction's road where they
meet at an unsignalled crossing, so the path is charged the junction's wait
when it turns onto the road.

Layers extracted before these columns existed are still read. They pay
`SIGNAL_WAIT_S` (15 s) at every junction, or `TRAFFIC_LIGHT_PENALTY_SECONDS`
(10 s) at every signal node in the oldest layers.

## Elevation

```bash
export MML_API_KEY=...                       # free from the National Land Survey
valma dem --links output/network.gpkg        # attach elevation, fetching tiles as needed
valma dem --bbox 24.5 60.1 25.1 60.4         # only fill the tile cache
```

On Windows, save the key once for your user in PowerShell:
`[Environment]::SetEnvironmentVariable("MML_API_KEY", "<key>", "User")`. It
is read from there even in a terminal opened earlier. Keep the key out of
settings files: it is never written to the recorded settings. The data is
CC BY 4.0, so credit the National Land Survey of Finland in anything you
publish with it. Get a key from
[maanmittauslaitos.fi](https://www.maanmittauslaitos.fi/rajapinnat/api-avaimen-ohje).

### Tiles and the cache

The NLS WCS service cuts rectangles out of its 2 m elevation model.
`valma dem` fetches 8 km tiles on a fixed EPSG:3067 grid, and only the tiles
the links cross. It keeps them under `.cache/dem/`. Because the grid is fixed,
every run can reuse the tiles earlier runs fetched.

Each tile keeps only a strip 10–20 m either side of the links, in 16 bits.
That keeps the whole country at 2 m resolution (`--dem-resolution 2`) to about
3 GB, against over 200 GB for whole tiles. If you add links outside a tile's
strip, the next `valma dem` fetches the tile again and keeps both strips.

### What `valma dem` measures

`valma dem` measures only links whose `ascent_m` or `descent_m` is empty, so a
layer can be shared without its tile cache.

- It does not remeasure a link you moved. Empty its `ascent_m`, or run
  `valma dem --remeasure-all`, for example after changing `--dem-resolution`.
- `ascent_override_m` and `descent_override_m` replace the measured values
  where they are filled in. A link with both filled in is skipped entirely.

Ascent and descent are kept apart. A link that climbs 10 m and drops them
again is not flat, and the two swap places in the reverse direction.

Profiles are read every 25 m along the link, so a long two-vertex link cannot
hide a hill. Three rules remove DEM errors:

- Steps under 0.5 m are dropped as noise.
- A single step steeper than 15 % is clipped, because it is usually a rock
  cut or embankment beside the road.
- Links tagged `bridge` or `tunnel` are flat, because the DEM is a terrain
  model. A step steeper than 15 % on a link next to a bridge or tunnel is
  dropped too.

If GDAL warns about PROJ on Windows, another program (often PostGIS) may have
set a machine-wide `PROJ_DATA` or `PROJ_LIB` with an older PROJ database.
`valma dem` detects this, uses rasterio's own database instead, and logs one
line.

## Car traffic volumes

How much car traffic shares a road changes how people cycle. The volumes come
from a traffic model whose lines are a separate, coarser network.
`valma traffic` matches that network onto the links:

```bash
valma traffic --links output/network.gpkg --volumes data/link_volumes.gpkg
valma traffic --links output/network.gpkg --volumes model.gpkg \
              --volume-column aadt --unmatched-out output/no_match.gpkg
```

When the `--volumes` file does not exist, it is built from VALMA's
`--assignment-results` (the `LINK` layer) and saved. Each road's value is the
sum of the `*_vrk` car, van and truck columns in both directions, leaving out
type 99 links. Use `--rebuild-volumes` to rebuild it even if it exists. Run
`valma traffic` after `extract` and before routing. It is not needed for
walking: give it `--mode bike` to leave the walk layer alone.

Columns added:

| column | meaning |
|---|---|
| `car_volume` | representative hourly cars: the daily volume ÷ 14. Fallback values by `highway` where nothing matched |
| `car_volume_offset_m` | how far the model's line was from the link; style by it to check the match |
| `car_volume_override` | **empty, for you**: a value here wins |
| `adjacent_car_volume` | on a path running beside a road, that road's `car_volume`. Beside means within 20 m (`--adjacent-distance`) and 30° along at least half the path. The path is charged for that traffic as the road is |

Three rules keep the matching from going wrong:

- **Only roads that carry cars get a volume.** A cycleway beside a main road is
  often closer to the model's line than the carriageway is.
- **A source link matches as a whole or not at all.** It is sampled every
  20 m (`--sample-spacing`). If under half of the samples find a road
  (`--min-coverage 0.5`), the whole link is dropped. Without this rule, a
  motorway's traffic would land on the service road beside it.
- **A divided road's two carriageways share its volume.** When a source link
  matches both one-way carriageways, each gets half. `--no-split-divided` turns
  this off, if the source has one link per carriageway.

The run prints the share of vehicle-kilometres carried across. On the whole of
Finland it is 98 %. Most of the rest is motorways, which have no links in the
bike network. `--unmatched-out` writes the source links that did not match.
Other options: `--max-distance` (12 m) and `--max-angle` (45°).

## From VALMA

[valma.py](valma.py) is the interface VALMA calls, in process. VALMA turns it on
with `--bike-and-walk-network network.gpkg`, or with the path in
`BIKE_AND_WALK_NETWORK` in `dev-config.json`. If the key is empty or missing,
VALMA never imports this package.

What is routed between depends on `--bike-and-walk-zones` (`BIKE_AND_WALK_ZONES`):

- **Empty (the default): EMME's centroids.** At start-up VALMA writes the
  centroids of its EMME scenario to `bike_and_walk/emme_centroids.csv`
  (`zone_number`, `x`, `y`, EPSG:3067) and routes with `--centroids`. Each
  trip runs from the network node nearest one centroid to the node nearest
  another, and getting to that node is free. Intrazonal times and distances
  come out as 0, and VALMA takes the distances from zone data, as it does
  without this package. Intrazonal demand is not assigned. A
  zone whose centroid is more than `max_snap_distance` (1000 m) from the
  network keeps EMME's LOS. A mock run (`--do-not-use-emme`) has no centroids
  and needs the zones.
- **A GeoPackage of zone polygons**, with a column named after the submodel
  naming each one's zone (such as VALMA's zone data file): routed with
  `--zones`, from `points_per_zone` access points inside each zone. Every zone
  gets a routed intrazonal time and distance, intrazonal demand is assigned,
  and the walk to the network is charged.

The log says which one a run uses, for example `Walk and bike routed between
centroids from the EMME network (34 zones, written to …/emme_centroids.csv)`.
In outline:

```python
from valma_bike_and_walk import valma as bw
from parameters.bike_and_walk import bike_and_walk as options

setup = bw.Setup(
    network_file=args.bike_and_walk_network,   # layers walk and bike
    submodel=args.submodel,
    output_dir=results / "bike_and_walk",
    centroids_file=bw.write_centroids(         # or zones_file=<polygons>
        results / "bike_and_walk" / "emme_centroids.csv", numbers, x, y),
    options=options,                           # options[mode][command][option]
)
bw.check_network(setup)     # at start-up: say which layer is missing

# Per period, after EMME's walk and bike LOS: our values where we routed,
# EMME's elsewhere. The routing itself runs once per process.
los = bw.skims(setup, zone_numbers, {"time": {...}, "dist": {...}})

# At the end, on the demand VALMA wrote
volumes = bw.assign(setup, {"aht": demand_aht_omx, "vrk": demand_vrk_omx})
volumes["bike"].gpkg        # bike_volumes.gpkg: volume_<period> per edge
volumes["bike"].kilometres  # person-km per period
```

- VALMA reports the daily km in `vehicle_kilometers_by_mode.txt` and every
  period in `bike_and_walk_kilometers.txt`. It leaves EMME's own walk and bike
  volumes out of its results, and skips EMME's end-of-run bike assignment.
- The settings are in [parameters/bike_and_walk.py](../parameters/bike_and_walk.py),
  per mode and then per command (`matrix`, `assign`, `overlay`). Keys are the
  command-line options without their dashes. VALMA's network, zones and
  submodel always win, and `zones` or `centroids` there are ignored.
  `points_per_zone` counts only with zone polygons. The files in `scenarios/`
  are not read by a model run.
- The overlay options `max_minutes` and `max_km` decide how far our values
  replace EMME's. Without them, every routed pair within the matrix cutoff
  does. Set the cutoffs to cover the model's distance bounds (walk 10 km, bike
  20 km of beeline, plus detours), or longer trips will mix the two sources.
- VALMA keeps a positive walk and bike distance diagonal, and takes a zero one
  from zone data. So intrazonal distances are ours with zone polygons, and zone
  data's between centroids.

To run käpy inside EMME's Python, see
[docs/emme-deployment.md](docs/emme-deployment.md).

## Settings files and the pipeline

Any option can go in a TOML file, named as the flag without its dashes.
Top-level keys go to every command that takes them. A `[command]` section goes
to that command only. `extends` names a base file, several `-c` files stack in
order, and the command line always wins. [scenarios/base.toml](scenarios/base.toml)
lists the options with their defaults, and `bike.toml` and `walk.toml` extend
it.

```bash
valma assign -c valma_bike_and_walk/scenarios/bike.toml
valma assign -c valma_bike_and_walk/scenarios/bike.toml --show-config   # what it would use, and from where
```

- **Paths are relative to the file they are written in.**
- **`{mode}` and `{scenario}`** in a value are filled in from the final
  settings.
- **`scenario`** puts results in `<output_dir>/<scenario>/`.
- **Mistakes stop the run**: an unknown key or section, or a value of the
  wrong type. The error names the file and suggests the likely key.

`extract`, `build`, `matrix`, `assign` and `overlay` record their settings as
`valma_<command>_<mode>.toml` next to their results. `-c` on that file repeats
the run. For example, `valma view -c output/bike/valma_assign_bike.toml` opens
a run with the demand and zones it was assigned with.

### `valma pipeline`

```bash
valma pipeline -c valma_bike_and_walk/scenarios/bike.toml --dry-run   # what would run, and why
valma pipeline -c valma_bike_and_walk/scenarios/bike.toml
```

The pipeline runs `extract`, `dem`, `traffic`, `connect`, `matrix`, `overlay`
and `assign` in that order, each exactly as its own command would. A step is
skipped when its settings, its input files and the earlier steps' outputs are
unchanged since it last succeeded. The record is kept in
`<output_dir>/pipeline_<mode>.json`.

- New traffic volumes rerun `traffic` and every step after it. New zones
  rerun `matrix`, `overlay` and `assign`. New demand reruns only `assign`.
- A layer edited by hand reruns `matrix`, `overlay` and `assign`. It never
  reruns `extract`, which would overwrite the edit, or `dem` or `connect`. Run
  those yourself if the edit needs them.
- Some steps are left out when their input is not set: `traffic` without
  `volumes`, `overlay` without `baseline`, and `assign` without `demand`.
  `--skip STEP` leaves out any other step.
- `--mark-done` records results you made by hand as up to date, without
  running anything. `--force` reruns everything.

## Extent and scale

The extent options for `extract` and the other `--pbf` commands:

- **`--bbox`**: keeps every way with a node inside the box. It costs one pass
  over the PBF.
- **`--area Espoo`**: keeps the links that cross the municipality's boundary
  from the PBF. Matching is by substring; an exact name wins, then the largest
  match. It costs one extra pass, the first time only, because the boundary is
  then cached.
- **Neither**: the whole country, which needs no special handling.

Links are kept whole, never cut, because `u` and `v` must stay OSM node ids.

To prepare the whole country:

```bash
osmium tags-filter finland-latest.osm.pbf w/highway -o finland-highways.osm.pbf   # 740 MB -> 190 MB
valma extract --pbf finland-highways.osm.pbf --mode walk
```

`--index-storage` picks how osmium keeps node coordinates. The default,
`flex_mem`, is right for a country. For a planet-sized file, use a file-backed
index such as `"sparse_file_array,nodes.idx"`.

Measured for the walk network on a 16-core desktop:

| | capital region | whole of Finland |
|---|---|---|
| `valma extract` | 101 s | 173 s |
| links, GeoPackage size | 553 139, 138 MB | 3 746 910, 1.15 GB |
| `valma build` | 15 s | 44 s |
| nodes / edges | 411 k / 985 k | 2.97 M / 6.85 M |
| peak memory | — | 5.5 GB |

Measured on the Finland bike network: 3.4 M nodes, 9 273 zones with 8 points
each, and 14 workers. The previous routing used SciPy.

| | SciPy | now | peak memory |
|---|---|---|---|
| zone × zone matrix, `--max-minutes 60` | 21.6 s | 8.3 s | 8.4 → 2.8 GB |
| `--zones` matrix, `--near-minutes 15 --max-minutes 60` | 155 s | 15.8 s | 9.3 → 5.4 GB |
| `assign`, 1.5 M zone pairs, `--max-minutes 60` | 65 s | 7.9 s | 10.2 → 2.9 GB |
| `assign --zones`, 579 k zone pairs, `--near-minutes 15` | 304 s | 12.4 s | 11.1 → 3.7 GB |

The results are identical to SciPy's. [scripts/bench_routing.py](scripts/bench_routing.py)
reproduces the comparison.

### Performance and memory

- **`--max-minutes`** is the biggest lever. A search stops at the cutoff
  rather than covering the country.
- **`--near-minutes`** bounds the multi-point searches of `--zones`.
- **`--workers`** threads share one copy of the graph and the demand. Each
  worker adds its own search scratch: about 32 B per node for a matrix, plus
  8 B per node and 8 B per edge for an assignment. That is about 100 MB per
  worker for a matrix on the national bike network, and 210 MB for an
  assignment. The run logs the figure before it starts.
- **`--min-demand`** drops small cells before `--zones` spreads them over
  point pairs. The spread demand grows with zones² × points², and the log
  reports it as `Expanded N zone OD pair(s) ... M point pair(s)`.
- `--chunk-size` is sized automatically.

The first run on a machine spends a few seconds compiling the routing
kernels. The compiled code is cached for later runs.

## Viewing results in the browser

`valma view` shows a link layer and its assignment results on a WebGL map,
using MapLibre and deck.gl. It needs the viewer packages (see
[Install](#install)).

```bash
valma view --links output/network.gpkg --mode bike --run output/
```

- **Volume map**: volumes in either direction or both, with a minimum-volume
  slider. `--run` takes `link_volumes_<mode>.npz` files, or directories to
  search for them. Any two runs can be compared as A − B.
- **Speed map**: the speed the current code gives each direction, and the links
  read through roadworks.
- **Link inspector**: click a link to see its tags, and how its speed and time
  are built up in each direction. It also shows the link's volume in every
  run.
- **Counters**: counter lines, coloured by model ÷ observed. Count lines are
  read from `data/count_lines.gpkg` and observed averages from
  `output/bicycle_counter_annual_averages.csv`, if present.
- **Trips through a counter**: start the viewer with the settings the run was
  assigned with (`--demand`, `--demand-matrix`, `--centroids`,
  `--min-demand`, `--max-minutes`, `--workers`, or `-c` on the recorded
  settings). Clicking a counter then maps only the trips that pass it, as
  `assign --select-link` would. Each counter is cached under `.cache/viewer/`.
- **Routes and calibration**:
  - *Plan a route* draws the shortest path between two clicked points, using
    the times `assign` uses.
  - Drag a via point onto the route you think people really take. The panel
    then splits the extra cost of your route by cause. For each parameter, it
    gives the value at which your route would cost no more than the model's.
  - *Save case* appends the comparison to `output/route_observations.jsonl`.
- **Municipalities and trip lengths**: speed per municipality, its fit
  against modal share (`--share-demand`), and trip-length distributions by
  country, HLT 2016 region or municipality.

The first start for a link layer converts it to GeoParquet under
`.cache/viewer/`. That takes about two minutes for the whole country, and
later starts take seconds. The map libraries and the OpenFreeMap base map load
from the internet. Design notes are in [docs/viewer-design.md](docs/viewer-design.md).

## From Python

The CLI is a thin wrapper over the package:

```python
from valma_bike_and_walk import network_from_links
from valma_bike_and_walk.assignment import assign_zone_traffic
from valma_bike_and_walk.demand import demand_matrix, read_demand_long
from valma_bike_and_walk.links import read_links
from valma_bike_and_walk.matrix import zone_travel_time_matrix
from valma_bike_and_walk.zones import load_zones

links = read_links("output/network.gpkg", "bike")      # a plain GeoDataFrame
links.loc[links["surface"] == "gravel", "speed_override_kmh"] = 8.0
network = network_from_links(links, "bike")

zones = load_zones(network, "taz.gpkg", id_column="zone_id", points_per_zone=8)
seconds = zone_travel_time_matrix(network, zones, max_seconds=90 * 60,
                                  near_seconds=15 * 60, workers=8)
demand = demand_matrix(read_demand_long("od.csv"), zones.ids)
volume = assign_zone_traffic(network, zones, demand, near_seconds=15 * 60, workers=8)
```

- `zones.ids` gives the order of the matrix rows and columns and of the
  demand. `volume` has one value per directed edge, in the order of
  `network.link_id`.
- For one point per zone, use `centroids.load_centroids(...).drop_unsnapped()`
  with `matrix.travel_time_matrix` and `assignment.assign_traffic`, passing it
  `centroids.node_index`.
- `return_distance=True` returns `(seconds, metres)`.

## Layout

```
Scripts/valma_bike_and_walk/
├── cli.py           the commands: extract, dem, traffic, connect, build, matrix,
│                    assign, overlay, pipeline, view
├── config.py        coordinate systems, mode names, default paths
├── config_file.py   TOML settings files layered under the command line
├── cache.py         when a cached file is still current
├── osm.py           everything that talks to pyosmium            [stage 1]
├── signals.py       signalled junctions: which links pay a light
├── speeds.py        walking and cycling speed profiles
├── links.py         the link layer: schema, repair, direction, travel time
├── elevation.py     NLS elevation tiles: fetch, cache, profiles
├── traffic.py       car volumes from another network, matched onto the links
├── connectors.py    island connectors
├── network.py       RoutableNetwork: the graph as CSR arrays    [stage 2]
├── routing.py       Numba Dijkstra kernels and the thread pool
├── centroids.py     points, snapped to nodes
├── zones.py         zone polygons -> weighted access points
├── matrix.py        travel-time matrices, point or zone level
├── overlay.py       routed values over a full zone system's baseline
├── demand.py        OD demand (long, npz, OMX) as a sparse matrix
├── assignment.py    all-or-nothing assignment and select-link
├── gpkg.py          per-edge results drawn on the link layer
├── vector_io.py     vector file reading and writing (pyogrio/Arrow)
├── progress.py      progress lines with an ETA
├── pipeline.py      valma pipeline
├── valma.py         the interface VALMA calls
├── viewer/          valma view: server, tiles, routes, calibration, select-link
├── scenarios/       settings files
├── docs/            design notes, and running in EMME's Python
└── scripts/         benchmarks, counter comparisons, test-network clipping
```

Data flows one way: `osm` → `links` → `network` → `centroids` or `zones` →
`matrix` or `assignment` → `gpkg`.

## Development

From `Scripts`:

```bash
pipenv run pytest tests/bike_and_walk
pipenv run pytest tests/integration/test_bike_and_walk_routed.py   # inside the model system
```

The tests need no downloaded data. `tests/bike_and_walk/conftest.py` writes
small `.osm.pbf` files with pyosmium, so the extract is tested against real
parsing. `tests/bike_and_walk/reference/` holds the old SciPy routing, frozen,
as an oracle for the Numba kernels. The model-system test routes VALMA's test
zones, and the EMME test network's centroids, over
`tests/test_data/bike_and_walk/network.gpkg`, a thin cut of the national
network (see its README). The viewer tests are skipped without the
viewer packages.

The design depends on these invariants:

- **All pyosmium calls are in `osm.py`.** Everything else sees GeoDataFrames
  and numpy arrays.
- **The link layer is the only configuration surface.** Length and speed are
  derived from the table on every build, never trusted from a stale column.
- **`link_id` survives to the result.** Each directed edge names its row, so
  a new per-edge quantity must keep that alignment.
- **A search costs what it explores.** Kernels reset only what a search
  touched, and nothing per source is `n_nodes` long. Anything that scales with
  zones² stays sparse.
- **Parallel work is threads over GIL-free kernels** sharing one copy of
  everything. A new parallel step is a kernel plus a task list for
  `routing._run`.

## Licence

EUROPEAN UNION PUBLIC LICENCE v. 1.2 (EUPL-1.2)

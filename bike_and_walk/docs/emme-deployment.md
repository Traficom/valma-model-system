# Running this package inside EMME's Python

Notes from putting `valma_bike_and_walk` into the same interpreter as
OpenPaths EMME, so the VALMA model system can call it in process instead of
shelling out. Written 2026-11-04.

## How it is delivered now (2026-12-10)

The package lives in `valma-model-system` itself, in
`Scripts/valma_bike_and_walk`. `valma_travel.py` runs from `Scripts`, so the
package is imported from there and is never pip-installed. VALMA-UI downloads
`Scripts` and runs EMME's pip on `Scripts/requirements.txt`, which lists only
what EMME lacks (numba, llvmlite, scipy, geopandas, pyogrio), each pinned
exactly, plus EMME's own numpy, pandas, shapely and pyproj so nothing moves
them. The pins matter: unpinned, pip took the newest scipy, which needs a
newer numpy, and would have put numpy 2 and pandas 3 into the user's
site-packages ahead of EMME's.

`Scripts/Pipfile` carries the same pins for CI and development, and the
packages only needed to *prepare* link layers or to run this package's tests
(osmium, truststore, networkx, rasterio) as dev packages.

The sections below are the notes from getting it to run in EMME's Python, and
still explain the traps; the venv recipe in them is for development machines.

## Why in process at all

The integration with `valma-model-system` needs skims (time and distance),
multi-centroid zones and a link assignment. Two ways to get them:

- **Subprocess** — VALMA shells out to the `valma` CLI in its own venv and the
  two sides exchange OMX files. No dependency coupling whatsoever.
- **In process** — VALMA imports this package. No file round trip, no
  interpreter discovery, and `overlay()` becomes a numpy call on matrices
  already in memory.

In process is only possible if EMME's Python can host this package's
dependencies. EMME 23 ships Python 3.7, which cannot (this package needs
3.10+, and numba dropped 3.7 in 2021). **EMME 25.00.01 ships Python 3.11.9 and
can.**

## What EMME 25.00.01 already provides

Checked against `EMME 25.00.01\Python311\Lib\site-packages`:

| package | EMME has | this package needs |
|---|---|---|
| numpy | 1.26.2 | >=1.24 |
| pandas | 2.0.2 | >=2.0 |
| shapely | 2.0.1 | >=2.0 |
| pyproj | 3.5.0 | >=3.5 |
| openmatrix | 0.3.5.0 | >=0.3 |
| tables | 3.8.0 | (openmatrix) |
| fiona | 1.9.4.post1 | (geopandas backend) |
| packaging | 23.1 | — |

Missing, and needing installation for a VALMA run: `geopandas`, `pyogrio`,
`numba`, `llvmlite` and `scipy`, nothing else. All but geopandas are compiled
win_amd64 wheels, about 107 MB together.

That is the run-time set since 2026-12-10, when the dependencies were trimmed
to what a run on *prepared* link layers imports. Making those layers needs
`osmium` (reading the `.osm.pbf`) and `truststore` (the elevation download)
and happens on a development machine, not in EMME. `osm.py` imports osmium
only when a PBF is read, so the package imports without it; VALMA's settings
name no `area` or `bbox`, so no PBF is touched. `openpyxl` and `xlrd` were
dropped outright: nothing imported them. `rasterio` is only needed to read
cached elevation tiles.

Checked by installing into a fresh `--system-site-packages` venv on EMME
25.00.01 with `PYTHONNOUSERSITE=1` (pip installed exactly the five above), then
calling `valma.skims` and `valma.assign` on the national walk and bike layers
with osmium, openpyxl, xlrd, truststore, rasterio and pyarrow blocked from
import.

**numpy must not move.** EMME's compiled modules are built against 1.26.2.
A resolution pinned to it succeeds and — contrary to first expectations —
still picks up numba 0.68.1, the same version this project develops against.
Every package in the resolved set has a prebuilt win_amd64 wheel, so no
compiler is needed.

## Install recipe

A venv built from EMME's interpreter with `--system-site-packages`, so `inro`
and EMME's own packages stay visible and nothing under `Program Files` is
written. Removing the venv is a complete undo.

```powershell
$EMME = "C:\Program Files\Bentley\OpenPaths\EMME 25.00.01\Python311\python.exe"
$PY   = "C:\valma-bw\venv\Scripts\python.exe"

& $EMME -m venv --system-site-packages C:\valma-bw\venv
```

Constraints — everything EMME ships, pinned so pip cannot move it:

```
numpy==1.26.2
pandas==2.0.2
shapely==2.0.1
pyproj==3.5.0
openmatrix==0.3.5.0
tables==3.8.0
fiona==1.9.4.post1
packaging==23.1
```

Then install, and check the dry run first — nothing should want to move numpy,
and nothing should need building:

```powershell
& $PY -m pip install --dry-run -c emme25-constraints.txt C:\valma-bw\valma_bike_and_walk
& $PY -m pip install           -c emme25-constraints.txt C:\valma-bw\valma_bike_and_walk
```

Do **not** use `pip install --user`: EMME puts
`AppData\Roaming\Python\Python311\site-packages` first on `sys.path`, and it is
shared with any other Python 3.11 on the machine.

**The per-user folder is on the venv's path too, ahead of EMME's packages.** A
`--system-site-packages` venv reads the venv first, then
`AppData\Roaming\Python\Python311\site-packages`, then EMME's. Anything the venv
lacks is taken from the per-user folder if it is there, whatever version it
holds, and that folder differs per Windows user and per machine. Found
2026-11-05: geopandas, openpyxl and et_xmlfile came only from there, and its
shapely 2.1.0 and pyproj 3.7.1 shadowed EMME's 2.0.1 and 3.5.0. So give the
venv everything the package imports, at EMME's versions where EMME has them:

```powershell
& $PY -m pip install --no-deps --ignore-installed `
    geopandas==1.0.1 pyogrio==0.10.0 shapely==2.0.1 pyproj==3.5.0
```

Setting `PYTHONNOUSERSITE=1` for the model run is the other way round this: it
leaves the per-user folder off the path altogether, so EMME's own shapely and
pyproj are the ones imported.

pyogrio is what makes reading a national link layer take a minute: without it
geopandas falls back to EMME's fiona, which reads row by row and took 21
minutes for the 4.3 million walk links. It carries its own GDAL (3.9.1, beside
fiona's 3.6.4); the two have run in one process with EMME throughout testing
without trouble. `--no-deps` keeps it from moving EMME's numpy or `packaging`.

`--ignore-installed` makes pip install into the venv even though it can see a
copy elsewhere. Check with `& $PY -I -c "import valma_bike_and_walk.valma"`:
`-I` leaves the per-user folder out, so it fails if anything still comes from
there.

For development, `& $PY -m pip install --no-deps -e C:\valma-bw\valma_bike_and_walk`
makes the venv follow the working copy instead of a snapshot.

## Known traps

- **`pip install pytest` moves `packaging`.** pytest 9 wants a newer
  `packaging` than EMME's 23.1 and will shadow it in the venv. Harmless in
  itself (pure Python), but pin `packaging==23.1` and use `pytest<9` if you
  want the venv to mirror production exactly.
- **`pyproj` and `shapely` belong in the venv, at EMME's versions.** Removing
  the venv's copies so EMME's are used looks tidier, but it lets the per-user
  folder's copies win instead (see above). Install `geopandas` with
  `--no-deps`, and `pyogrio` explicitly, so nothing pulls in newer numpy or
  `packaging` along the way.
- **numpy 1 vs 2 differences are invisible on a developer machine.** See
  below; this cost a day.

## numpy 1 is the deployment target, and CI does not test it

This package has no CI, and developers run numpy 2. EMME runs numpy 1.26.2,
and the two differ in ways that are silent until they are not.

One such bug was found and fixed in `network._hilbert_keys`: the expression
`s * s * ((3 * rx) ^ ry)`, with `rx`/`ry` boolean arrays, takes the platform's
default integer width for `3 * rx`. That is **int32 on Windows under numpy 1**
and int64 under numpy 2 (NEP 50). At `_HILBERT_BITS = 16` the first level
computes `32768 * 32768 * 3 = 3,221,225,472`, past int32, so it wrapped and
scrambled the node ordering — producing `Node index out of range` errors,
halved route distances, and a Hilbert curve whose consecutive points were 63
cells apart instead of 1. The fix casts to int64 explicitly.

Note that **no test running on numpy 2 can catch this class of bug.** The
oracle test added alongside the fix (`test_hilbert_keys_match_an_arbitrary_precision_reference`)
compares against pure-Python integers and is worth having, but it passes with
the broken line on numpy 2. The only real guard is running the suite against
numpy 1.26 — worth a CI job pinning it.

Expected suite result on either numpy, as of this commit: **553 passed, 2
failed**. The two failures are in `test_elevation.py`
(`test_steep_profile_changes_next_to_structures_are_removed` and
`test_a_steep_but_believable_hill_is_untouched`), pre-existing on the
`routing-signal-fixes` branch and unrelated to deployment.

## Resolved: fiona cannot find proj.db

`python -m tests.emme_only.test_assignment` from `valma-model-system` failed at
the very end, writing its result GeoPackage:

```
fiona.errors.CRSError: The EPSG code is unknown.
PROJ: proj_create_from_database: Cannot find proj.db
```

**Cause: `valma-model-system` itself, not the venv's packages.**
`Scripts/datahandling/resultdata.py` sets, before importing fiona:

```python
os.environ["PROJ_DATA"] = (sys.exec_prefix
                           + "\\Lib\\site-packages\\fiona\\proj_data")
```

That assumes fiona lives under `sys.exec_prefix`. In EMME's own interpreter it
does. In a `--system-site-packages` venv, `sys.exec_prefix` is the venv
(`C:\valma-bw\venv`) while fiona is still EMME's copy, so `PROJ_DATA` points
at a directory that does not exist. `PROJ_DATA` outranks both fiona's bundled
data and `PROJ_LIB`, so PROJ finds nothing.

Verified 2026-11-04: the same line, then a fiona GPKG write with EPSG:3067,
succeeds under `$EMME` and fails under `$PY` with exactly the error above. A
plain fiona write *without* that line succeeds in both, with or without the
machine-wide `PROJ_LIB` (see below) set. The earlier control experiment
(`from_epsg(3067)` alone) passes in both, so it could not tell them apart.

**Fix (in `valma-model-system`):** find fiona's real location without importing
it:

```python
import importlib.util
_fiona = importlib.util.find_spec("fiona")
os.environ["PROJ_DATA"] = os.path.join(
    os.path.dirname(_fiona.origin), "proj_data")
```

It still overrides on purpose, which matters for the next point.

**Unrelated machine setting worth knowing about:** PostgreSQL 15/PostGIS sets
the machine-wide variables `PROJ_LIB` (to
`C:\Program Files\PostgreSQL\15\share\contrib\postgis-3.3\proj`) and
`GDAL_DATA` (to PostgreSQL's `gdal-data`). Every Python on the machine
inherits them. They did not cause this failure, but a different PROJ/GDAL
version's data can break things in subtle ways. That is a good reason to keep
setting `PROJ_DATA` explicitly rather than drop the line.

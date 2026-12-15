# Running valma_bike_and_walk inside EMME's Python

VALMA calls this package in process, in OpenPaths EMME's own interpreter. This
note covers what that needs, and the problems found while setting it up.

## Why in process

VALMA needs walk and bike skims (time and distance) between EMME's centroids
or over multi-point zones, and a link assignment. Running the package in process avoids exchanging OMX
files and finding a second interpreter. It also makes the overlay a numpy
call on matrices that are already in memory.

This needs EMME 25: EMME 25.00.01 ships Python 3.11.9. EMME 23 ships Python
3.7, which numba no longer supports.

## How it is delivered

The package is in `Scripts/valma_bike_and_walk` and is never pip-installed.
`valma_travel.py` runs from `Scripts`, so the package is imported from there.

VALMA-UI installs `Scripts/requirements.txt` with EMME's pip
(`pip install --user -r requirements.txt`). The file lists only what EMME
lacks, each pinned exactly:

- numba 0.68.1 and llvmlite 0.50.0;
- scipy 1.16.3;
- geopandas 1.0.1 and pyogrio 0.10.0.

It also pins EMME's own numpy 1.26.2, pandas 2.0.2, shapely 2.0.1 and pyproj
3.5.0, so nothing can move them. Every package has a prebuilt win_amd64 wheel,
so no compiler is needed.

`Scripts/Pipfile` has the same pins for CI and development. Its dev packages
(osmium, truststore, networkx, pytest) are only needed to build networks and
run the tests, not for a model run. `osm.py` imports osmium only when a PBF is
read, and a model run reads none.

**numpy must not move.** EMME's compiled modules are built against numpy
1.26.2. Without pins, pip takes the newest scipy, which needs a newer numpy,
and would install numpy 2 and pandas 3 ahead of EMME's.

**pyogrio matters for speed.** Without it, geopandas falls back to EMME's
fiona, which took 21 minutes to read the 4.3 million walk links. pyogrio
brings its own GDAL (3.9.1, beside fiona's 3.6.4). The two have run in one
process with EMME without trouble.

## A development venv

A venv built from EMME's interpreter with `--system-site-packages` keeps
`inro` and EMME's packages visible, and writes nothing under
`Program Files`. Deleting the venv undoes it completely.

```powershell
$EMME = "C:\Program Files\Bentley\OpenPaths\EMME 25.00.01\Python311\python.exe"
& $EMME -m venv --system-site-packages C:\valma-bw\venv
$PY = "C:\valma-bw\venv\Scripts\python.exe"

& $PY -m pip install --dry-run -r Scripts\requirements.txt   # nothing should move numpy
& $PY -m pip install --ignore-installed -r Scripts\requirements.txt
& $PY -I -c "import numba, scipy, geopandas, pyogrio"         # -I: per-user folder left out
```

Run VALMA from `Scripts` with `$PY`. Do not pip-install `valma_bike_and_walk`
into the venv. An installed or editable copy, such as one left from the old
standalone repository, shadows `Scripts/valma_bike_and_walk` when Python
starts outside `Scripts`.

### The per-user folder

EMME and any `--system-site-packages` venv read
`%APPDATA%\Python\Python311\site-packages` **before** EMME's own packages.
VALMA-UI installs there, and every Python 3.11 on the machine shares the
folder. Whatever is in it wins over EMME's copy, at whatever version it has.
In one case (2026-11-05), shapely 2.1.0 and pyproj 3.7.1 in the folder
shadowed EMME's 2.0.1 and 3.5.0.

Either install everything the package needs into the venv at EMME's versions
(`--ignore-installed`, as above), or set `PYTHONNOUSERSITE=1` for the run.

### Other traps

- **`pip install pytest` moves `packaging`.** pytest 9 wants a newer
  `packaging` than EMME's 23.1. This is harmless, but pin `packaging==23.1` and
  `pytest<9` if the venv should match production exactly.
- **The emmebank is locked while a test holds it.**
  `tests/emme_only/test_assignment.py` opens the EMME project when it is
  imported, so another process cannot open the same project at the same time.

## numpy 1 on Windows

The model runs numpy 1.26.2. numpy 1 and 2 differ in ways that tests on numpy 2
cannot catch.

In `network._hilbert_keys`, the expression `s * s * ((3 * rx) ^ ry)`, with
boolean `rx` and `ry`, took the platform's default integer width. That is
int32 on Windows under numpy 1, and int64 under numpy 2 (NEP 50). At 16 bits,
`32768 * 32768 * 3` overflowed int32 and scrambled the node order. The
symptoms were `Node index out of range` errors and halved route distances.

The fix casts to int64. `test_hilbert_keys_match_an_arbitrary_precision_reference`
checks the result against Python integers. CI runs on Windows with the
Pipfile's numpy 1.26.2, so this class of bug is now tested.

## fiona and proj.db

`Scripts/datahandling/resultdata.py` sets `PROJ_DATA` to fiona's bundled PROJ
data before importing fiona. It used to build that path from
`sys.exec_prefix`. In a `--system-site-packages` venv, `sys.exec_prefix` is
the venv, while fiona is EMME's copy. The path did not exist, and writing a
GeoPackage failed:

```
fiona.errors.CRSError: The EPSG code is unknown.
PROJ: proj_create_from_database: Cannot find proj.db
```

`resultdata.py` now finds fiona without importing it:

```python
_fiona = importlib.util.find_spec("fiona")
os.environ["PROJ_DATA"] = os.path.join(os.path.dirname(_fiona.origin), "proj_data")
```

It still overrides `PROJ_DATA` on purpose. PostgreSQL with PostGIS sets a
machine-wide `PROJ_LIB` and `GDAL_DATA`, which every Python inherits. Data
from another PROJ or GDAL version can break things in subtle ways.

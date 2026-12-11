"""Elevation: fetched from the National Land Survey, tiled and cached on disk.

MML publishes no whole-country GeoTIFF to download. What it publishes is a WCS
2.0.1 query service that cuts an arbitrary rectangle out of the 2 m laser-scanned
elevation model, and a request is capped at 10 km x 10 km and 5000 pixels a side.
So a "download the DEM" step is really a *tiling* step: cut the area we need into
tiles the service will serve, fetch the ones we do not already have, and keep
them.

The cache is the whole point. Tiles are cut on a fixed grid aligned to the
EPSG:3067 origin, so the same patch of Finland is always the same tile with the
same filename no matter which extent asked for it. Two runs over overlapping
areas share every tile they have in common, and a re-run downloads nothing.

Why a tile grid rather than one request per extent
--------------------------------------------------
An extent-shaped request is unshareable: shift the bbox by a metre and none of it
can be reused. Fixed tiles make the cache additive -- each run can only ever add
to what the next one finds already there.

Which tiles get fetched is decided from the *links*, not from their bounding box.
A rural network is mostly empty space, and asking per link means we pay for the
tiles the roads actually cross instead of the rectangle that contains them.

Only the strip along the links is kept
--------------------------------------
At 2 m a whole tile is 4000 px a side, and the tiles the links touch cover most
of the country: hundreds of gigabytes. But a profile only ever reads the pixels
under the links, and a strip a few tens of metres wide along every link is a
few per cent of that area. So a tile fetched for a link layer is stored as that
strip alone (:data:`CORRIDOR_CELL_M` cells along the links, grown by
:data:`CORRIDOR_GROW_CELLS`), everything else written as no-data, in whole
decimetres in 16 bits -- which compresses to a few gigabytes for all of
Finland. The strip a tile holds is recorded in the tile itself
(:data:`CORRIDOR_TAG`), so a later run can tell which of its links the tile
already covers. Links added or moved outside it make the tile fetch again, and
store the old strip and the new together; links moved a few metres stay inside
and cost nothing. A tile fetched whole (``valma dem --bbox``, or one cached
before the strip existed) holds everything and is never fetched again.

Coordinates
-----------
The service's native CRS is EPSG:3067, which is already
:data:`~valma_bike_and_walk.config.PROJECTED_CRS`. Nothing here reprojects a
raster; tile bounds, sample points and link geometry are all in the same metres.

Access
------
The service is free and unmetered but identified by a per-user API key, from
https://www.maanmittauslaitos.fi/rajapinnat/api-avaimen-ohje . Pass it as
``--api-key`` or set ``MML_API_KEY``. The data is CC BY 4.0: attribute the
National Land Survey of Finland in anything you publish from it.

TLS
---
On a corporate network the connection is often intercepted, and the certificate
that arrives is the inspector's rather than MML's. Python does not read the
Windows certificate store the way a browser does, so a root that Windows trusts
can still fail here. :func:`tls_context` prefers ``truststore``, which hands
verification to the operating system and so trusts whatever the machine already
trusts; verification can be turned off outright as a last resort.
"""

from __future__ import annotations

import base64
import http.client
import logging
import os
import sqlite3
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from valma_bike_and_walk.config import PROJECTED_CRS
from valma_bike_and_walk.links import (
    ASCENT_OVERRIDE_COLUMN,
    DESCENT_OVERRIDE_COLUMN,
    link_climb,
)
from valma_bike_and_walk.progress import Progress

logger = logging.getLogger(__name__)

#: Environment variable read when no key is passed explicitly.
API_KEY_ENV = "MML_API_KEY"

API_KEY_URL = "https://www.maanmittauslaitos.fi/rajapinnat/api-avaimen-ohje"

#: Environment variable that turns certificate verification off, for a network
#: whose TLS-inspecting root cannot be reached any other way. See
#: :func:`tls_context`.
INSECURE_ENV = "VALMA_INSECURE_TLS"


@dataclass(frozen=True)
class DemService:
    """A WCS coverage we can cut elevation tiles out of."""

    endpoint: str
    coverage: str
    #: Grid spacing of the coverage as published, in metres.
    native_resolution_m: float
    #: Largest rectangle the service will cut, per axis, in metres.
    max_extent_m: float
    #: Largest raster it will return, per axis, in pixels.
    max_pixels: int


#: The National Land Survey's 2 m elevation model, and the only elevation
#: coverage this service publishes -- the 10 m national model (KM10) is a
#: separate product of the file download service, not a coverage here. Coarser
#: grids come off this one coverage via WCS scaling.
MML_DEM = DemService(
    endpoint="https://avoin-karttakuva.maanmittauslaitos.fi/ortokuvat-ja-korkeusmallit/wcs/v2",
    coverage="korkeusmalli_2m",
    native_resolution_m=2.0,
    max_extent_m=10_000.0,
    max_pixels=5_000,
)

#: Grid spacings offered on the command line. The service will scale by any
#: factor, not just powers of two, so this list is a convenience rather than the
#: limit -- what actually has to hold is that the spacing divides the tile
#: exactly, which :func:`check_tile_size` is what enforces. Every entry here
#: divides :data:`DEFAULT_TILE_M`.
RESOLUTIONS_M: tuple[float, ...] = (
    2.0,
    4.0,
    5.0,
    8.0,
    10.0,
    16.0,
    20.0,
    25.0,
    32.0,
    50.0,
    100.0,
)

#: Default grid spacing to fetch at. 2 m is the native model and the only one
#: that resolves a street's own gradient rather than the hillside it sits on.
DEFAULT_RESOLUTION_M = 2.0

#: Tile edge in metres. Comfortably inside both service caps at every resolution
#: in :data:`RESOLUTIONS_M` (4000 px a side at 2 m), and a whole multiple of each
#: of them, so a tile never lands on a fractional pixel.
DEFAULT_TILE_M = 8_000

#: Tiles are fetched a few pixels larger than their grid cell.
#:
#: Not to close a seam -- there is no seam to close, because a point is looked up
#: in ``floor(coord / tile_m)`` and tiles are fetched over that same floor of
#: each link's bounds, so the tile a sample lands in is always one that was
#: fetched. The margin is for the *raster* edge: the service snaps a coverage to
#: its own pixel grid, and a request for exactly the cell can come back a pixel
#: short of it. Two pixels of slack means a sample right against the cell edge
#: still has data under it.
TILE_OVERLAP_PX = 2

#: Sample spacing along a link when reading its height profile.
PROFILE_SPACING_M = 25.0

#: Height changes below this between two consecutive samples are read as DEM
#: noise and dropped. Without it, sampling a flat road picks up the ditch and the
#: kerb either side of it and reports a climb that is not there -- the same
#: phantom-ascent problem a GPS track has.
DEAD_BAND_M = 0.5

#: Steepest grade a single profile step is believed at, as a fraction. The DEM
#: is a square grid laid over a world that is not: where a road runs along a
#: rock cut, a retaining wall or an embankment, a sample a metre off the road's
#: line -- or on the wrong side of a pixel edge -- lands on the cliff beside it,
#: and over a short step that reads as a 50 % climb. Finnish streets rarely pass
#: 15-20 %, so anything beyond this is taken to be the grid, not the street.
#: A lone sample jutting out past it on both sides is replaced by its
#: neighbours' mean; any other step past it is clipped back to it.
MAX_PROFILE_GRADE = 0.15

# A terrain-model spike at a bridge or tunnel can spill into its neighbouring
# link. Only steep changes are treated as that artefact; gentler grades remain.
STRUCTURE_ADJACENT_GRADE = 0.15

#: Value MML writes where it has no measurement.
NODATA = -9999.0

#: Cell size of the strip kept along the links, in metres. Every cell a link
#: passes through is kept, grown by :data:`CORRIDOR_GROW_CELLS` all round: the
#: strip is 10-20 m either side of the line, so a link nudged in QGIS still
#: reads from it.
CORRIDOR_CELL_M = 10.0
CORRIDOR_GROW_CELLS = 1

#: GeoTIFF metadata item a strip-only tile records its strip in: the cell size,
#: the cells a side, and the cells kept as zlib-compressed packed bits.
CORRIDOR_TAG = "VALMA_CORRIDOR"

#: Strip-only tiles store heights in whole decimetres, in 16 bits: Finland's
#: highest point is 1324 m, and the 5 cm this rounds by is a tenth of the
#: :data:`DEAD_BAND_M` a profile already ignores.
STORED_SCALE = 0.1
STORED_NODATA = -32768

_HTTP_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
#: Backs off 2, 4, 8, 16, 32 s: a minute is enough to ride out a Wi-Fi or
#: DNS blip that would otherwise end an hours-long download.
_MAX_ATTEMPTS = 6
_BACKOFF_SECONDS = 2.0
_TIMEOUT_SECONDS = 120.0

#: Big-endian and little-endian TIFF magic. A WCS error comes back as an XML
#: document, often under a 200, so the body has to be checked rather than trusted.
_TIFF_MAGIC = (b"II*\x00", b"MM\x00*")


# --------------------------------------------------------------------------
# The tile grid
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Tile:
    """One cell of the fixed EPSG:3067 grid, at one resolution."""

    col: int
    row: int
    tile_m: int
    resolution_m: float

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(min_e, min_n, max_e, max_n) of the grid cell itself."""
        return (
            float(self.col * self.tile_m),
            float(self.row * self.tile_m),
            float((self.col + 1) * self.tile_m),
            float((self.row + 1) * self.tile_m),
        )

    @property
    def request_bounds(self) -> tuple[float, float, float, float]:
        """The cell grown by :data:`TILE_OVERLAP_PX`, which is what we ask for."""
        pad = TILE_OVERLAP_PX * self.resolution_m
        min_e, min_n, max_e, max_n = self.bounds
        return (min_e - pad, min_n - pad, max_e + pad, max_n + pad)

    @property
    def filename(self) -> str:
        min_e, min_n, _, _ = self.bounds
        return f"E{int(min_e)}_N{int(min_n)}.tif"


def validate_resolution(resolution_m: float, service: DemService = MML_DEM) -> float:
    """
    A grid spacing the service can produce.

    Only the floor is fixed: the coverage is 2 m, so anything finer would be the
    service inventing detail. Above that it will scale by whatever factor is
    asked, which is why the pairing with a tile size -- not membership of
    :data:`RESOLUTIONS_M` -- is the check that matters.
    """
    resolution = float(resolution_m)
    if resolution < service.native_resolution_m:
        raise ValueError(
            f"Resolution {resolution:g} m is finer than the {service.coverage} "
            f"coverage's own {service.native_resolution_m:g} m grid."
        )
    return resolution


def check_tile_size(tile_m: int, resolution_m: float, service: DemService) -> int:
    """Fail early on a tile the service would refuse, or would round."""
    pixels = tile_m / resolution_m + 2 * TILE_OVERLAP_PX
    if tile_m > service.max_extent_m:
        raise ValueError(
            f"A {tile_m} m tile exceeds the service's {service.max_extent_m:.0f} m "
            "limit per axis."
        )
    if pixels > service.max_pixels:
        raise ValueError(
            f"A {tile_m} m tile at {resolution_m} m is {pixels:.0f} px, over the "
            f"service's {service.max_pixels} px limit. Use a coarser resolution "
            "or a smaller tile."
        )
    # The service fits whole pixels to the rectangle it is given. If the spacing
    # does not divide the tile, it does not refuse -- it silently returns a grid
    # of a slightly different spacing (3 m over an 8 km tile comes back at
    # 3.0007 m), and every sample after that is read off a raster whose geometry
    # is not the one the cache is named for.
    steps = tile_m / resolution_m
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError(
            f"A {resolution_m:g} m grid does not divide a {tile_m} m tile "
            f"exactly ({steps:.4f} px), so the service would return a slightly "
            "different spacing than the one asked for. Pick a resolution that "
            "divides the tile, or a tile that is a whole multiple of it."
        )
    return int(tile_m)


def tiles_for_bounds(
    bounds: Sequence[float],
    resolution_m: float = DEFAULT_RESOLUTION_M,
    tile_m: int = DEFAULT_TILE_M,
) -> list[Tile]:
    """Every tile a projected (min_e, min_n, max_e, max_n) box touches."""
    min_e, min_n, max_e, max_n = (float(v) for v in bounds)
    cols = range(int(np.floor(min_e / tile_m)), int(np.floor(max_e / tile_m)) + 1)
    rows = range(int(np.floor(min_n / tile_m)), int(np.floor(max_n / tile_m)) + 1)
    return [Tile(c, r, tile_m, resolution_m) for c in cols for r in rows]


def tiles_for_links(
    links: gpd.GeoDataFrame,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    tile_m: int = DEFAULT_TILE_M,
) -> list[Tile]:
    """
    Every tile the links themselves touch -- not their bounding box.

    A link's own bounds are used rather than its exact geometry: cheap,
    vectorised, and at worst it fetches a tile a diagonal link only clips the
    corner of. The saving over the whole extent's bounding box is the point, and
    on a sparse network it is most of the download.
    """
    geometry = _projected(links).geometry
    min_e, min_n, max_e, max_n = (a / tile_m for a in geometry.bounds.to_numpy().T)

    cells: set[tuple[int, int]] = set()
    for c0, r0, c1, r1 in zip(
        np.floor(min_e).astype(int),
        np.floor(min_n).astype(int),
        np.floor(max_e).astype(int),
        np.floor(max_n).astype(int),
    ):
        for col in range(c0, c1 + 1):
            for row in range(r0, r1 + 1):
                cells.add((col, row))

    tiles = [Tile(c, r, tile_m, resolution_m) for c, r in sorted(cells)]
    logger.info("%d link(s) touch %d DEM tile(s)", len(links), len(tiles))
    return tiles


def _projected(links: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if links.crs is None:
        raise ValueError("The link layer has no CRS, so it cannot be located.")
    if str(links.crs).upper() == PROJECTED_CRS:
        return links
    return links.to_crs(PROJECTED_CRS)


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------


def coverage_url(tile: Tile, service: DemService, api_key: str) -> str:
    """The WCS GetCoverage request for one tile."""
    min_e, min_n, max_e, max_n = tile.request_bounds
    params = [
        ("service", "WCS"),
        ("version", "2.0.1"),
        ("request", "GetCoverage"),
        ("CoverageID", service.coverage),
        ("SUBSET", f"E({min_e:.0f},{max_e:.0f})"),
        ("SUBSET", f"N({min_n:.0f},{max_n:.0f})"),
        ("format", "image/tiff"),
        ("geotiff:compression", "LZW"),
    ]
    # SCALEFACTOR 1 is the native grid; the service is happier without the
    # parameter at all than with a no-op one.
    scale = service.native_resolution_m / tile.resolution_m
    if scale != 1.0:
        params.append(("SCALEFACTOR", f"{scale:g}"))
    params.append(("api-key", api_key))

    query = urllib.parse.urlencode(params, safe="(),/:")
    return f"{service.endpoint}?{query}"


def _saved_user_variable(name: str) -> str | None:
    """
    A Windows user environment variable as saved, even if this process lacks it.

    Windows hands a program its environment when it starts, so a variable saved
    afterwards (setx, the Settings dialog) is missing from every terminal opened
    inside an editor that was already running -- until the editor restarts.
    """
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
    except OSError:
        return None
    return str(value) or None


def resolve_api_key(api_key: str | None = None) -> str:
    key = api_key or os.environ.get(API_KEY_ENV) or _saved_user_variable(API_KEY_ENV)
    if not key:
        raise ValueError(
            "The elevation service needs an API key. Pass --api-key or set "
            f"{API_KEY_ENV}. Keys are free, from {API_KEY_URL}."
        )
    return key


def resolve_insecure(insecure: bool | None = None) -> bool:
    """Explicit flag if given, otherwise whatever :data:`INSECURE_ENV` says."""
    if insecure is not None:
        return bool(insecure)
    return os.environ.get(INSECURE_ENV, "").strip().lower() in {"1", "true", "yes"}


def _strip_key(url: str) -> str:
    """The request URL with the key taken out, so it is safe to log or raise."""
    split = urllib.parse.urlsplit(url)
    kept = [
        (k, v) for k, v in urllib.parse.parse_qsl(split.query) if k.lower() != "api-key"
    ]
    return urllib.parse.urlunsplit(
        split._replace(query=urllib.parse.urlencode(kept, safe="(),/:"))
    )


@lru_cache(maxsize=None)
def tls_context(insecure: bool = False) -> ssl.SSLContext:
    """
    How certificates are verified, built once and shared by every request.

    The default asks ``truststore`` to verify against the operating system's own
    store, which is what makes this work behind TLS inspection: the appliance's
    root is already trusted by the machine (that is how a browser gets through),
    but Python's bundled roots have never heard of it. Without truststore
    installed this falls back to those bundled roots, and ``SSL_CERT_FILE``
    pointed at a CA bundle is the manual equivalent.

    ``insecure`` skips verification entirely. It is a genuine escape hatch --
    the payload is public open data -- but the API key travels in the query
    string, so whoever is in the middle gets to keep it.
    """
    if insecure:
        logger.warning(
            "Certificate verification is OFF for elevation requests. The "
            "response is unauthenticated and the API key is exposed to anyone "
            "in the path."
        )
        context = ssl.create_default_context()
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
        return context

    try:
        import truststore
    except ImportError:
        return ssl.create_default_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _certificate_error(error: Exception) -> ssl.SSLCertVerificationError | None:
    """The verification failure inside a URLError, if that is what this is."""
    for candidate in (error, getattr(error, "reason", None)):
        if isinstance(candidate, ssl.SSLCertVerificationError):
            return candidate
    return None


class ElevationUnreachable(RuntimeError):
    """The elevation service kept failing in ways that retrying might fix."""


#: Give up on a corridor download after this many tiles have exhausted their
#: retries: by then the network is down, not blinking.
_MAX_FAILED_TILES = 20


def _fetch(
    url: str,
    timeout: float = _TIMEOUT_SECONDS,
    context: ssl.SSLContext | None = None,
) -> bytes:
    """GET the URL, retrying the failures that are worth retrying."""
    request = urllib.request.Request(url, headers={"User-Agent": "valma_bike_and_walk"})
    context = context if context is not None else tls_context()
    last: Exception | None = None

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(
                request, timeout=timeout, context=context
            ) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            # A 4xx that is not rate limiting will not become a 200 by asking
            # again -- a bad key or a bad request needs the caller to change.
            if error.code not in _HTTP_RETRY_STATUS:
                raise RuntimeError(
                    f"{error.code} {error.reason} from the elevation service for "
                    f"{_strip_key(url)}"
                ) from error
            last = error
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
            # HTTPException covers a connection dropped mid-body (IncompleteRead)
            # or before the status line (RemoteDisconnected) -- both transient.
            # A rejected certificate is not going to be accepted on the fourth
            # go, and retrying only buries the one line that says what to do.
            certificate = _certificate_error(error)
            if certificate is not None:
                raise RuntimeError(
                    f"The elevation service's certificate could not be verified "
                    f"({getattr(certificate, 'verify_message', None) or certificate}"
                    "). On a "
                    "network that inspects TLS, the certificate that arrives is "
                    "the inspector's, and Python does not trust it just because "
                    "the machine does. Fixes, best first:\n"
                    "  * pip install truststore -- verify against the operating "
                    "system's own store, which already trusts it\n"
                    "  * set SSL_CERT_FILE to a CA bundle that includes your "
                    "organisation's root\n"
                    f"  * --insecure, or {INSECURE_ENV}=1, to skip verification "
                    "altogether -- this hands the API key to whoever is in the "
                    "middle"
                ) from error
            last = error

        if attempt < _MAX_ATTEMPTS:
            delay = _BACKOFF_SECONDS * 2 ** (attempt - 1)
            logger.warning(
                "Elevation request failed (%s), retrying in %.0fs [%d/%d]",
                last,
                delay,
                attempt,
                _MAX_ATTEMPTS,
            )
            time.sleep(delay)

    raise ElevationUnreachable(
        f"Elevation service unreachable after {_MAX_ATTEMPTS} attempts: {last}"
    )


def _check_is_tiff(payload: bytes, tile: Tile) -> None:
    if payload[:4] in _TIFF_MAGIC:
        return
    # WCS reports its errors as an XML document, sometimes under a 200 status.
    excerpt = payload[:400].decode("utf-8", errors="replace").strip()
    raise RuntimeError(
        f"The elevation service returned no GeoTIFF for tile {tile.filename}. "
        f"It said:\n{excerpt}"
    )


# --------------------------------------------------------------------------
# The strip along the links
# --------------------------------------------------------------------------


def _corridor_cells(tile_m: int) -> int:
    return int(round(tile_m / CORRIDOR_CELL_M))


def corridors_for_links(
    links: gpd.GeoDataFrame,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    tile_m: int = DEFAULT_TILE_M,
) -> dict[Tile, np.ndarray]:
    """
    The cells each tile needs to hold for these links.

    A boolean grid of :data:`CORRIDOR_CELL_M` cells per tile, north row first:
    every cell a link passes through. A tile stores these grown by
    :data:`CORRIDOR_GROW_CELLS` (:func:`_grow`), and is fetched again only when a
    link passes through a cell outside what it stores -- so a link nudged a few
    metres costs nothing.
    """
    _require_rasterio()
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    geometry = _projected(links).geometry.to_numpy()
    bounds = shapely.bounds(geometry) / tile_m
    c0 = np.floor(bounds[:, 0]).astype(np.int64)
    r0 = np.floor(bounds[:, 1]).astype(np.int64)
    c1 = np.floor(bounds[:, 2]).astype(np.int64)
    r1 = np.floor(bounds[:, 3]).astype(np.int64)

    # Which links each tile has to hold: most sit in one tile; walk the rest.
    by_tile: dict[tuple[int, int], list[np.ndarray]] = {}
    single = np.flatnonzero((c0 == c1) & (r0 == r1))
    if single.size:
        row_base = int(r0[single].min())
        keys = (c0[single] << 32) + (r0[single] - row_base)
        order = np.argsort(keys, kind="stable")
        unique, starts = np.unique(keys[order], return_index=True)
        ends = np.r_[starts[1:], order.size]
        for key, start, end in zip(unique, starts, ends):
            cell = (int(key >> 32), int((key & 0xFFFFFFFF) + row_base))
            by_tile.setdefault(cell, []).append(single[order[start:end]])
    for i in np.flatnonzero((c0 != c1) | (r0 != r1)):
        for col in range(c0[i], c1[i] + 1):
            for row in range(r0[i], r1[i] + 1):
                by_tile.setdefault((int(col), int(row)), []).append(np.array([i]))

    cells = _corridor_cells(tile_m)
    needed: dict[Tile, np.ndarray] = {}
    for (col, row), parts in by_tile.items():
        tile = Tile(col, row, tile_m, resolution_m)
        min_e, _, _, max_n = tile.bounds
        members = np.concatenate(parts)
        mask = rasterize(
            ((g, 1) for g in geometry[members]),
            out_shape=(cells, cells),
            transform=from_origin(min_e, max_n, CORRIDOR_CELL_M, CORRIDOR_CELL_M),
            fill=0,
            all_touched=True,
            dtype="uint8",
        ).astype(bool)
        if not mask.any():  # a link whose box touches the tile but not its line
            continue
        needed[tile] = mask
    logger.info("%d link(s) pass through %d DEM tile(s)", len(links), len(needed))
    return needed


def _grow(mask: np.ndarray) -> np.ndarray:
    """The cells kept around the ones the links pass through."""
    if not CORRIDOR_GROW_CELLS:
        return mask
    from scipy.ndimage import binary_dilation

    return binary_dilation(
        mask, structure=np.ones((3, 3), dtype=bool), iterations=CORRIDOR_GROW_CELLS
    )


def _encode_corridor(mask: np.ndarray) -> str:
    packed = zlib.compress(np.packbits(mask).tobytes(), 9)
    return f"{CORRIDOR_CELL_M:g}:{mask.shape[0]}:{base64.b64encode(packed).decode('ascii')}"


def _decode_corridor(value: str) -> np.ndarray:
    cell_m, cells, data = value.split(":", 2)
    if float(cell_m) != CORRIDOR_CELL_M:
        raise ValueError(
            f"The tile's strip is recorded in {cell_m} m cells, not {CORRIDOR_CELL_M:g} m."
        )
    n = int(cells)
    bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype=np.uint8))
    return bits[: n * n].reshape(n, n).astype(bool)


def _cell_index(coord: np.ndarray, origin: float, sign: float, cells: int) -> np.ndarray:
    """Strip cell of each coordinate, clamped to the tile (its overlap included)."""
    index = np.floor(sign * (np.asarray(coord) - origin) / CORRIDOR_CELL_M).astype(np.int64)
    return np.clip(index, 0, cells - 1)


# --------------------------------------------------------------------------
# The cache
# --------------------------------------------------------------------------


class DemCache:
    """A directory of elevation tiles, filled on demand and reused thereafter."""

    def __init__(
        self,
        root: Path,
        resolution_m: float = DEFAULT_RESOLUTION_M,
        tile_m: int = DEFAULT_TILE_M,
        service: DemService = MML_DEM,
        api_key: str | None = None,
        insecure: bool | None = None,
    ) -> None:
        self.root = Path(root)
        self.resolution_m = validate_resolution(resolution_m, service)
        self.tile_m = check_tile_size(tile_m, self.resolution_m, service)
        self.service = service
        self._api_key = api_key
        self.insecure = resolve_insecure(insecure)

    @property
    def directory(self) -> Path:
        """Tiles of one coverage at one resolution live together."""
        return self.root / f"{self.service.coverage}_{self.resolution_m:g}m"

    def path(self, tile: Tile) -> Path:
        return self.directory / tile.filename

    def tile_at(self, east: float, north: float) -> Tile:
        return Tile(
            int(np.floor(east / self.tile_m)),
            int(np.floor(north / self.tile_m)),
            self.tile_m,
            self.resolution_m,
        )

    def missing(self, tiles: Iterable[Tile]) -> list[Tile]:
        return [tile for tile in tiles if not self.path(tile).exists()]

    def stored_corridor(self, tile: Tile) -> np.ndarray:
        """
        The strip a cached tile holds: a boolean cell grid, all True for a tile
        held whole, all False for one not cached at all.
        """
        cells = _corridor_cells(self.tile_m)
        path = self.path(tile)
        if not path.exists():
            return np.zeros((cells, cells), dtype=bool)
        rasterio = _require_rasterio()
        with rasterio.open(path) as dataset:
            value = dataset.tags().get(CORRIDOR_TAG)
        if value is None:
            return np.ones((cells, cells), dtype=bool)
        return _decode_corridor(value)

    def ensure_corridor(self, links: gpd.GeoDataFrame, workers: int = 4) -> int:
        """
        Have the strip along every link cached, fetching only what is absent.

        A tile not cached yet is fetched and stored as the strip alone. A cached
        tile whose strip does not cover every link through it -- a link added or
        moved since -- is fetched again and stored with the old strip and the new
        together. Returns how many tiles were fetched.
        """
        needed = corridors_for_links(links, self.resolution_m, self.tile_m)
        outstanding: list[tuple[Tile, np.ndarray]] = []
        widened = 0
        for tile, mask in needed.items():
            have = self.stored_corridor(tile)
            if (mask & ~have).any():
                outstanding.append((tile, _grow(mask) | have))
                widened += int(have.any())
        if not outstanding:
            logger.info(
                "Every link's strip is already cached, in %d DEM tile(s) in %s",
                len(needed),
                self.directory,
            )
            return 0

        # Fail on a missing key now rather than once per tile inside the pool.
        resolve_api_key(self._api_key)
        logger.info(
            "Fetching %d of %d DEM tile(s) at %g m into %s (%d of them again, for "
            "links outside the strip they hold)",
            len(outstanding),
            len(needed),
            self.resolution_m,
            self.directory,
            widened,
        )
        # One tile that fails even after retries should not throw away the
        # hours spent on the others: carry on, and fail at the end. Every tile
        # fetched is already on disk, so running again picks up the rest.
        failed: list[tuple[Tile, Exception]] = []

        def fetch(job: tuple[Tile, np.ndarray]) -> None:
            try:
                self.fetch_corridor(*job)
            except ElevationUnreachable as error:
                logger.error("DEM tile %s failed: %s", job[0], error)
                failed.append((job[0], error))

        with Progress(len(outstanding), "  downloading tiles") as progress:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for _ in pool.map(fetch, outstanding):
                    progress.advance()
                    if len(failed) >= _MAX_FAILED_TILES:
                        pool.shutdown(cancel_futures=True)
                        break
        if failed:
            raise RuntimeError(
                f"{len(failed)} of {len(outstanding)} DEM tile(s) could not be "
                f"fetched (first: {failed[0][1]}). The rest are cached; run again "
                "to fetch only the missing ones."
            ) from failed[0][1]
        return len(outstanding) - len(failed)

    def fetch_corridor(self, tile: Tile, corridor: np.ndarray) -> Path:
        """
        Download one tile and store only ``corridor`` of it, compactly.

        Written to a ``.part`` and renamed, so a tile and the strip recorded in
        it are always replaced together, and an interrupted run leaves the tile
        that was there before.
        """
        rasterio = _require_rasterio()
        from rasterio.io import MemoryFile

        url = coverage_url(tile, self.service, resolve_api_key(self._api_key))
        payload = _fetch(url, context=tls_context(self.insecure))
        _check_is_tiff(payload, tile)

        with MemoryFile(payload) as memory, memory.open() as source:
            heights = source.read(1).astype(np.float64)
            transform = source.transform
            crs = source.crs
            nodata = source.nodata
        missing = ~np.isfinite(heights) | (heights == NODATA)
        if nodata is not None:
            missing |= heights == nodata

        # Each pixel's strip cell, by its centre.
        cells = corridor.shape[0]
        min_e, _, _, max_n = tile.bounds
        rows, cols = heights.shape
        east = transform.c + (np.arange(cols) + 0.5) * transform.a
        north = transform.f + (np.arange(rows) + 0.5) * transform.e
        keep = corridor[
            np.ix_(_cell_index(north, max_n, -1.0, cells), _cell_index(east, min_e, 1.0, cells))
        ]

        stored = np.full(heights.shape, STORED_NODATA, dtype=np.int16)
        good = keep & ~missing
        stored[good] = np.round(heights[good] / STORED_SCALE).astype(np.int16)

        destination = self.path(tile)
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(".tif.part")
        with rasterio.open(
            partial,
            "w",
            driver="GTiff",
            height=rows,
            width=cols,
            count=1,
            dtype="int16",
            nodata=STORED_NODATA,
            crs=crs,
            transform=transform,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="zstd",
            predictor=2,
        ) as target:
            target.write(stored, 1)
            target.scales = (STORED_SCALE,)
            target.update_tags(**{CORRIDOR_TAG: _encode_corridor(corridor)})
        os.replace(partial, destination)
        logger.debug(
            "Fetched %s, kept %.0f %% of it", destination.name, 100 * corridor.mean()
        )
        return destination

    # -- fetching ---------------------------------------------------------

    def fetch(self, tile: Tile) -> Path:
        """
        Download one tile, unless it is already here.

        The write is atomic: the body lands in a ``.part`` beside the target and
        is renamed only once it is complete and has been confirmed to be a
        GeoTIFF. An interrupted run therefore leaves no half-file that a later
        run would mistake for a cache hit.
        """
        destination = self.path(tile)
        if destination.exists():
            return destination

        url = coverage_url(tile, self.service, resolve_api_key(self._api_key))
        payload = _fetch(url, context=tls_context(self.insecure))
        _check_is_tiff(payload, tile)

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(".tif.part")
        partial.write_bytes(payload)
        os.replace(partial, destination)

        logger.debug("Fetched %s (%.1f MB)", destination.name, len(payload) / 1e6)
        return destination

    def ensure(self, tiles: Sequence[Tile], workers: int = 4) -> list[Path]:
        """
        Have every one of these tiles on disk, downloading only what is absent.

        Downloads run on a small thread pool because they are entirely I/O bound;
        the pool is deliberately modest, since this is a free public service and
        the point is to be a good citizen of it rather than to saturate it.
        """
        wanted = list(tiles)
        outstanding = self.missing(wanted)
        if not outstanding:
            logger.info(
                "All %d DEM tile(s) already cached in %s", len(wanted), self.directory
            )
            return [self.path(tile) for tile in wanted]

        # Fail on a missing key now rather than once per tile inside the pool.
        resolve_api_key(self._api_key)

        area_km2 = len(outstanding) * (self.tile_m / 1000.0) ** 2
        logger.info(
            "Fetching %d of %d DEM tile(s) at %g m (%.0f km2) into %s",
            len(outstanding),
            len(wanted),
            self.resolution_m,
            area_km2,
            self.directory,
        )
        if len(outstanding) > 500:
            logger.warning(
                "That is %d requests. A coarser --dem-resolution covers the same "
                "ground in fewer, smaller tiles.",
                len(outstanding),
            )

        with Progress(len(outstanding), "  downloading tiles") as progress:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                for _ in pool.map(self.fetch, outstanding):
                    progress.advance()

        return [self.path(tile) for tile in wanted]

    # -- reading ----------------------------------------------------------

    def sample(
        self, east: np.ndarray, north: np.ndarray, workers: int | None = None
    ) -> np.ndarray:
        """
        Height at each projected point, NaN where the DEM does not cover it.

        Points are grouped by tile -- one sort, however the caller ordered them --
        and each tile is read whole and indexed with numpy: the pixel a point
        falls in, as ``dataset.sample`` would pick, without a read per point.
        Tiles are read on ``workers`` threads (default: all cores but two);
        GDAL releases the GIL while it reads and decompresses.
        """
        rasterio = _require_rasterio()

        east = np.asarray(east, dtype=float)
        north = np.asarray(north, dtype=float)
        heights = np.full(east.shape, np.nan, dtype=float)
        if east.size == 0:
            return heights

        cols = np.floor(east / self.tile_m).astype(np.int64)
        rows = np.floor(north / self.tile_m).astype(np.int64)
        # One integer per tile: np.unique over rows (axis=0) is ~20x slower on
        # tens of millions of points. Tile rows stay far below 2**31 in metres.
        key, inverse = np.unique((cols << 32) + (rows - rows.min()), return_inverse=True)
        inverse = inverse.ravel()
        unique = np.column_stack([key >> 32, (key & 0xFFFFFFFF) + rows.min()])
        # Each tile's points as one contiguous run of `order`.
        order = np.argsort(inverse, kind="stable")
        bounds = np.searchsorted(inverse[order], np.arange(len(unique) + 1))

        def read(i: int) -> str | None:
            col, row = unique[i]
            tile = Tile(int(col), int(row), self.tile_m, self.resolution_m)
            path = self.path(tile)
            if not path.exists():
                return tile.filename
            selected = order[bounds[i] : bounds[i + 1]]
            with rasterio.open(path) as dataset:
                band = dataset.read(1)
                nodata = dataset.nodata
                scale = dataset.scales[0] if dataset.scales else 1.0
                corridor = dataset.tags().get(CORRIDOR_TAG)
                pixel_col, pixel_row = ~dataset.transform * (east[selected], north[selected])
            pixel_col = np.floor(pixel_col).astype(np.int64)
            pixel_row = np.floor(pixel_row).astype(np.int64)
            inside = (
                (pixel_row >= 0)
                & (pixel_row < band.shape[0])
                & (pixel_col >= 0)
                & (pixel_col < band.shape[1])
            )
            values = np.full(selected.size, np.nan)
            values[inside] = band[pixel_row[inside], pixel_col[inside]]
            values[values == NODATA] = np.nan
            if nodata is not None:
                values[values == nodata] = np.nan
            heights[selected] = values * scale
            if corridor is not None:
                # A point outside the strip the tile holds reads no-data, as the
                # sea would: counted, so the one is not mistaken for the other.
                kept = _decode_corridor(corridor)
                cells = kept.shape[0]
                min_e, _, _, max_n = tile.bounds
                within = kept[
                    _cell_index(north[selected], max_n, -1.0, cells),
                    _cell_index(east[selected], min_e, 1.0, cells),
                ]
                outside[i] = int((~within).sum())
            return None

        workers = max(1, (os.cpu_count() or 4) - 2) if workers is None else max(1, workers)
        logger.info(
            "Reading %d height(s) from %d DEM tile(s) on %d thread(s)",
            east.size,
            len(unique),
            workers,
        )
        missing: list[str] = []
        outside = np.zeros(len(unique), dtype=np.int64)
        with Progress(len(unique), "  reading tiles") as progress:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for absent in pool.map(read, range(len(unique))):
                    if absent is not None:
                        missing.append(absent)
                    progress.advance()
        if missing:
            logger.warning(
                "No cached DEM tile for %d of %d tile(s) (e.g. %s); leaving those NaN",
                len(missing),
                len(unique),
                ", ".join(missing[:3]),
            )
        if outside.any():
            logger.warning(
                "%d point(s) lie outside the strip their DEM tile holds, and read "
                "NaN; `valma dem` fetches the strip for the links it is given",
                int(outside.sum()),
            )
        return heights


def _require_rasterio():
    try:
        import rasterio
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading elevation tiles needs rasterio, which is an optional "
            "dependency: pip install rasterio. Downloading "
            "them does not."
        ) from error
    _prepare_gdal(rasterio)
    return rasterio


# --------------------------------------------------------------------------
# Making GDAL usable on a machine that has other GIS software on it
# --------------------------------------------------------------------------

#: Where GDAL looks for its PROJ database, newest name first.
PROJ_DATA_ENV: tuple[str, ...] = ("PROJ_DATA", "PROJ_LIB")

_gdal_prepared = False


def _prepare_gdal(rasterio) -> None:
    """Repair the PROJ path and stop GDAL repeating itself. Runs once."""
    global _gdal_prepared
    if _gdal_prepared:
        return
    _gdal_prepared = True
    _repair_proj_data(rasterio)
    _quieten_repeated_gdal_messages()


def _proj_layout_version(directory: Path) -> tuple[int, int] | None:
    """
    Layout version of the ``proj.db`` in this directory, None if there is none.

    PROJ refuses a database whose layout is older than the library reading it,
    and records that layout in the database itself, so this is the same number
    the complaint in the GDAL warning quotes.
    """
    database = directory / "proj.db"
    if not database.is_file():
        return None
    try:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            rows = dict(
                connection.execute(
                    "SELECT key, value FROM metadata "
                    "WHERE key LIKE 'DATABASE.LAYOUT.VERSION.%'"
                )
            )
        finally:
            connection.close()
        return (
            int(rows["DATABASE.LAYOUT.VERSION.MAJOR"]),
            int(rows["DATABASE.LAYOUT.VERSION.MINOR"]),
        )
    except (sqlite3.Error, KeyError, ValueError, OSError):
        return None


def _repair_proj_data(rasterio) -> None:
    """
    Point GDAL at a PROJ database it can actually read.

    ``PROJ_DATA`` (and the older ``PROJ_LIB``) is a machine-wide setting, and
    on Windows more or less anything that ships PROJ sets it -- PostgreSQL with
    PostGIS notably does. GDAL then reads *that* proj.db rather than the one
    rasterio brings with it, and if it is the older of the two, every single
    raster we open complains twice: once that the database layout is too old,
    and once that it therefore could not match the file's CRS against the EPSG
    registry. Six thousand tiles, twelve thousand warnings, and the CRS comes
    back as an unnamed local system instead of EPSG:3067.

    So when the database the environment points at is older than the one beside
    rasterio, we prefer rasterio's. GDAL reads the variable the first time it
    needs PROJ, which has not happened yet at import time, so setting it here is
    still early enough. A newer database is left alone -- someone who installed
    a current PROJ, with grid shifts we do not ship, should keep it. Nothing is
    set that was not already set: an environment that says nothing about PROJ
    already gets rasterio's own copy.
    """
    bundled = Path(rasterio.__file__).parent / "proj_data"
    bundled_version = _proj_layout_version(bundled)
    if bundled_version is None:  # pragma: no cover - a non-wheel rasterio
        return

    for variable in PROJ_DATA_ENV:
        current = os.environ.get(variable)
        if not current:
            continue
        # The variable is a search path, so one usable entry is enough.
        versions = [
            _proj_layout_version(Path(entry))
            for entry in current.split(os.pathsep)
            if entry
        ]
        if any(
            version is not None and version >= bundled_version for version in versions
        ):
            continue
        logger.info(
            "%s=%s has no PROJ database GDAL can read; using rasterio's at %s",
            variable,
            current,
            bundled,
        )
        os.environ[variable] = str(bundled)


class _SayItOnce(logging.Filter):
    """Pass each distinct message through the first time and no more."""

    def __init__(self) -> None:
        super().__init__()
        self._seen: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if message in self._seen:
            return False
        self._seen.add(message)
        return True


def _quieten_repeated_gdal_messages() -> None:
    """
    Let GDAL say each thing once instead of once per tile.

    GDAL's complaints are about the environment, not about the file in hand, so
    reading a few thousand tiles reproduces the same two or three lines a few
    thousand times and buries everything else. Deduplicating is not the same as
    silencing: whatever GDAL has to say is still said, in full, the first time
    it says it -- and ``--verbose`` is unaffected, since the filter drops
    repeats rather than lowering a level.
    """
    logging.getLogger("rasterio._env").addFilter(_SayItOnce())


# --------------------------------------------------------------------------
# Height profiles along links
# --------------------------------------------------------------------------

#: Sampler signature: projected (east, north) in, heights out.
Sampler = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _sample_positions(
    links: gpd.GeoDataFrame, spacing_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Points at a fixed spacing along every link.

    Returns (link_index, east, north, samples_per_link, step_m), where
    ``step_m`` is each link's actual distance between samples -- at most
    ``spacing_m``, and less on a short link. Sampling at a fixed
    spacing rather than at the geometry's own vertices matters both ways round:
    a long straight link has only two vertices and would otherwise hide a hill
    between them, and a densely drawn curve would otherwise be sampled far more
    heavily than it needs.
    """
    geometry = _projected(links).geometry.to_numpy()
    length = shapely.length(geometry)

    counts = np.maximum(2, np.ceil(length / spacing_m).astype(np.int64) + 1)
    total = int(counts.sum())

    offsets = np.zeros(counts.shape[0], dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])

    link_index = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    within = np.arange(total, dtype=np.int64) - np.repeat(offsets, counts)
    # Fractions 0..1 along each link, so the first and last sample land exactly
    # on its endpoints and z_u/z_v come out of the same pass.
    fraction = within / (np.repeat(counts, counts) - 1)

    distance = fraction * np.repeat(length, counts)
    plain_lines = np.all(
        (shapely.get_type_id(geometry) == shapely.GeometryType.LINESTRING)
        & (shapely.get_num_coordinates(geometry) >= 2)
    )
    if plain_lines:
        east, north = _interpolate_lines(geometry, link_index, distance)
    else:
        points = shapely.line_interpolate_point(np.repeat(geometry, counts), distance)
        east, north = shapely.get_x(points), shapely.get_y(points)
    step_m = length / (counts - 1)
    return link_index, east, north, counts, step_m


def _interpolate_lines(
    geometry: np.ndarray, link_index: np.ndarray, distance: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``shapely.line_interpolate_point`` for LineStrings, in numpy alone.

    The same points, without making a geometry object for each of tens of
    millions of samples: every vertex gets its distance along one running
    total over all the lines, a sample's distance is looked up in it with a
    binary search kept inside its own line, and the point is interpolated on
    the segment found.
    """
    coords, owner = shapely.get_coordinates(geometry, return_index=True)
    n_lines = geometry.shape[0]
    first = np.searchsorted(owner, np.arange(n_lines))
    last = np.searchsorted(owner, np.arange(n_lines), side="right") - 1

    segment = np.hypot(np.diff(coords[:, 0]), np.diff(coords[:, 1]))
    segment[owner[1:] != owner[:-1]] = 0.0  # no segment from one line to the next
    along = np.zeros(coords.shape[0])
    np.cumsum(segment, out=along[1:])

    target = along[first[link_index]] + distance
    start = np.searchsorted(along, target, side="right") - 1
    # Kept on one of the line's own segments, so the end lands on its last vertex.
    start = np.clip(start, first[link_index], np.maximum(last[link_index] - 1, first[link_index]))
    end = np.minimum(start + 1, last[link_index])
    span = along[end] - along[start]
    t = np.divide(target - along[start], span, out=np.zeros_like(span), where=span > 0)
    t = np.clip(t, 0.0, 1.0)
    east = coords[start, 0] + t * (coords[end, 0] - coords[start, 0])
    north = coords[start, 1] + t * (coords[end, 1] - coords[start, 1])
    return east, north


def _remove_grid_spikes(
    z: np.ndarray, link_index: np.ndarray, step_m: np.ndarray, max_grade: float
) -> tuple[np.ndarray, int]:
    """
    Replace lone samples that jut out implausibly steeply on both sides.

    A sample that landed on a cliff beside the road reads as a climb straight
    back down again. Requiring *both* steps to be too steep, and in opposite
    directions, is what keeps this off genuine hills: a real crest or valley
    floor is approached at a believable grade, so it is never touched, where a
    plain median filter would shave a step off every one of them.
    """
    if z.size < 3:
        return z, 0
    before = z[1:-1] - z[:-2]
    after = z[2:] - z[1:-1]
    middle = link_index[1:-1]
    # Within one link, so a sample's neighbours share its step length.
    interior = (link_index[:-2] == middle) & (link_index[2:] == middle)
    limit = max_grade * step_m[middle]
    with np.errstate(invalid="ignore"):
        spike = (
            interior
            & (np.abs(before) > limit)
            & (np.abs(after) > limit)
            & (np.sign(before) != np.sign(after))
        )
    z = z.copy()
    z[1:-1][spike] = 0.5 * (z[:-2][spike] + z[2:][spike])
    return z, int(spike.sum())


def link_profiles(
    links: gpd.GeoDataFrame,
    sampler: Sampler,
    spacing_m: float = PROFILE_SPACING_M,
    dead_band_m: float = DEAD_BAND_M,
    max_grade: float = MAX_PROFILE_GRADE,
    context: gpd.GeoDataFrame | None = None,
) -> pd.DataFrame:
    """
    Read each link's height profile and reduce it to four columns.

    ``z_u`` / ``z_v``       height at the link's first and last vertex, metres.
    ``ascent_m``            metres climbed following the digitised direction.
    ``descent_m``           metres dropped following it.

    Ascent and descent are kept apart rather than netted off, because the cost of
    a link that goes up ten metres and back down again is nothing like the cost
    of a flat one, and because the two swap places when the link is traversed
    backwards -- which is exactly the asymmetry the routing needs.

    ``sampler`` is injected rather than fixed so the reduction can be tested
    against a known surface, and so a caller with elevation from somewhere other
    than :class:`DemCache` can use it.

    Links tagged ``bridge`` or ``tunnel`` are forced flat. MML's model is a
    *terrain* model: it reports the valley floor under a bridge and the hilltop
    over a tunnel, so sampling one produces a violent climb that is not on the
    route. Flat is wrong for a bridge that genuinely rises, but it is wrong by
    far less, and ``ascent_override_m`` / ``descent_override_m`` are there for
    the ones that matter.

    ``context`` is the whole layer when ``links`` is only part of it: a bridge
    left out of ``links`` still marks the links touching it as next to one.

    No step is believed steeper than ``max_grade`` (see
    :data:`MAX_PROFILE_GRADE`): a lone spike is interpolated out, and any other
    step past the cap is clipped to it, keeping its direction.
    """
    logger.info(
        "Laying out sample points every %g m along %d link(s)", spacing_m, len(links)
    )
    link_index, east, north, counts, step_m = _sample_positions(links, spacing_m)
    z = np.asarray(sampler(east, north), dtype=float)
    if z.shape != east.shape:
        raise ValueError(
            f"The sampler returned {z.shape} heights for {east.shape} points."
        )

    z, spikes = _remove_grid_spikes(z, link_index, step_m, max_grade)
    if spikes:
        logger.info(
            "Interpolated over %d DEM spike(s) steeper than %g %% both ways",
            spikes,
            100 * max_grade,
        )

    n = len(links)
    first = np.zeros(counts.shape[0], dtype=np.int64)
    np.cumsum(counts[:-1], out=first[1:])
    last = first + counts - 1

    step = z[1:] - z[:-1]
    same_link = link_index[1:] == link_index[:-1]
    step = step[same_link]
    owner = link_index[1:][same_link]

    unknown = ~np.isfinite(step)
    if unknown.any():
        logger.warning(
            "%d of %d profile steps had no DEM value and were read as flat",
            int(unknown.sum()),
            step.shape[0],
        )
        step = np.where(unknown, 0.0, step)

    # Kept unclipped for the structure-adjacent check below: clipped, no link
    # could ever be steeper than max_grade, and that check would never fire.
    unclipped = np.where(np.abs(step) < dead_band_m, 0.0, step)

    # Capped before the dead band, so the two thresholds stay independent.
    limit = max_grade * step_m[owner]
    steep = np.abs(step) > limit
    if steep.any():
        logger.info(
            "Clipped %d of %d profile steps to a %g %% grade",
            int(steep.sum()),
            step.shape[0],
            100 * max_grade,
        )
        step = np.where(steep, np.sign(step) * limit, step)

    # The dead band goes on each step, not on the total: it is there to stop
    # noise accumulating, and a genuine slope survives it intact.
    step = np.where(np.abs(step) < dead_band_m, 0.0, step)

    profile = pd.DataFrame(
        {
            "z_u": z[first],
            "z_v": z[last],
            "ascent_m": np.bincount(owner, weights=np.maximum(step, 0.0), minlength=n),
            "descent_m": np.bincount(
                owner, weights=np.maximum(-step, 0.0), minlength=n
            ),
        },
        index=links.index,
    )

    flat = _structure_mask(links)
    if flat.any():
        logger.info("Forcing %d bridge/tunnel link(s) flat", int(flat.sum()))
        profile.loc[flat, ["ascent_m", "descent_m"]] = 0.0
        profile.loc[flat, "z_v"] = profile.loc[flat, "z_u"]

    unclipped_ascent = np.bincount(
        owner, weights=np.maximum(unclipped, 0.0), minlength=n
    )
    unclipped_descent = np.bincount(
        owner, weights=np.maximum(-unclipped, 0.0), minlength=n
    )
    _remove_structure_adjacent_spikes(
        links, profile, flat, context, (unclipped_ascent, unclipped_descent)
    )

    return profile


def _structure_mask(links: gpd.GeoDataFrame) -> np.ndarray:
    """Links carried on a bridge or through a tunnel, where the DEM lies."""
    mask = np.zeros(len(links), dtype=bool)
    for column in ("bridge", "tunnel"):
        if column in links.columns:
            values = links[column].astype("object")
            mask |= values.notna().to_numpy() & (values != "no").to_numpy()
    return mask


def _remove_structure_adjacent_spikes(
    links: gpd.GeoDataFrame,
    profile: pd.DataFrame,
    structure: np.ndarray,
    context: gpd.GeoDataFrame | None = None,
    unclipped: tuple[np.ndarray, np.ndarray] | None = None,
) -> None:
    """
    Discard steep DEM changes on links touching a bridge or tunnel.

    ``unclipped`` is each link's ascent and descent before the steps were
    clipped to :data:`MAX_PROFILE_GRADE`, which is what "steep" is judged on;
    without it, the profile's own (clipped) values are.
    """
    source = links if context is None else context
    source_structure = structure if context is None else _structure_mask(context)
    if not source_structure.any() or not {"u", "v"}.issubset(links.columns):
        return

    def ends(frame: gpd.GeoDataFrame) -> np.ndarray:
        return frame[["u", "v"]].apply(pd.to_numeric, errors="coerce").to_numpy()

    endpoints = ends(links)
    bridged = ends(source)[source_structure]
    structure_nodes = np.unique(bridged[np.isfinite(bridged)])
    adjacent = np.isin(endpoints, structure_nodes).any(axis=1) & ~structure
    if not adjacent.any():
        return

    length = shapely.length(_projected(links).geometry.to_numpy())
    if unclipped is None:
        ascent = profile["ascent_m"].to_numpy(dtype=float)
        descent = profile["descent_m"].to_numpy(dtype=float)
    else:
        ascent, descent = unclipped
    with np.errstate(divide="ignore", invalid="ignore"):
        ascent_grade = np.divide(
            ascent, length, out=np.zeros_like(ascent), where=length > 0
        )
        descent_grade = np.divide(
            descent, length, out=np.zeros_like(descent), where=length > 0
        )

    remove_ascent = adjacent & (ascent_grade > STRUCTURE_ADJACENT_GRADE)
    remove_descent = adjacent & (descent_grade > STRUCTURE_ADJACENT_GRADE)
    profile.loc[remove_ascent, "ascent_m"] = 0.0
    profile.loc[remove_descent, "descent_m"] = 0.0
    removed = int(remove_ascent.sum() + remove_descent.sum())
    if removed:
        logger.info(
            "Removed %d steep ascent/descent artefact(s) next to bridges/tunnels",
            removed,
        )


def add_elevation(
    links: gpd.GeoDataFrame,
    cache: DemCache,
    spacing_m: float = PROFILE_SPACING_M,
    workers: int = 4,
    remeasure: bool = False,
) -> gpd.GeoDataFrame:
    """
    Attach the elevation columns to a link layer, downloading what it needs.

    This is the one call the pipeline makes: it works out the strip along the
    links each tile must hold, fetches the tiles missing or holding too little of
    it, reads the profiles and returns the layer
    with ``z_u``, ``z_v``, ``ascent_m``, ``descent_m`` and empty
    ``ascent_override_m`` / ``descent_override_m`` added -- the same "an empty
    column is an invitation" convention ``speed_override_kmh`` follows.

    Only links with ``ascent_m`` or ``descent_m`` empty are measured -- new
    ones, or ones cleared by hand to have them measured again -- so a layer
    shared without its tile cache costs the next person only the tiles under
    what they add. ``remeasure`` measures every link instead. A link with both
    overrides filled in is left out either way: no tile is fetched for it and
    its DEM columns keep whatever they held. With only one override set, the
    DEM still measures the link, and routing takes the override where there
    is one.
    """
    links = links.copy()
    for column in (ASCENT_OVERRIDE_COLUMN, DESCENT_OVERRIDE_COLUMN):
        if column not in links.columns:
            links[column] = np.nan
    # Superseded by the two above, which say which direction they mean.
    links = links.drop(columns="grade_override", errors="ignore")
    for column in ("z_u", "z_v", "ascent_m", "descent_m"):
        if column not in links.columns:
            links[column] = np.nan

    overridden = _fully_overridden(links)
    measured = np.zeros(len(links), dtype=bool) if remeasure else _has_climb(links)
    measured &= ~overridden
    measure = ~overridden & ~measured
    if overridden.any():
        logger.info(
            "Leaving %d link(s) with both %s and %s set to their overrides",
            int(overridden.sum()),
            ASCENT_OVERRIDE_COLUMN,
            DESCENT_OVERRIDE_COLUMN,
        )
    if measured.any():
        logger.info(
            "Keeping the elevation %d link(s) already have (--remeasure-all to "
            "read them again)",
            int(measured.sum()),
        )
    skipped = int((~measure).sum())

    if measure.any():
        # Projected once here: each step below would otherwise reproject the
        # whole layer itself, which on a country is a quarter of a minute each.
        projected = _projected(links)
        subset = projected[measure]
        cache.ensure_corridor(subset, workers)
        profile = link_profiles(
            subset,
            cache.sample,
            spacing_m=spacing_m,
            context=projected if skipped else None,
        )
        for column in ("z_u", "z_v", "ascent_m", "descent_m"):
            links[column] = pd.to_numeric(links[column], errors="coerce").astype(float)
            links.loc[measure, column] = profile[column].to_numpy()
        covered = int(np.isfinite(profile["z_u"].to_numpy()).sum())
        logger.info(
            "Elevation attached to %d of %d link(s) measured; mean ascent %.2f m/km",
            covered,
            int(measure.sum()),
            _ascent_per_km(links),
        )
    else:
        logger.info("No link needed measuring; nothing fetched")
    return links


def _has_climb(links: gpd.GeoDataFrame) -> np.ndarray:
    """Links already carrying both ``ascent_m`` and ``descent_m``."""
    return np.logical_and.reduce(
        [
            np.isfinite(pd.to_numeric(links[column], errors="coerce").to_numpy(dtype=float))
            for column in ("ascent_m", "descent_m")
        ]
    )


def _fully_overridden(links: gpd.GeoDataFrame) -> np.ndarray:
    """Links whose climb is set by hand both ways, so the DEM has no say."""
    return np.logical_and.reduce(
        [
            np.isfinite(pd.to_numeric(links[column], errors="coerce").to_numpy(dtype=float))
            for column in (ASCENT_OVERRIDE_COLUMN, DESCENT_OVERRIDE_COLUMN)
        ]
    )


def _ascent_per_km(links: gpd.GeoDataFrame) -> float:
    total_m = float(np.nansum(link_climb(links)[0]))
    total_km = float(np.nansum(links["length_m"].to_numpy())) / 1000.0
    return total_m / total_km if total_km > 0 else 0.0


__all__ = [
    "API_KEY_ENV",
    "DEFAULT_RESOLUTION_M",
    "DEFAULT_TILE_M",
    "INSECURE_ENV",
    "RESOLUTIONS_M",
    "DemCache",
    "DemService",
    "MML_DEM",
    "Tile",
    "add_elevation",
    "corridors_for_links",
    "coverage_url",
    "link_profiles",
    "resolve_api_key",
    "resolve_insecure",
    "tiles_for_bounds",
    "tiles_for_links",
    "tls_context",
]

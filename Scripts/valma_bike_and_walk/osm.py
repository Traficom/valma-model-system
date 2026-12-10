"""Everything that talks to pyosmium and the .osm.pbf file.

This is stage one of the pipeline: a PBF goes in, a table of *links* comes out.
A link is one stretch of way between two junctions -- so the interstitial nodes
that only carry a bend in the road never reach the graph at all, and every row
is something a person could sensibly select and edit in QGIS.

Keeping the osmium calls in one module means the rest of the package deals only
with plain GeoDataFrames and numpy arrays.

Why one streaming pass is enough
--------------------------------
osmium reads the file as a stream and holds only a node-coordinate index, so
peak memory tracks the *network* rather than the file. A country therefore fits
in one pass, and nothing here splits the extent up to get through it.
"""

from __future__ import annotations

import array
import logging
from typing import TYPE_CHECKING, Iterator, Mapping, Protocol, Sequence, cast

import geopandas as gpd
import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import base as shapely_base
from shapely.geometry import box

from valma_bike_and_walk.config import (
    PROJECTED_CRS,
    WGS84,
    Settings,
    validate_mode,
)
from valma_bike_and_walk.links import CROSSING_SHARE_COLUMN, PATH_HIGHWAYS
from valma_bike_and_walk.signals import (
    CROSSING_ENTRY_HIGHWAY,
    signal_codes,
    split_crossing_entries,
)
from valma_bike_and_walk.vector_io import read_vector, write_vector

if TYPE_CHECKING:
    import osmium

logger = logging.getLogger(__name__)


def _osmium():
    """
    pyosmium, imported only when a PBF is actually read.

    A run on prepared link layers -- VALMA's, inside EMME -- never reads one,
    so pyosmium is a development package (Scripts/Pipfile) rather than a
    model requirement, and this module still has to import without it: the
    network and CLI modules import it for :func:`resolve_clip`, which needs no
    PBF unless an area is named.
    """
    try:
        import osmium
    except ImportError as error:
        raise ImportError(
            "Reading an .osm.pbf needs pyosmium, which is not installed. "
            "Model runs on prepared link layers do not need it; to prepare "
            "them, install the development packages: pipenv install --dev"
        ) from error
    return osmium

#: Way tags carried through to the link layer. Everything else is dropped at
#: read time -- the tag dictionaries are most of a PBF's bulk, and the two that
#: set travel speed (highway, surface) plus the direction tags are all the
#: pipeline downstream ever reads.
WAY_TAGS: tuple[str, ...] = (
    "highway",
    "surface",
    "segregated",
    "cycleway",
    "cycleway:left",
    "cycleway:right",
    "cycleway:both",
    "crossing",
    "oneway",
    "oneway:bicycle",
    "bicycle",
    "bicycle:forward",
    "bicycle:backward",
    "junction",
    "name",
    "bridge",
    "tunnel",
)


def _multi(value: str) -> list[str]:
    """Split an OSM multi-value tag (``access=private;delivery``) into its parts."""
    return [part.strip() for part in value.split(";")] if ";" in value else [value]


class Tags(Protocol):
    """What both a plain dict and osmium's own ``TagList`` offer us."""

    def get(self, key: str, default: str | None = None) -> str | None: ...

    def __contains__(self, key: str, /) -> bool: ...


class WayFilter:
    """An "exclude" tag filter: a way is dropped if any listed value matches.

    The tables mirror OSMnx's ``walk`` and ``bike`` network filters, with its
    regular expressions written out as the values they match. Multi-value tags
    match if *any* of their parts is listed, again as OSMnx does.
    """

    def __init__(self, excluded: Mapping[str, Sequence[str]]) -> None:
        self.excluded = {key: frozenset(values) for key, values in excluded.items()}

    def keeps(self, tags: Tags) -> bool:
        if "highway" not in tags:
            return False
        for key, bad in self.excluded.items():
            value = tags.get(key)
            if value is not None and any(part in bad for part in _multi(value)):
                return False
        return True


# Not a physical, routable way -- either not built yet, not there any more, or
# not part of the street network at all.
_ALWAYS_EXCLUDED_HIGHWAY = [
    "abandoned",
    "construction",
    "no",
    "planned",
    "platform",
    "proposed",
    "raceway",
    "razed",
    "rest_area",
    "services",
]

_MOTOR_HIGHWAY = ["motor", "motorway", "motorway_link"]

#: Walkable ways. Service roads stay: a parking aisle is walkable even if it is
#: not a pleasant walk. Ways whose sidewalk is mapped separately are dropped, so
#: the sidewalk is not counted twice.
#:
#: Cycleways stay too, unlike OSMnx's filter. In Finland the shared foot and
#: cycle path is tagged ``highway=cycleway`` (with ``foot=designated``), and it
#: is very often the separately mapped sidewalk a road's ``sidewalk=separate``
#: points at -- dropping both would leave the street with no walkable way at
#: all. A cycleway walkers may not use says so with ``foot=no``, and one with
#: its own footway alongside with ``foot=use_sidepath``.
WALK_FILTER = WayFilter(
    {
        "area": ["yes"],
        "access": ["private"],
        "highway": _ALWAYS_EXCLUDED_HIGHWAY + ["bus_guideway"] + _MOTOR_HIGHWAY,
        "foot": ["no", "use_sidepath"],
        "service": ["private"],
        "sidewalk": ["separate"],
        "sidewalk:both": ["separate"],
        "sidewalk:left": ["separate"],
        "sidewalk:right": ["separate"],
    }
)

#: Cyclable ways. Footways, steps and elevators stay: shared-use paths are
#: often only tagged footway, and stairs or a lift can still be part of a
#: real route -- the speed profile prices the dismount-and-push instead.
BIKE_FILTER = WayFilter(
    {
        "area": ["yes"],
        "access": ["private"],
        "highway": _ALWAYS_EXCLUDED_HIGHWAY
        + ["bus_guideway", "corridor", "escalator"]
        + _MOTOR_HIGHWAY,
        "bicycle": ["no"],
        "service": ["private"],
    }
)

WAY_FILTERS: dict[str, WayFilter] = {"walk": WALK_FILTER, "bike": BIKE_FILTER}

#: Column marking links read from ``highway=construction``.
CONSTRUCTION_COLUMN = "under_construction"


class _AsBuilt:
    """A way's tags with ``highway`` swapped for what it is being built into.

    ``highway=construction`` + ``construction=cycleway`` is a cycleway under
    roadworks -- usually an existing one being renovated, sometimes a new one
    about to open. Read as the cycleway, it goes through the mode's filter and
    speed profile like any other.
    """

    def __init__(self, tags: Tags, highway: str) -> None:
        self._tags = tags
        self._highway = highway

    def get(self, key: str, default: str | None = None) -> str | None:
        if key == "highway":
            return self._highway
        return self._tags.get(key, default)

    def __contains__(self, key: str, /) -> bool:
        return key == "highway" or key in self._tags


def _as_built(tags: Tags) -> _AsBuilt | None:
    """The as-built view of a ``highway=construction`` way, if it says what it
    is becoming. One without a type (or ``construction=yes``) has no speed to
    give it, so it stays out."""
    if tags.get("highway") != "construction":
        return None
    kind = (tags.get("construction") or "").strip()
    if not kind or kind in ("yes", "no", "construction") or ";" in kind:
        return None
    return _AsBuilt(tags, kind)


def filter_for(mode: str) -> WayFilter:
    validate_mode(mode)
    return WAY_FILTERS[mode]


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


class _WayBuffer:
    """Node refs, coordinates and tags of the ways we decided to keep.

    Flat ``array.array``s rather than lists of tuples: a country's walking
    network runs to tens of millions of node references, and boxed Python ints
    would cost several times what the finished network does.
    """

    def __init__(
        self,
        signal_nodes: set[int] | None = None,
        crossing_nodes: set[int] | None = None,
        light_nodes: set[int] | None = None,
    ) -> None:
        self.way_ids = array.array("q")
        self.refs = array.array("q")
        self.x = array.array("i")  # osmium's native 1e-7 degree integers
        self.y = array.array("i")
        self.counts = array.array("q")  # nodes per way
        self.tags: list[list[str | None]] = [[] for _ in WAY_TAGS]
        self.under_construction = array.array("b")
        self.signal_nodes = signal_nodes or set()
        self.crossing_nodes = crossing_nodes or set()
        self.light_nodes = light_nodes or set()

    def add(
        self,
        way: osmium.osm.Way,
        refs: list[int],
        xs: list[int],
        ys: list[int],
        tags: Tags | None = None,
        under_construction: bool = False,
    ) -> None:
        tags = way.tags if tags is None else tags
        self.way_ids.append(way.id)
        self.refs.extend(refs)
        self.x.extend(xs)
        self.y.extend(ys)
        self.counts.append(len(refs))
        self.under_construction.append(under_construction)
        for column, key in zip(self.tags, WAY_TAGS):
            column.append(tags.get(key))

    def __len__(self) -> int:
        return len(self.way_ids)


def _iter_ways(pbf_path, index_storage: str) -> Iterator[osmium.osm.Way]:
    """Stream the file's ways, each with its node coordinates filled in.

    Nodes have to be read for their coordinates, but only ways are yielded --
    the entity filter drops the nodes in C++ rather than crossing into Python
    tens of millions of times.
    """
    osmium = _osmium()
    processor = (
        osmium.FileProcessor(str(pbf_path), osmium.osm.NODE | osmium.osm.WAY)
        .with_locations(index_storage)
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        .with_filter(osmium.filter.KeyFilter("highway"))
    )
    # The entity filter guarantees ways, but the processor is typed as yielding
    # any OSM object.
    return cast(Iterator[osmium.osm.Way], iter(processor))


def _crossing_nodes(pbf_path) -> tuple[set[int], set[int], set[int]]:
    """
    Ids of the nodes a cyclist stops or yields at: (signalled, unsignalled,
    road lights). Road lights (``highway=traffic_signals``) are also in the
    signalled set; they are kept apart too because a junction with one is a
    real junction, not a mid-block pedestrian light (see :mod:`signals`).

    Signalled: signalled crossings and traffic lights, which cost the same wait.
    ``crossing:signals=no`` is the mapper saying the signals are for pedestrians
    only, so it wins over an inherited ``crossing=traffic_signals`` -- the node
    is then an unsignalled crossing.

    Unsignalled: every other crossing node -- ``crossing=marked``,
    ``uncontrolled``, ``zebra``, ``unmarked``, ``informal``... and a bare
    ``highway=crossing`` -- but not ``crossing=no``, which says there is none.
    Most crossings in Finland are mapped this way only, as the node where a
    path meets the road, with no separate crossing way.
    """
    osmium = _osmium()
    processor = (
        osmium.FileProcessor(str(pbf_path))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.NODE))
        .with_filter(osmium.filter.KeyFilter("crossing", "highway"))
    )
    signal_nodes: set[int] = set()
    crossing_nodes: set[int] = set()
    light_nodes: set[int] = set()
    for node in processor:
        highway = node.tags.get("highway")
        crossing = node.tags.get("crossing", "") or ""
        is_crossing_signal = (
            "traffic_signals" in crossing.split(";")
            and node.tags.get("crossing:signals") != "no"
        )
        if is_crossing_signal or highway == "traffic_signals":
            signal_nodes.add(int(node.id))
            if highway == "traffic_signals":
                light_nodes.add(int(node.id))
        elif (crossing or highway == "crossing") and crossing != "no":
            crossing_nodes.add(int(node.id))
    return signal_nodes, crossing_nodes, light_nodes


def _read_ways(
    settings: Settings, mode: str, clip_bounds: Sequence[float] | None
) -> _WayBuffer:
    way_filter = filter_for(mode)
    buffer = _WayBuffer(*_crossing_nodes(settings.require_pbf()))
    seen = 0

    if clip_bounds is None:
        min_lon = min_lat = -np.inf
        max_lon = max_lat = np.inf
    else:
        min_lon, min_lat, max_lon, max_lat = clip_bounds

    for way in _iter_ways(settings.require_pbf(), settings.index_storage):
        seen += 1
        tags: Tags = way.tags
        as_built = _as_built(tags) if settings.include_construction else None
        if as_built is not None:
            tags = as_built
        if not way_filter.keeps(tags):
            continue

        refs: list[int] = []
        xs: list[int] = []
        ys: list[int] = []
        inside = False
        for node in way.nodes:
            location = node.location
            if not location.valid():
                # A way clipped at the edge of a regional extract references
                # nodes the file does not carry. Dropping the whole way keeps
                # its geometry and its length honest.
                refs = []
                break
            refs.append(node.ref)
            xs.append(location.x)
            ys.append(location.y)
            if (
                not inside
                and min_lon <= location.lon <= max_lon
                and min_lat <= location.lat <= max_lat
            ):
                inside = True

        if len(refs) < 2 or not inside:
            continue
        buffer.add(way, refs, xs, ys, tags=tags, under_construction=as_built is not None)

    logger.info("Scanned %d highway ways, kept %d for mode %r", seen, len(buffer), mode)
    if settings.include_construction:
        logger.info(
            "  %d of them read through roadworks (highway=construction)",
            sum(buffer.under_construction),
        )
    if len(buffer) == 0:
        raise ValueError(
            f"No {mode} network found in {settings.pbf_path} for this extent."
        )
    return buffer


def _crossing_way_share(
    crossing: np.ndarray,
    way_of_position: np.ndarray,
    way_of_link: np.ndarray,
    signal_at_position: np.ndarray,
    crossing_at_position: np.ndarray,
    length_m: np.ndarray,
    n_ways: int,
) -> np.ndarray:
    """
    Each link's share of its crossing way's charge: its length over the way's.

    A crossing way (``footway=crossing`` with ``crossing=marked``, say) is split
    where it meets the road, and charging its tag on every piece charged one
    crossing twice; shared by length, the pieces add up to one. A way that
    carries a crossing *node* of the same kind gets 0, because the node is
    charged instead -- a signalled way by a signal node; an unsignalled way by
    any crossing or signal node. Ways without a crossing tag get 0.
    """
    tag = np.array(
        ["" if v is None or v != v else str(v).strip() for v in crossing], dtype=object
    )
    has_signal = np.bincount(
        way_of_position, weights=signal_at_position, minlength=n_ways
    ) > 0
    has_any = has_signal | (
        np.bincount(way_of_position, weights=crossing_at_position, minlength=n_ways) > 0
    )
    signalled = np.array(["traffic_signals" in t.split(";") for t in tag])
    unsignalled = (tag != "") & (tag != "no") & ~signalled
    charged = (signalled & ~has_signal[way_of_link]) | (unsignalled & ~has_any[way_of_link])
    way_length = np.bincount(way_of_link, weights=length_m, minlength=n_ways)[way_of_link]
    share = np.divide(
        length_m, way_length, out=np.zeros_like(length_m, dtype=float), where=way_length > 0
    )
    # A zero-length crossing way still counts once, spread evenly.
    pieces = np.bincount(way_of_link, minlength=n_ways)[way_of_link]
    share = np.where(way_length > 0, share, 1.0 / np.maximum(pieces, 1))
    return np.where(charged, share, 0.0)


def _junction_positions(
    refs: np.ndarray,
    counts: np.ndarray,
    extra_boundary_refs: set[int] | None = None,
) -> np.ndarray:
    """Boolean mask of the flat-ref positions where a link must start or end.

    A node splits the way if another way (or another part of the same way) also
    references it, and every way's own two ends split it as well. That is the
    exact topological simplification: what is left between two marks carries no
    junction, only shape.
    """
    boundary = np.zeros(refs.shape[0], dtype=bool)

    # Referenced more than once anywhere in the kept ways.
    order = np.argsort(refs, kind="stable")
    sorted_refs = refs[order]
    repeated = np.zeros(sorted_refs.shape[0], dtype=bool)
    same_as_next = sorted_refs[:-1] == sorted_refs[1:]
    repeated[:-1] |= same_as_next
    repeated[1:] |= same_as_next
    boundary[order] = repeated

    # Plus the first and last node of every way.
    ends = np.zeros(counts.shape[0] + 1, dtype=np.int64)
    np.cumsum(counts, out=ends[1:])
    boundary[ends[:-1]] = True
    boundary[ends[1:] - 1] = True
    if extra_boundary_refs:
        boundary |= np.isin(refs, list(extra_boundary_refs))
    return boundary


def _ragged_positions(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Flat indices of ``concatenate([arange(s, s + n) for s, n in ...])``."""
    total = int(lengths.sum())
    offsets = np.zeros(lengths.shape[0], dtype=np.int64)
    np.cumsum(lengths[:-1], out=offsets[1:])
    return (
        np.arange(total, dtype=np.int64)
        - np.repeat(offsets, lengths)
        + np.repeat(starts, lengths)
    )


def read_links(
    settings: Settings,
    mode: str,
    clip: shapely_base.BaseGeometry | None = None,
) -> gpd.GeoDataFrame:
    """
    Parse the PBF and return one row per junction-to-junction link.

    Columns: ``link_id``, ``osm_way_id``, ``u``, ``v`` (OSM node ids of the two
    ends), the tags in :data:`WAY_TAGS`, ``length_m`` and a WGS84 ``geometry``.
    ``link_id`` is this layer's own identity and is what every later stage joins
    results back on.
    """
    validate_mode(mode)

    buffer = _read_ways(settings, mode, clip.bounds if clip is not None else None)

    refs = np.frombuffer(buffer.refs, dtype=np.int64)
    counts = np.frombuffer(buffer.counts, dtype=np.int64)
    # osmium stores coordinates as 1e-7 degree integers; that is the full
    # precision OSM has, so this conversion is exact rather than a rounding.
    lon = np.frombuffer(buffer.x, dtype=np.int32) * 1e-7
    lat = np.frombuffer(buffer.y, dtype=np.int32) * 1e-7

    # Split at every crossing too, so a crossing is always a link end and its
    # penalty can be charged per passage (see links._set_travel_times).
    boundary = _junction_positions(
        refs, counts, buffer.signal_nodes | buffer.crossing_nodes
    )
    marks = np.flatnonzero(boundary)

    # Consecutive marks bound a link -- unless they straddle the end of one way
    # and the start of the next, which they do exactly when the owning way
    # changes.
    way_of_position = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    same_way = way_of_position[marks[:-1]] == way_of_position[marks[1:]]
    starts = marks[:-1][same_way]
    ends = marks[1:][same_way]
    if starts.shape[0] == 0:
        raise ValueError(
            f"No {mode} links found in {settings.pbf_path} for this extent."
        )

    lengths = ends - starts + 1
    positions = _ragged_positions(starts, lengths)
    link_of_vertex = np.repeat(np.arange(starts.shape[0], dtype=np.int64), lengths)

    vertex_lon = lon[positions]
    vertex_lat = lat[positions]
    geometry = shapely.linestrings(
        np.column_stack([vertex_lon, vertex_lat]), indices=link_of_vertex
    )

    # Length in the projected CRS: the same metres everything else in the
    # project measures in, and one vectorised transform for the whole file.
    transformer = Transformer.from_crs(WGS84, PROJECTED_CRS, always_xy=True)
    px, py = transformer.transform(vertex_lon, vertex_lat)
    step = np.hypot(np.diff(px), np.diff(py))
    within = link_of_vertex[1:] == link_of_vertex[:-1]
    length_m = np.bincount(
        link_of_vertex[1:][within], weights=step[within], minlength=starts.shape[0]
    )

    links_per_way = np.bincount(way_of_position[starts], minlength=counts.shape[0])
    way_ids = np.frombuffer(buffer.way_ids, dtype=np.int64)

    columns: dict[str, np.ndarray] = {
        "link_id": np.arange(starts.shape[0], dtype=np.int64),
        "osm_way_id": np.repeat(way_ids, links_per_way),
        "u": refs[starts],
        "v": refs[ends],
    }
    for key, values in zip(WAY_TAGS, buffer.tags):
        columns[_column_name(key)] = np.repeat(
            np.asarray(values, dtype=object), links_per_way
        )
    # A link is split at every signal and crossing node (see _junction_positions),
    # so one can only ever sit on an endpoint -- which end it is decides nothing
    # yet, but the graph builder wants both flags to stay direction-aware. The
    # way's own `crossing` tag is kept as mapped; nodes have their own columns.
    signal_ids = np.fromiter(
        buffer.signal_nodes, dtype=np.int64, count=len(buffer.signal_nodes)
    )
    crossing_ids = np.fromiter(
        buffer.crossing_nodes, dtype=np.int64, count=len(buffer.crossing_nodes)
    )
    columns["traffic_signal_at_start"] = np.isin(refs[starts], signal_ids)
    columns["traffic_signal_at_end"] = np.isin(refs[ends], signal_ids)
    columns["crossing_node_at_start"] = np.isin(refs[starts], crossing_ids)
    columns["crossing_node_at_end"] = np.isin(refs[ends], crossing_ids)
    columns[CROSSING_SHARE_COLUMN] = _crossing_way_share(
        columns["crossing"],
        way_of_position,
        way_of_position[starts],
        np.isin(refs, signal_ids),
        np.isin(refs, crossing_ids),
        length_m,
        counts.shape[0],
    )
    # Which links pay at signalled junctions (see signals.py): worked out on the
    # whole network, once, here.
    first_vertex = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    last_vertex = first_vertex + lengths - 1
    end_ids, end_at = np.unique(
        np.concatenate([refs[starts], refs[ends]]), return_index=True
    )
    end_x = np.concatenate([px[first_vertex], px[last_vertex]])[end_at]
    end_y = np.concatenate([py[first_vertex], py[last_vertex]])[end_at]
    light_ids = np.fromiter(
        buffer.light_nodes, dtype=np.int64, count=len(buffer.light_nodes)
    )
    path = np.isin(columns["highway"], list(PATH_HIGHWAYS))
    # Unsignalled crossings inside a junction: paths get a node of their own,
    # joined to the road by a connector that pays the junction (signals.py).
    split = split_crossing_entries(
        refs[starts], refs[ends], columns["highway"], path,
        end_ids, end_x, end_y, signal_ids, light_ids, crossing_ids,
    )
    columns["u"], columns["v"] = split.u, split.v
    k = split.count
    codes = signal_codes(
        np.concatenate([split.u, split.connector_from]),
        np.concatenate([split.v, split.connector_to]),
        np.concatenate([columns["highway"], np.full(k, CROSSING_ENTRY_HIGHWAY, dtype=object)]),
        np.concatenate([path, np.zeros(k, dtype=bool)]),
        np.concatenate([end_ids, split.connector_from]),
        np.concatenate([end_x, split.connector_x]),
        np.concatenate([end_y, split.connector_y]),
        signal_ids,
        light_ids,
        crossing_ids,
    )
    columns[CONSTRUCTION_COLUMN] = np.repeat(
        np.frombuffer(buffer.under_construction, dtype=np.int8).astype(bool),
        links_per_way,
    )
    columns["length_m"] = length_m

    if k:
        logger.info(
            "Split %d unsignalled crossing node(s) inside signalled junctions",
            k,
        )
        end_lon = np.concatenate([vertex_lon[first_vertex], vertex_lon[last_vertex]])[end_at]
        end_lat = np.concatenate([vertex_lat[first_vertex], vertex_lat[last_vertex]])[end_at]
        at = np.searchsorted(end_ids, split.connector_to)
        point = np.column_stack([end_lon[at], end_lat[at]])
        geometry = np.concatenate([
            np.asarray(geometry),
            shapely.linestrings(
                np.repeat(point, 2, axis=0),
                indices=np.repeat(np.arange(k), 2),
            ),
        ])
        n = len(length_m)
        for key, values in list(columns.items()):
            columns[key] = np.concatenate([values, _connector_values(key, values, k, n, split)])
    columns.update(codes)

    links = gpd.GeoDataFrame(columns, geometry=geometry, crs=WGS84)

    if clip is not None and not _is_rectangle(clip):
        links = _clip_exactly(links, clip)

    logger.info(
        "Built %d links from %d ways (%d junction nodes)",
        len(links),
        len(buffer),
        np.unique(np.concatenate([columns["u"], columns["v"]])).shape[0],
    )
    return links


def _connector_values(key: str, values: np.ndarray, k: int, n: int, split) -> np.ndarray:
    """A column's values for the ``k`` crossing-entry connectors appended after ``n`` links."""
    if key == "link_id":
        return np.arange(n, n + k, dtype=np.int64)
    if key == "osm_way_id":
        return np.full(k, -1, dtype=np.int64)
    if key == "u":
        return split.connector_from
    if key == "v":
        return split.connector_to
    if key == "highway":
        return np.full(k, CROSSING_ENTRY_HIGHWAY, dtype=object)
    values = np.asarray(values)
    if values.dtype == bool:
        return np.zeros(k, dtype=bool)
    if values.dtype.kind in "iuf":
        return np.zeros(k, dtype=values.dtype)
    return np.full(k, None, dtype=object)


def _column_name(tag: str) -> str:
    """``oneway:bicycle`` -> ``oneway_bicycle``: a colon is awkward in SQL."""
    return tag.replace(":", "_")


def _is_rectangle(geometry: shapely_base.BaseGeometry) -> bool:
    return bool(shapely.equals(geometry, shapely.box(*geometry.bounds)))


def _clip_exactly(
    links: gpd.GeoDataFrame, clip: shapely_base.BaseGeometry
) -> gpd.GeoDataFrame:
    """Keep links that touch the clip polygon, whole -- never cut their geometry.

    Cutting would leave a link end that is not an OSM node, and the ids in
    ``u``/``v`` are how tiles and edits are stitched back together.
    """
    tree = shapely.STRtree(links.geometry.to_numpy())
    keep = np.zeros(len(links), dtype=bool)
    keep[tree.query(clip, predicate="intersects")] = True
    kept = links.loc[keep].reset_index(drop=True)
    kept["link_id"] = np.arange(len(kept), dtype=np.int64)
    logger.info(
        "Clipped to the area polygon: %d of %d links kept", len(kept), len(links)
    )
    return kept


# --------------------------------------------------------------------------
# Administrative boundaries
# --------------------------------------------------------------------------


def find_boundary(
    settings: Settings,
    area: str,
    force_reload: bool = False,
) -> gpd.GeoDataFrame:
    """
    Look up an administrative boundary inside the PBF, with no network access.

    osmium has to assemble every candidate multipolygon relation in the extract
    to do this, which on a whole-country file is minutes rather than seconds, so
    the answer is cached as GeoJSON and paid only once per area.
    """
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    name = area.split(",")[0].strip()
    cache_file = settings.boundary_cache_path(area)

    if cache_file.exists() and not force_reload:
        logger.info("Loading boundary from cache: %s", cache_file)
        return read_vector(cache_file)

    logger.info("Scanning %s for the boundary of %r (slow)", settings.pbf_path, name)
    osmium = _osmium()
    factory = osmium.geom.WKBFactory()
    processor = osmium.FileProcessor(str(settings.require_pbf())).with_areas(
        osmium.filter.TagFilter(("boundary", "administrative"))
    )

    names: list[str] = []
    geometries: list[shapely_base.BaseGeometry] = []
    for obj in processor:
        if obj.type_str() != "a" or obj.tags.get("boundary") != "administrative":
            continue
        obj_name = obj.tags.get("name")
        if obj_name is None or name not in obj_name:
            continue
        polygon = cast(osmium.osm.Area, obj)
        try:
            geometries.append(
                shapely.from_wkb(bytes.fromhex(factory.create_multipolygon(polygon)))
            )
        except (RuntimeError, ValueError):
            # A relation with a broken ring assembles to nothing; skip it rather
            # than fail the run, since another candidate usually matches.
            continue
        names.append(obj_name)

    if not geometries:
        raise ValueError(
            f"No administrative boundary named {name!r} in {settings.pbf_path}."
        )

    boundaries = gpd.GeoDataFrame({"name": names}, geometry=geometries, crs=WGS84)

    # The name match is a substring one, so "Espoo" also returns "Pohjois-Espoo"
    # and "Espoonlahti". Prefer an exact name, then the largest such area.
    exact = boundaries[boundaries["name"] == name]
    if len(exact) > 0:
        boundaries = exact
    if len(boundaries) > 1:
        boundaries = boundaries.loc[[boundaries.geometry.area.idxmax()]]

    boundaries = boundaries.reset_index(drop=True)
    logger.info(
        "Matched boundary %r, bounds %s",
        boundaries.iloc[0]["name"],
        boundaries.total_bounds,
    )
    write_vector(boundaries, cache_file, driver="GeoJSON")
    return boundaries


def _bbox_geometry(bbox: Sequence[float]) -> shapely_base.BaseGeometry:
    if len(bbox) != 4:
        raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat].")
    return box(bbox[0], bbox[1], bbox[2], bbox[3])


def resolve_clip(
    settings: Settings,
    area: str | None,
    bbox: Sequence[float] | None,
    force_reload: bool = False,
) -> tuple[shapely_base.BaseGeometry | None, str]:
    """Work out the clipping geometry and a stable cache key for it."""
    if bbox is not None:
        return _bbox_geometry(bbox), "bbox_" + "_".join(f"{c:.4f}" for c in bbox)
    if area is not None:
        boundary = find_boundary(settings, area, force_reload=force_reload)
        key = area.split(",")[0].strip().replace(" ", "_")
        return boundary.geometry.iloc[0], key
    return None, "full"


__all__ = [
    "WAY_TAGS",
    "WayFilter",
    "WALK_FILTER",
    "BIKE_FILTER",
    "filter_for",
    "find_boundary",
    "read_links",
    "resolve_clip",
]

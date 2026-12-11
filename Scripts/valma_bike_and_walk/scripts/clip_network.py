"""Cut a network GeoPackage down to the streets in and around some zones.

Keeps every link that touches a zone polygon grown by ``--buffer-m`` -- or,
with ``--radius-m``, only the links that close to the middle of each zone --
for each mode, and writes them as a network GeoPackage of their own -- a layer
per mode, as `valma extract` writes one -- then runs `valma connect` on it. The links
keep every column the source has, so elevation and car volumes come along and
the result needs no `valma dem` or `valma traffic` of its own.

Zones far apart come out as separate pieces. `valma connect` joins them with
island crossings at its crawling connector speed, so the build keeps them all
and no route through one is fast enough to use. Connectors the source already
had are replaced: they joined the national network's parts, not these.

This is how ``Scripts/tests/test_data/bike_and_walk/network.gpkg`` is made,
from the national walk and bike layers and VALMA's test zones (run from
Scripts)::

    python valma_bike_and_walk/scripts/clip_network.py \\
        --links ../output/base/network.gpkg \\
        --zones tests/test_data/Scenario_input_data/zonedata_test.gpkg \\
        --id-column uusimaa --radius-m 100 \\
        --whole-zone-ids 3000 3003 --buffer-m 0 \\
        --out tests/test_data/bike_and_walk/network.gpkg

Like VALMA's own test network it covers every zone and keeps a small fraction
of the streets: some 2.5 MB, where every street of every test zone would be
25 MB. Routes between zones are not plausible -- each zone is an island of
streets around its middle -- but every zone is routed, and the neighbours
3000 and 3003, kept whole, are routed between as well.

Link layers from before one file held every mode (a file per mode, its only
layer called ``links``) are read with ``--mode-links walk walk_links.gpkg``
instead, one per mode.

The script puts ``Scripts`` on the path itself, so it runs from anywhere.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from valma_bike_and_walk import cli  # noqa: E402
from valma_bike_and_walk.config import MODES  # noqa: E402
from valma_bike_and_walk.links import (  # noqa: E402
    LINKS_LAYER,
    directed_edges,
    layer_names,
    links_layer,
    normalise,
    write_links,
)
from valma_bike_and_walk.zones import read_zones  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_BUFFER_M = 100.0


def _sources(args: argparse.Namespace) -> dict[str, tuple[Path, str]]:
    """Where each mode's links are read from: a file and a layer in it."""
    sources: dict[str, tuple[Path, str]] = {}
    if args.links is not None:
        present = layer_names(args.links)
        for mode in MODES:
            if links_layer(mode) in present:
                sources[mode] = (args.links, links_layer(mode))
    for mode, path in args.mode_links or []:
        path = Path(path)
        present = layer_names(path)
        layer = links_layer(mode) if links_layer(mode) in present else LINKS_LAYER
        if layer not in present:
            raise SystemExit(f"{path} has neither a {mode!r} nor a {LINKS_LAYER!r} layer.")
        sources[mode] = (path, layer)
    if not sources:
        raise SystemExit("No walk or bike links to clip: give --links or --mode-links.")
    return sources


def read_clip_zones(
    zones_path: Path, id_column: str | None, zone_ids: list[str] | None
) -> gpd.GeoSeries:
    """The zones asked for, indexed by id as text, in projected metres."""
    ids, geometry = read_zones(zones_path, id_column)
    geometry = gpd.GeoSeries(
        geometry.to_numpy(), index=pd.Index(ids).astype(str), crs=geometry.crs
    )
    if zone_ids:
        missing = set(zone_ids) - set(geometry.index)
        if missing:
            raise SystemExit(f"No zone(s) {sorted(missing)} in {zones_path}.")
        geometry = geometry[geometry.index.isin(zone_ids)]
    return geometry


def street_middles(
    zones: gpd.GeoSeries, path: Path, layer: str
) -> gpd.GeoSeries:
    """
    For each zone, the point of its streets nearest the zone's middle.

    The middle of a big rural zone is often forest; a disc around it would
    hold no street, and the zone could not be routed at all.
    """
    crs = pyogrio.read_info(path, layer=layer)["crs"]
    points = []
    for zone in zones:
        middle = zone.representative_point()
        bounds = gpd.GeoSeries([zone], crs=zones.crs).to_crs(crs).total_bounds
        near = pyogrio.read_dataframe(
            path, layer=layer, bbox=tuple(bounds), columns=["link_id"]
        ).to_crs(zones.crs)
        near = near[near.intersects(zone)]
        if near.empty:
            points.append(middle)
            continue
        street = near.geometry.iloc[int(near.distance(middle).to_numpy().argmin())]
        points.append(street.interpolate(street.project(middle)))
    return gpd.GeoSeries(points, index=zones.index, crs=zones.crs)


def clip_links(path: Path, layer: str, areas: gpd.GeoSeries) -> gpd.GeoDataFrame:
    """Every link in ``path``'s ``layer`` that touches one of ``areas``."""
    crs = pyogrio.read_info(path, layer=layer)["crs"]
    areas = areas.to_crs(crs)
    pieces = []
    for area in areas:
        # The bounding box is read through the layer's spatial index, so only
        # the streets near each zone are ever loaded.
        near = pyogrio.read_dataframe(path, layer=layer, bbox=tuple(area.bounds))
        pieces.append(near[near.intersects(area)])
    links = pd.concat(pieces, ignore_index=True)
    links = gpd.GeoDataFrame(links, geometry="geometry", crs=crs)
    return links.drop_duplicates("link_id").reset_index(drop=True)


def both_ways(links: gpd.GeoDataFrame, mode: str) -> gpd.GeoDataFrame:
    """
    In each piece, only the links in its biggest part you can travel both
    ways around.

    A cut through a street grid leaves one-way streets that lead out of the
    piece and nowhere back. The build keeps only what is strongly connected,
    and `valma connect` joins pieces at their nearest nodes whatever the
    direction, so a connector landing on such a dead end would lose the whole
    piece. Walking ignores one-way signs, so a walk layer comes back whole.
    """
    edges = directed_edges(normalise(links.copy(), mode), mode)
    nodes, index = np.unique(
        np.concatenate([edges["u"], edges["v"]]), return_inverse=True
    )
    u, v = np.split(index, 2)
    graph = coo_matrix((np.ones(u.size), (u, v)), shape=(nodes.size,) * 2).tocsr()
    _, piece = connected_components(graph, directed=False)
    _, core = connected_components(graph, directed=True, connection="strong")
    # The biggest strongly connected part of each piece.
    parts = pd.DataFrame({"piece": piece, "core": core})
    parts["size"] = parts.groupby("core")["core"].transform("size")
    best = (
        parts.sort_values(["size", "core"], ascending=[False, True])
        .drop_duplicates("piece")
        .set_index("piece")["core"]
    )
    kept_ids = nodes[core == best.loc[piece].to_numpy()]
    inside = links["u"].isin(kept_ids) & links["v"].isin(kept_ids)
    logger.info("%s: %d of %d link(s) can be travelled both ways around",
                mode, int(inside.sum()), len(links))  # fmt: skip
    return links.loc[inside.to_numpy()].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--links", type=Path, help="Network GeoPackage, a layer per mode.")
    parser.add_argument(
        "--mode-links",
        nargs=2,
        action="append",
        metavar=("MODE", "PATH"),
        help="One mode's links from a file of its own (repeatable).",
    )
    parser.add_argument("--zones", type=Path, required=True, help="Zone polygons.")
    parser.add_argument("--id-column", help="Column naming each row's zone.")
    parser.add_argument(
        "--zone-ids", nargs="+", help="Keep only these zones (default: every zone)."
    )
    parser.add_argument(
        "--buffer-m",
        type=float,
        default=DEFAULT_BUFFER_M,
        help="Also keep streets this close to a zone (default: %(default)s m).",
    )
    parser.add_argument(
        "--radius-m",
        type=float,
        help=(
            "Keep only the streets this close to the middle of each zone (its "
            "street nearest the middle), instead of the whole zone: a thin "
            "network for tests."
        ),
    )
    parser.add_argument(
        "--whole-zone-ids",
        nargs="+",
        default=[],
        help=(
            "With --radius-m: keep these zones whole all the same, grown by "
            "--buffer-m -- neighbours, so routes between zones are tested too."
        ),
    )
    parser.add_argument("--out", type=Path, required=True, help="GeoPackage to write.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.out.exists():
        args.out.unlink()
    zones = read_clip_zones(args.zones, args.id_column, args.zone_ids)
    for mode, (path, layer) in _sources(args).items():
        if args.radius_m is None:
            areas = zones.buffer(args.buffer_m)
        else:
            areas = street_middles(zones, path, layer).buffer(args.radius_m)
            whole = zones.index.isin(args.whole_zone_ids)
            areas[whole] = zones[whole].buffer(args.buffer_m)
        links = clip_links(path, layer, areas)
        logger.info("%s: %d link(s) from %d zone(s)", mode, len(links), len(areas))
        links = both_ways(links, mode)
        write_links(links, args.out, links_layer(mode))

    # Every piece is there on purpose, however small: connect them all, or the
    # build keeps only the biggest.
    connect = ["connect", "--links", str(args.out), "--min-nodes", "2"]
    return cli.execute(cli._parse(connect, []))


if __name__ == "__main__":
    raise SystemExit(main())

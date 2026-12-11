"""Island connectors: disconnected parts joined, not dropped."""

import geopandas as gpd
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from valma_bike_and_walk.cli import main
from valma_bike_and_walk.connectors import (
    CONNECTOR_HIGHWAY,
    is_connector,
    island_connectors,
    island_link_ids,
    merge_connectors,
    without_connectors,
)
from valma_bike_and_walk.links import read_links, write_links
from valma_bike_and_walk.network import network_from_links

from .conftest import links_frame

# At 60 N, 0.001 degrees of longitude is about 56 m.
LAT = 60.0


def chain(first_node, lon0, n_nodes=4, first_link_id=0):
    """A straight east-west chain of ``n_nodes`` nodes, 56 m apart."""
    return [
        {
            "link_id": first_link_id + k,
            "u": first_node + k,
            "v": first_node + k + 1,
            "coords": [(lon0 + 0.001 * k, LAT), (lon0 + 0.001 * (k + 1), LAT)],
        }
        for k in range(n_nodes - 1)
    ]


@pytest.fixture
def archipelago():
    """
    Mainland (nodes 1-4), island A about 1 km east of it (11-14), island B about
    1 km east of A (21-24), and a two-node fragment just west of the mainland.
    """
    return links_frame(
        chain(1, 24.000, first_link_id=0)
        + chain(11, 24.020, first_link_id=10)
        + chain(21, 24.040, first_link_id=20)
        + chain(31, 23.990, n_nodes=2, first_link_id=30)
    )


def pairs(connectors):
    return {frozenset((int(u), int(v))) for u, v in zip(connectors.u, connectors.v)}


def test_each_island_connects_to_its_nearest_neighbour(archipelago):
    connectors = island_connectors(archipelago, min_nodes=3)

    # B reaches for A, the next island along -- not across A to the mainland.
    assert pairs(connectors) == {frozenset((4, 11)), frozenset((14, 21))}
    assert (connectors.link_id < 0).all()
    assert (connectors.highway == CONNECTOR_HIGHWAY).all()
    assert connectors.crs == archipelago.crs


def test_parts_below_the_minimum_are_left_out(archipelago):
    connectors = island_connectors(archipelago, min_nodes=3)
    assert not {31, 32} & (set(connectors.u) | set(connectors.v))

    everything = island_connectors(archipelago, min_nodes=1)
    assert frozenset((32, 1)) in pairs(everything)


def test_islands_survive_the_build_behind_a_prohibitive_crossing(archipelago):
    speed_kmh = 0.1
    connectors = island_connectors(archipelago, min_nodes=3, speed_kmh=speed_kmh)

    alone = network_from_links(archipelago, "walk")
    joined = network_from_links(merge_connectors(archipelago, connectors), "walk")
    assert alone.n_nodes == 4
    assert joined.n_nodes == 12
    assert 31 not in set(joined.node_ids)

    seconds = dijkstra(
        csr_matrix(
            (joined.travel_time, joined.indices, joined.indptr),
            shape=(joined.n_nodes, joined.n_nodes),
        ),
        indices=[0],
    )[0]
    island_b = int(np.flatnonzero(joined.node_ids == 21)[0])
    crossing_s = connectors.length_m.sum() / (speed_kmh / 3.6)
    assert seconds[island_b] == pytest.approx(crossing_s, rel=0.01, abs=120)
    # Hours, not minutes: nobody is meant to take this route.
    assert seconds[island_b] > 10 * 3600


def test_a_network_in_one_piece_needs_no_connectors():
    assert island_connectors(links_frame(chain(1, 24.0))).empty


def test_connector_ids_must_not_clash_with_the_link_layer(archipelago):
    connectors = island_connectors(archipelago, min_nodes=3)
    connectors["link_id"] = [0, 1]
    with pytest.raises(ValueError, match="link_id"):
        merge_connectors(archipelago, connectors)


def test_connect_then_route_from_the_command_line(archipelago, tmp_path):
    links_path = write_links(archipelago, tmp_path / "network.gpkg", "walk")

    centroids = tmp_path / "points.csv"
    centroids.write_text("id,lon,lat\n1,24.0005,60.0\n2,24.0405,60.0\n")
    common = [
        "--mode", "walk",
        "--links", str(links_path),
        "--centroids", str(centroids),
        "--id-column", "id",
        "--max-snap-distance", "100",
        "--cache-dir", str(tmp_path / "cache"),
        "--output-dir", str(tmp_path / "out"),
        "--workers", "1",
    ]  # fmt: skip

    assert main(["matrix", *common]) == 0
    without = np.load(tmp_path / "out" / "travel_times_walk.npz")
    assert list(without["ids"]) == [1]

    assert main(["connect", "--links", str(links_path), "--min-nodes", "3"]) == 0
    assert is_connector(read_links(links_path, "walk")).sum() == 2

    # Routed with them from now on: the cached plain graph is not reused.
    assert main(["matrix", *common]) == 0
    with_islands = np.load(tmp_path / "out" / "travel_times_walk.npz")
    assert list(with_islands["ids"]) == [1, 2]


def connectors_in(path, mode):
    return read_links(path, mode).loc[lambda f: is_connector(f)]


def test_connect_works_on_each_modes_layer_and_clears_stale_connectors(
    archipelago, tmp_path
):
    path = write_links(archipelago, tmp_path / "network.gpkg", "walk")
    write_links(archipelago, path, "bike")
    assert main(["connect", "--links", str(path), "--min-nodes", "3"]) == 0
    assert len(connectors_in(path, "walk")) == 2
    assert len(connectors_in(path, "bike")) == 2
    # The connectors go into the mode's own layer, and nowhere else.
    from valma_bike_and_walk.links import layer_names
    assert sorted(layer_names(path)) == ["bike", "walk"]

    # Joined by hand since: nothing left to connect, and no stale connectors.
    bike = read_links(path, "bike")
    write_links(bike[(bike.u < 10) | is_connector(bike)], path, "bike")
    assert main(["connect", "--links", str(path), "--mode", "bike"]) == 0
    bike = read_links(path, "bike")
    assert not is_connector(bike).any()
    assert "kind" not in bike.columns
    assert len(bike) == len(archipelago.query("u < 10"))
    assert len(connectors_in(path, "walk")) == 2


def test_connect_twice_leaves_the_layer_as_it_was(archipelago, tmp_path):
    from valma_bike_and_walk.cache import layer_stamp

    path = write_links(archipelago, tmp_path / "network.gpkg", "walk")
    assert main(["connect", "--links", str(path), "--min-nodes", "3"]) == 0
    stamp = layer_stamp(path, "walk")
    assert main(["connect", "--links", str(path), "--min-nodes", "3"]) == 0
    assert layer_stamp(path, "walk") == stamp
    assert len(connectors_in(path, "walk")) == 2


def test_connect_replaces_its_connectors_when_they_change(archipelago, tmp_path):
    path = write_links(archipelago, tmp_path / "network.gpkg", "walk")
    assert main(["connect", "--links", str(path), "--min-nodes", "3"]) == 0
    # The fragment of two nodes is big enough now: one more connector.
    assert main(["connect", "--links", str(path), "--min-nodes", "2"]) == 0
    connectors = connectors_in(path, "walk")
    assert len(connectors) == 3
    assert sorted(connectors.link_id) == [-3, -2, -1]


def test_connectors_keep_the_layers_column_types(archipelago, tmp_path):
    archipelago = archipelago.assign(bridge=False, signal_entry=np.int16(0))
    path = write_links(archipelago, tmp_path / "network.gpkg", "walk")
    assert main(["connect", "--links", str(path), "--min-nodes", "3"]) == 0
    links = read_links(path, "walk")
    # Written as flags and numbers, not as text with gaps in it.
    assert links["bridge"].dtype == bool
    assert not links["bridge"].any()
    assert np.issubdtype(links["signal_entry"].dtype, np.integer)
    # The extracted links come back as they were.
    pd_cols = [c for c in archipelago.columns if c != "geometry"]
    kept = without_connectors(links).reset_index(drop=True)
    assert kept[pd_cols].equals(archipelago[pd_cols].reset_index(drop=True))


def test_island_link_ids_skip_gaps_and_links():
    links = links_frame(
        chain(1, 24.000, first_link_id=0)
        + chain(41, 24.0034, first_link_id=40)
        + chain(11, 24.020, first_link_id=10)
    )
    connectors = island_connectors(links, min_nodes=3, gap_m=50)
    layer = merge_connectors(links, connectors)
    islands = connectors.loc[connectors.kind == "island", "link_id"]
    assert sorted(island_link_ids(layer)) == sorted(islands)


def test_assign_leaves_connectors_off_the_volume_map(archipelago, tmp_path):
    links_path = write_links(archipelago, tmp_path / "network.gpkg", "walk")
    assert main(["connect", "--links", str(links_path), "--min-nodes", "3"]) == 0

    centroids = tmp_path / "points.csv"
    centroids.write_text("id,lon,lat\n1,24.0005,60.0\n2,24.0405,60.0\n")
    demand = tmp_path / "od.csv"
    demand.write_text("origin_id,destination_id,demand\n1,2,5\n2,1,5\n")

    assert (
        main(
            [
                "assign",
                "--mode", "walk",
                "--links", str(links_path),
                "--centroids", str(centroids),
                "--id-column", "id",
                "--demand", str(demand),
                "--max-snap-distance", "100",
                "--cache-dir", str(tmp_path / "cache"),
                "--output-dir", str(tmp_path / "out"),
                "--workers", "1",
                "--gpkg",
            ]  # fmt: skip
        )
        == 0
    )
    volumes = gpd.read_file(tmp_path / "out" / "walk_volumes.gpkg")
    assert (volumes.link_id >= 0).all()
    # Every link of the mainland and both islands is still drawn, both ways.
    assert len(volumes) == 2 * len(archipelago.query("u < 30"))
    # Without a cutoff the trips do cross, so the connectors did carry them.
    assert volumes.volume.max() == pytest.approx(5.0)


def test_short_connectors_are_gaps_at_normal_speed():
    # A courtyard path about 22 m off the end of the street, and an island 1 km out.
    links = links_frame(
        chain(1, 24.000, first_link_id=0)
        + chain(41, 24.0034, first_link_id=40)
        + chain(11, 24.020, first_link_id=10)
    )
    connectors = island_connectors(links, min_nodes=3, speed_kmh=0.1, gap_m=50)
    kinds = dict(zip(map(frozenset, zip(connectors.u, connectors.v)), connectors.kind))
    assert kinds[frozenset((4, 41))] == "gap"
    assert kinds[frozenset((44, 11))] == "island"

    gap = connectors[connectors.kind == "gap"]
    assert gap.speed_override_kmh.isna().all()

    network = network_from_links(merge_connectors(links, connectors), "bike")
    edge = np.flatnonzero(network.link_id == gap.link_id.iloc[0])[0]
    # The bike profile's base speed, not the island crossing's crawl.
    assert network.length[edge] / network.travel_time[edge] * 3.6 == pytest.approx(
        14.0
    )


def test_gap_m_zero_makes_every_connector_an_island(archipelago):
    connectors = island_connectors(archipelago, min_nodes=1, gap_m=0)
    assert (connectors.kind == "island").all()
    assert (connectors.speed_override_kmh == 0.1).all()


def test_gaps_are_drawn_on_the_volume_map(tmp_path):
    links = links_frame(
        chain(1, 24.000, first_link_id=0) + chain(41, 24.0034, first_link_id=40)
    )
    links_path = write_links(links, tmp_path / "network.gpkg", "walk")
    assert main(["connect", "--links", str(links_path), "--min-nodes", "3"]) == 0

    centroids = tmp_path / "points.csv"
    centroids.write_text("id,lon,lat\n1,24.0000,60.0\n2,24.0064,60.0\n")
    demand = tmp_path / "od.csv"
    demand.write_text("origin_id,destination_id,demand\n1,2,5\n")
    assert (
        main(
            [
                "assign",
                "--mode", "walk",
                "--links", str(links_path),
                "--centroids", str(centroids),
                "--id-column", "id",
                "--demand", str(demand),
                "--cache-dir", str(tmp_path / "cache"),
                "--output-dir", str(tmp_path / "out"),
                "--workers", "1",
                "--gpkg",
            ]  # fmt: skip
        )
        == 0
    )
    volumes = gpd.read_file(tmp_path / "out" / "walk_volumes.gpkg")
    gap_rows = volumes[volumes.link_id < 0]
    assert len(gap_rows) == 2  # both directions
    assert gap_rows.volume.max() == pytest.approx(5.0)

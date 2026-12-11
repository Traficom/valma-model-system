"""The editable link layer: round-tripping, repair after a QGIS edit, direction."""

import geopandas as gpd
import numpy as np
import pytest

from valma_bike_and_walk import links as links_module
from valma_bike_and_walk.config import PROJECTED_CRS
from valma_bike_and_walk.links import (
    LINKS_LAYER,
    directed_edges,
    normalise,
    read_links,
    resolve_endpoints,
    write_links,
)

from .conftest import links_frame

# Two links in a row: 1 -> 2 -> 3, each roughly 111 m long.
CHAIN = [
    {"link_id": 0, "u": 1, "v": 2, "coords": [(24.000, 60.0), (24.002, 60.0)]},
    {"link_id": 1, "u": 2, "v": 3, "coords": [(24.002, 60.0), (24.004, 60.0)]},
]


# --------------------------------------------------------------------------
# GeoPackage round trip
# --------------------------------------------------------------------------


def test_write_and_read_round_trips_through_a_real_file(tmp_path):
    links = links_module.annotate(_with_lengths(links_frame(CHAIN)), "walk")
    path = write_links(links, tmp_path / "network.gpkg", "walk")

    back = read_links(path, "walk")
    assert len(back) == 2
    assert set(back.columns) >= {
        "link_id",
        "u",
        "v",
        "highway",
        "length_m",
        "speed_kmh",
        "travel_time_s",
        "speed_override_kmh",
        "geometry",
    }
    assert back.crs.to_epsg() == 4326


def test_reading_a_layer_without_the_required_columns_says_so(tmp_path):
    frame = links_frame(CHAIN).drop(columns=["u"])
    path = tmp_path / "bad.gpkg"
    frame.to_file(path, driver="GPKG", layer="walk")

    with pytest.raises(ValueError, match="missing required column"):
        read_links(path, "walk")


def test_the_modes_share_one_geopackage_a_layer_each(tmp_path):
    walk = links_module.annotate(_with_lengths(links_frame(CHAIN)), "walk")
    bike = links_module.annotate(_with_lengths(links_frame(CHAIN)), "bike")
    path = tmp_path / "network.gpkg"
    write_links(walk, path, links_module.links_layer("walk"))
    write_links(bike, path, links_module.links_layer("bike"))

    # Rewriting one layer, as dem and traffic do, leaves the other as it was.
    write_links(walk.iloc[:1], path, "walk")

    assert set(links_module.layer_names(path)) == {"walk", "bike"}
    assert len(read_links(path, "walk")) == 1
    assert len(read_links(path, "bike")) == 2
    assert links_module.connectors_layer("bike") == "bike_connectors"


def test_a_missing_layer_is_named_with_the_ones_there_are(tmp_path):
    path = write_links(_with_lengths(links_frame(CHAIN)), tmp_path / "n.gpkg", "walk")
    with pytest.raises(ValueError, match="no layer 'bike' \\(it has walk\\)"):
        read_links(path, "bike")


def test_a_link_layer_from_before_one_file_per_network_says_how_to_move(tmp_path):
    path = tmp_path / "bike_links.gpkg"
    write_links(_with_lengths(links_frame(CHAIN)), path, LINKS_LAYER)
    with pytest.raises(ValueError, match="each mode had a file of its own"):
        read_links(path, "bike")


def _with_lengths(links: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    links = links.copy()
    links["length_m"] = links_module.geometry_lengths(links)
    return links


# --------------------------------------------------------------------------
# Normalising an edited layer
# --------------------------------------------------------------------------


def test_length_is_recomputed_from_the_geometry_not_trusted():
    """Move a vertex in QGIS and the cost must follow, untouched column or not."""
    edited = links_frame(
        [
            {
                "link_id": 0,
                "u": 1,
                "v": 2,
                "coords": [(24.0, 60.0), (24.004, 60.0)],
                "length_m": 1.0,
            }
        ]
    )
    normalised = normalise(edited, "walk")
    assert normalised["length_m"].iloc[0] == pytest.approx(222.0, rel=0.05)


def test_editing_the_highway_tag_changes_the_speed():
    slow = normalise(links_frame([{**CHAIN[0], "highway": "steps"}]), "walk")
    fast = normalise(links_frame([{**CHAIN[0], "highway": "footway"}]), "walk")
    assert slow["speed_kmh"].iloc[0] < fast["speed_kmh"].iloc[0]
    assert slow["travel_time_s"].iloc[0] > fast["travel_time_s"].iloc[0]


SIGNALLED_CYCLEWAY = {"highway": "cycleway", "crossing": "traffic_signals"}


def test_traffic_light_penalty_applies_in_both_bike_directions():
    """A red light is paid whichever way you ride through it."""
    signalled = normalise(links_frame([{**CHAIN[0], **SIGNALLED_CYCLEWAY}]), "bike")
    plain = normalise(links_frame([{**CHAIN[0], "highway": "cycleway"}]), "bike")
    expected = (
        plain["travel_time_s"].iloc[0] + links_module.TRAFFIC_LIGHT_PENALTY_SECONDS
    )

    assert signalled["travel_time_s"].iloc[0] == pytest.approx(expected)
    assert signalled["travel_time_reverse_s"].iloc[0] == pytest.approx(expected)

    edges = directed_edges(signalled, "bike")
    assert edges.loc[edges["direction"] == 1, "travel_time_s"].iloc[0] == pytest.approx(
        expected
    )
    assert edges.loc[edges["direction"] == -1, "travel_time_s"].iloc[
        0
    ] == pytest.approx(expected)


def test_the_wait_at_lights_is_written_per_direction():
    """signal_wait_s is the part of each travel time spent at red lights."""
    entering = {**CHAIN[0], "highway": "secondary", "signal_entry": 1, "signal_entry_reverse": 0}
    signalled = normalise(links_frame([entering]), "bike")
    plain = normalise(links_frame([{**CHAIN[0], "highway": "secondary"}]), "bike")
    wait = links_module.SIGNAL_WAIT_S

    assert signalled["signal_wait_s"].iloc[0] == pytest.approx(wait)
    assert signalled["signal_wait_reverse_s"].iloc[0] == 0.0
    assert signalled["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0] + wait
    )
    assert plain["signal_wait_s"].iloc[0] == 0.0


def test_walking_pays_the_traffic_light_penalty_both_ways():
    """The walk speeds are pace in motion; the wait at a red light is extra."""
    signalled = normalise(
        links_frame([{**CHAIN[0], "highway": "footway", "crossing": "traffic_signals"}]),
        "walk",
    )
    plain = normalise(links_frame([{**CHAIN[0], "highway": "footway"}]), "walk")
    expected = (
        plain["travel_time_s"].iloc[0]
        + links_module.WALK_TRAFFIC_LIGHT_PENALTY_SECONDS
    )

    assert signalled["travel_time_s"].iloc[0] == pytest.approx(expected)
    edges = directed_edges(signalled, "walk")
    assert edges["travel_time_s"].tolist() == pytest.approx([expected] * 2)


def test_walking_along_a_road_pays_at_a_signalled_junction():
    """Half on the link into the light; the link out of it pays the other half."""
    signalled = normalise(
        links_frame(
            [{**CHAIN[0], "highway": "primary", "traffic_signal_at_end": True}]
        ),
        "walk",
    )
    plain = normalise(links_frame([{**CHAIN[0], "highway": "primary"}]), "walk")
    assert signalled["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0]
        + links_module.WALK_TRAFFIC_LIGHT_PENALTY_SECONDS / 2
    )


def test_unsignalled_crossing_has_its_own_bike_penalty():
    crossing = normalise(
        links_frame([{**CHAIN[0], "highway": "cycleway", "crossing": "uncontrolled"}]),
        "bike",
    )
    plain = normalise(links_frame([{**CHAIN[0], "highway": "cycleway"}]), "bike")
    expected = (
        plain["travel_time_s"].iloc[0]
        + links_module.UNSIGNALLED_CROSSING_PENALTY_SECONDS
    )
    assert crossing["travel_time_s"].iloc[0] == pytest.approx(expected)
    assert crossing["travel_time_reverse_s"].iloc[0] == pytest.approx(expected)


def test_unsignalled_crossing_penalty_is_bike_only_and_skips_crossing_no():
    walk = normalise(
        links_frame([{**CHAIN[0], "highway": "footway", "crossing": "marked"}]),
        "walk",
    )
    walk_plain = normalise(links_frame([{**CHAIN[0], "highway": "footway"}]), "walk")
    assert walk["travel_time_s"].iloc[0] == pytest.approx(
        walk_plain["travel_time_s"].iloc[0]
    )

    no_crossing = normalise(
        links_frame([{**CHAIN[0], "highway": "cycleway", "crossing": "no"}]), "bike"
    )
    plain = normalise(links_frame([{**CHAIN[0], "highway": "cycleway"}]), "bike")
    assert no_crossing["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0]
    )


def test_adjacent_signal_gets_penalty_without_crossing_tag():
    links = normalise(
        links_frame(
            [
                {
                    **CHAIN[0],
                    "traffic_signal_at_end": True,
                }
            ]
        ),
        "bike",
    )
    plain = normalise(links_frame([CHAIN[0]]), "bike")
    assert links["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0] + links_module.TRAFFIC_LIGHT_PENALTY_SECONDS / 2
    )


def _passage(rows, mode="bike"):
    """Penalty for riding the two links of CHAIN in turn, through node 2."""
    timed = normalise(links_frame(rows), mode)
    plain = normalise(
        links_frame([{**r, "traffic_signal_at_start": False, "traffic_signal_at_end": False,
                      "crossing_node_at_start": False, "crossing_node_at_end": False,
                      "crossing": None, "crossing_way_share": 0.0} for r in rows]),
        mode,
    )
    return float(timed["travel_time_s"].sum() - plain["travel_time_s"].sum())


@pytest.mark.parametrize("highway", ["cycleway", "primary"])
def test_passing_a_light_costs_one_wait_not_two(highway):
    rows = [
        {**CHAIN[0], "highway": highway, "traffic_signal_at_end": True},
        {**CHAIN[1], "highway": highway, "traffic_signal_at_start": True},
    ]
    assert _passage(rows) == pytest.approx(links_module.TRAFFIC_LIGHT_PENALTY_SECONDS)


def test_passing_a_crossing_node_on_the_path_costs_one_yield():
    rows = [
        {**CHAIN[0], "highway": "cycleway", "crossing_node_at_end": True},
        {**CHAIN[1], "highway": "cycleway", "crossing_node_at_start": True},
    ]
    assert _passage(rows) == pytest.approx(links_module.UNSIGNALLED_CROSSING_PENALTY_SECONDS)


def test_riding_along_the_road_past_a_zebra_costs_nothing():
    rows = [
        {**CHAIN[0], "highway": "secondary", "crossing_node_at_end": True},
        {**CHAIN[1], "highway": "secondary", "crossing_node_at_start": True},
    ]
    assert _passage(rows) == pytest.approx(0.0)
    assert _passage(rows, mode="walk") == pytest.approx(0.0)


def test_a_crossing_way_split_at_the_road_is_charged_once_by_length():
    rows = [
        {**CHAIN[0], "highway": "footway", "crossing": "marked", "crossing_way_share": 0.3},
        {**CHAIN[1], "highway": "footway", "crossing": "marked", "crossing_way_share": 0.7},
    ]
    assert _passage(rows) == pytest.approx(links_module.UNSIGNALLED_CROSSING_PENALTY_SECONDS)
    signalled = [{**r, "crossing": "traffic_signals"} for r in rows]
    assert _passage(signalled) == pytest.approx(links_module.TRAFFIC_LIGHT_PENALTY_SECONDS)


def test_car_lane_gets_adjacent_signal_penalty():
    signal = normalise(
        links_frame(
            [
                {
                    **CHAIN[0],
                    "highway": "primary",
                    "crossing": "traffic_signals",
                    "traffic_signal_at_start": True,
                    "traffic_signal_at_end": True,
                }
            ]
        ),
        "bike",
    )
    plain = normalise(
        links_frame([{**CHAIN[0], "highway": "primary"}]),
        "bike",
    )
    assert signal["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0] + links_module.TRAFFIC_LIGHT_PENALTY_SECONDS
    )


def test_car_lane_crossing_tag_without_adjacent_signal_has_no_penalty():
    signal_tag_only = normalise(
        links_frame(
            [{**CHAIN[0], "highway": "primary", "crossing": "traffic_signals"}]
        ),
        "bike",
    )
    plain = normalise(
        links_frame([{**CHAIN[0], "highway": "primary"}]),
        "bike",
    )
    assert signal_tag_only["travel_time_s"].iloc[0] == pytest.approx(
        plain["travel_time_s"].iloc[0]
    )


def _graded_links(profiles) -> gpd.GeoDataFrame:
    """One roughly kilometre-long link per ``(up, down)`` pair of gradients.

    ``normalise`` recomputes ``length_m`` from the geometry rather than trusting
    the column, so a test that wants a known gradient has to derive the ascent
    from the real length instead of writing both down.
    """
    frame = links_frame(
        [
            {
                "link_id": i,
                "u": 2 * i + 1,
                "v": 2 * i + 2,
                "coords": [(24.000, 60.0 + 0.01 * i), (24.020, 60.0 + 0.01 * i)],
            }
            for i in range(len(profiles))
        ]
    )
    length = links_module.geometry_lengths(frame)
    frame["ascent_m"] = length * np.array([up for up, _ in profiles])
    frame["descent_m"] = length * np.array([down for _, down in profiles])
    return frame


def _flat_seconds(links: gpd.GeoDataFrame) -> np.ndarray:
    """What each link would cost with no penalty at all."""
    return links["length_m"].to_numpy() / (links["speed_kmh"].to_numpy() / 3.6)


def test_elevation_penalty_uses_ascent_thresholds_and_not_descent():
    """Each grade band has its own factor; past 5 % the steepest takes over."""
    normalised = normalise(
        _graded_links([(0.02, 0.02), (0.03, 0.03), (0.06, 0.06)]), "bike"
    )
    length = normalised["length_m"].to_numpy()
    expected = (
        _flat_seconds(normalised) + np.array(
            [
                links_module.GRADE_LOW_FACTOR * 0.02,
                links_module.GRADE_MODERATE_FACTOR * 0.03,
                links_module.GRADE_STEEP_FACTOR * 0.06,
            ]
        ) * length
    )

    assert normalised["travel_time_s"].to_numpy() == pytest.approx(expected)
    assert normalised["travel_time_reverse_s"].to_numpy() == pytest.approx(expected)


def test_elevation_penalty_is_directional_for_an_asymmetric_profile():
    normalised = normalise(_graded_links([(0.03, 0.01)]), "bike")
    flat = _flat_seconds(normalised)[0]
    length = normalised["length_m"].iloc[0]

    assert normalised["travel_time_s"].iloc[0] == pytest.approx(
        flat + links_module.GRADE_MODERATE_FACTOR * 0.03 * length
    )
    # The way back climbs the 1 % the forward direction descends.
    assert normalised["travel_time_reverse_s"].iloc[0] == pytest.approx(
        flat + links_module.GRADE_LOW_FACTOR * 0.01 * length
    )


def test_climb_overrides_win_over_the_dem_each_on_its_own():
    graded = _graded_links([(0.06, 0.06), (0.06, 0.06)])
    length = links_module.geometry_lengths(graded)
    # Link 0: the DEM's climb is wrong, its descent right. Link 1: untouched.
    graded["ascent_override_m"] = [0.02 * length[0], np.nan]
    graded["descent_override_m"] = [np.nan, np.nan]
    normalised = normalise(graded, "bike")
    flat = _flat_seconds(normalised)
    length = normalised["length_m"].to_numpy()

    assert normalised["travel_time_s"].to_numpy() == pytest.approx(
        flat + links_module.GRADE_STEEP_FACTOR * 0.06 * length * np.array([0, 1])
        + links_module.GRADE_LOW_FACTOR * 0.02 * length * np.array([1, 0])
    )
    assert normalised["travel_time_reverse_s"].to_numpy() == pytest.approx(
        flat + links_module.GRADE_STEEP_FACTOR * 0.06 * length
    )


def test_a_zero_override_makes_a_link_flat_for_routing():
    graded = _graded_links([(0.06, 0.06)])
    graded["ascent_override_m"] = [0.0]
    graded["descent_override_m"] = [0.0]
    normalised = normalise(graded, "bike")

    assert normalised["travel_time_s"].to_numpy() == pytest.approx(_flat_seconds(normalised))
    assert normalised["travel_time_reverse_s"].to_numpy() == pytest.approx(
        _flat_seconds(normalised)
    )


def test_walking_pays_for_the_climb_only_in_the_uphill_direction():
    """Walking is two-way everywhere, but a hill is still only uphill one way."""
    normalised = normalise(_graded_links([(0.03, 0.01)]), "walk")
    flat = _flat_seconds(normalised)[0]
    length = normalised["length_m"].iloc[0]

    edges = directed_edges(normalised, "walk")
    uphill = edges.loc[edges["direction"] == 1, "travel_time_s"].iloc[0]
    downhill = edges.loc[edges["direction"] == -1, "travel_time_s"].iloc[0]
    assert uphill == pytest.approx(flat + links_module.GRADE_MODERATE_FACTOR * 0.03 * length)
    assert downhill == pytest.approx(
        flat + links_module.GRADE_LOW_FACTOR * 0.01 * length
    )


def test_unrealistic_twenty_percent_grade_is_ignored():
    """A grade that steep is a bad elevation sample, not a hill worth pricing."""
    too_steep = links_module.GRADE_MAX_VALID + 0.02
    steep = links_module.GRADE_MAX_VALID - 0.01
    normalised = normalise(_graded_links([(too_steep, steep)]), "bike")
    flat = _flat_seconds(normalised)[0]
    length = normalised["length_m"].iloc[0]

    assert normalised["travel_time_s"].iloc[0] == pytest.approx(flat)
    assert normalised["travel_time_reverse_s"].iloc[0] == pytest.approx(
        flat + links_module.GRADE_STEEP_FACTOR * steep * length
    )


def test_segregated_cycleway_changes_the_bike_link_speed():
    shared = normalise(
        links_frame([{**CHAIN[0], "highway": "cycleway", "segregated": "no"}]),
        "bike",
    )
    separated = normalise(
        links_frame([{**CHAIN[0], "highway": "cycleway", "segregated": "yes"}]),
        "bike",
    )
    assert separated["speed_kmh"].iloc[0] > shared["speed_kmh"].iloc[0]


def test_a_speed_override_wins_over_the_tags():
    forced = normalise(
        links_frame([{**CHAIN[0], "highway": "steps", "speed_override_kmh": 20.0}]),
        "walk",
    )
    assert forced["speed_kmh"].iloc[0] == pytest.approx(20.0)
    # 111 m at 20 km/h = 20 s.
    assert forced["travel_time_s"].iloc[0] == pytest.approx(
        111.0 / (20 / 3.6), rel=0.05
    )


def test_an_empty_override_leaves_the_profile_in_charge():
    rows = [{**CHAIN[0], "highway": "steps", "speed_override_kmh": np.nan}]
    normalised = normalise(links_frame(rows), "walk")
    assert normalised["speed_kmh"].iloc[0] == pytest.approx(1.2)


def test_links_drawn_without_ids_snap_onto_the_existing_network():
    """A new link drawn in QGIS from an existing junction must join there."""
    rows = CHAIN + [
        # Starts exactly on node 3 and heads north; no u/v filled in.
        {"link_id": 2, "coords": [(24.004, 60.0), (24.004, 60.002)]}
    ]
    u, v = resolve_endpoints(links_frame(rows))

    assert u[2] == 3, "the drawn link should adopt node 3, not invent one"
    assert v[2] < 0, "its far end is new, so it gets a fresh negative id"


def test_two_hand_drawn_links_meeting_end_to_end_connect():
    rows = [
        {"link_id": 0, "coords": [(24.000, 60.0), (24.002, 60.0)]},
        {"link_id": 1, "coords": [(24.002, 60.0), (24.004, 60.0)]},
    ]
    u, v = resolve_endpoints(links_frame(rows))
    assert v[0] == u[1] != 0


def test_a_far_away_drawn_link_does_not_get_welded_to_anything():
    rows = CHAIN + [{"link_id": 2, "coords": [(25.0, 61.0), (25.001, 61.0)]}]
    u, v = resolve_endpoints(links_frame(rows))
    assert u[2] < 0 and v[2] < 0
    assert u[2] != v[2]


def test_new_rows_without_a_link_id_are_given_one():
    rows = CHAIN + [{"link_id": np.nan, "coords": [(24.004, 60.0), (24.006, 60.0)]}]
    normalised = normalise(links_frame(rows), "walk")
    ids = normalised["link_id"].to_numpy()
    assert len(set(ids)) == 3
    assert ids[2] == 2


def test_duplicated_link_ids_are_made_unique():
    rows = [
        {"link_id": 7, "u": 1, "v": 2, "coords": [(24.000, 60.0), (24.002, 60.0)]},
        {"link_id": 7, "u": 2, "v": 3, "coords": [(24.002, 60.0), (24.004, 60.0)]},
    ]
    normalised = normalise(links_frame(rows), "walk")
    assert len(set(normalised["link_id"])) == 2


def test_a_deleted_row_is_simply_gone():
    normalised = normalise(links_frame(CHAIN[:1]), "walk")
    assert len(normalised) == 1
    assert set(normalised["v"]) == {2}


def test_self_looping_links_are_dropped():
    rows = CHAIN + [
        {
            "link_id": 2,
            "u": 3,
            "v": 3,
            "coords": [(24.004, 60.0), (24.005, 60.001), (24.004, 60.0)],
        }
    ]
    normalised = normalise(links_frame(rows), "walk")
    assert len(normalised) == 2


def test_a_projected_layer_is_measured_in_its_own_metres():
    """QGIS users in Finland often reproject; lengths must not change."""
    wgs84 = links_frame(CHAIN)
    projected = wgs84.to_crs(PROJECTED_CRS)
    np.testing.assert_allclose(
        normalise(wgs84, "walk")["length_m"].to_numpy(),
        normalise(projected, "walk")["length_m"].to_numpy(),
        rtol=1e-6,
    )


# --------------------------------------------------------------------------
# Direction
# --------------------------------------------------------------------------


def test_walking_ignores_oneway():
    links = normalise(links_frame([{**CHAIN[0], "oneway": "yes"}]), "walk")
    edges = directed_edges(links, "walk")
    assert sorted(zip(edges["u"], edges["v"])) == [(1, 2), (2, 1)]


def test_cycling_honours_oneway():
    links = normalise(links_frame([{**CHAIN[0], "oneway": "yes"}]), "bike")
    edges = directed_edges(links, "bike")
    assert list(zip(edges["u"], edges["v"])) == [(1, 2)]


def test_oneway_minus_one_runs_against_the_digitised_direction():
    links = normalise(links_frame([{**CHAIN[0], "oneway": "-1"}]), "bike")
    edges = directed_edges(links, "bike")
    assert list(zip(edges["u"], edges["v"])) == [(2, 1)]
    assert list(edges["direction"]) == [-1]


def test_a_contraflow_cycle_lane_is_two_way_for_bikes():
    """oneway=yes + oneway:bicycle=no is the whole reason this tag is read."""
    row = {**CHAIN[0], "oneway": "yes", "oneway_bicycle": "no"}
    edges = directed_edges(normalise(links_frame([row]), "bike"), "bike")
    assert sorted(zip(edges["u"], edges["v"])) == [(1, 2), (2, 1)]


def test_a_roundabout_is_oneway_without_being_tagged_so():
    row = {**CHAIN[0], "junction": "roundabout"}
    edges = directed_edges(normalise(links_frame([row]), "bike"), "bike")
    assert list(zip(edges["u"], edges["v"])) == [(1, 2)]


def test_every_edge_remembers_the_link_it_came_from():
    links = normalise(links_frame(CHAIN), "walk")
    edges = directed_edges(links, "walk")
    assert len(edges) == 4
    assert sorted(edges["link_id"]) == [0, 0, 1, 1]
    assert set(edges["direction"]) == {1, -1}


def _track_speed():
    """Bike speed on a secondary road with a track serving that direction."""
    from valma_bike_and_walk.speeds import CYCLE_TRACK_FACTOR, carriageway_divisor

    return 18.0 / carriageway_divisor("secondary", CYCLE_TRACK_FACTOR)


def _directional_speeds(**tags):
    """Forward and reverse bike speed on a secondary road with these tags."""
    row = {**CHAIN[0], "highway": "secondary", **tags}
    links = normalise(links_frame([row]), "bike")
    return links["speed_kmh"].iloc[0], links["speed_reverse_kmh"].iloc[0]


def test_a_right_side_lane_serves_only_the_digitised_direction():
    from valma_bike_and_walk.speeds import (
        CYCLE_LANE_FACTOR,
        MIXED_TRAFFIC_FACTOR,
        carriageway_divisor,
    )

    forward, reverse = _directional_speeds(cycleway_left="no", cycleway_right="lane")
    assert forward == pytest.approx(18.0 / carriageway_divisor("secondary", CYCLE_LANE_FACTOR))
    assert reverse == pytest.approx(18.0 / carriageway_divisor("secondary", MIXED_TRAFFIC_FACTOR))


def test_a_left_side_track_serves_only_the_reverse_direction():
    forward, reverse = _directional_speeds(cycleway_left="track")
    assert reverse == pytest.approx(_track_speed())
    assert forward < reverse


def test_plain_and_both_side_tags_serve_both_directions():
    assert _directional_speeds(cycleway="lane")[0] == pytest.approx(
        _directional_speeds(cycleway="lane")[1]
    )
    forward, reverse = _directional_speeds(cycleway_both="track")
    assert forward == pytest.approx(_track_speed())
    assert reverse == pytest.approx(_track_speed())


def test_cycleway_no_does_not_hide_a_side_lane():
    from valma_bike_and_walk.speeds import CYCLE_LANE_FACTOR, carriageway_divisor

    forward, _ = _directional_speeds(cycleway="no", cycleway_right="lane")
    assert forward == pytest.approx(18.0 / carriageway_divisor("secondary", CYCLE_LANE_FACTOR))


def test_on_a_oneway_street_a_left_lane_serves_the_only_direction():
    forward, _ = _directional_speeds(oneway="yes", cycleway_left="track")
    assert forward == pytest.approx(_track_speed())


def test_a_contraflow_lane_serves_only_the_contraflow_rider():
    from valma_bike_and_walk.speeds import (
        CYCLE_LANE_FACTOR,
        MIXED_TRAFFIC_FACTOR,
        carriageway_divisor,
    )

    forward, reverse = _directional_speeds(
        oneway="yes", oneway_bicycle="no", cycleway_left="lane"
    )
    assert forward == pytest.approx(18.0 / carriageway_divisor("secondary", MIXED_TRAFFIC_FACTOR))
    assert reverse == pytest.approx(18.0 / carriageway_divisor("secondary", CYCLE_LANE_FACTOR))


def test_plain_cycleway_on_a_oneway_street_is_not_given_to_contraflow():
    from valma_bike_and_walk.speeds import (
        CYCLE_LANE_FACTOR,
        MIXED_TRAFFIC_FACTOR,
        carriageway_divisor,
    )

    forward, reverse = _directional_speeds(
        oneway="yes", oneway_bicycle="no", cycleway="lane"
    )
    assert forward == pytest.approx(18.0 / carriageway_divisor("secondary", CYCLE_LANE_FACTOR))
    assert reverse == pytest.approx(18.0 / carriageway_divisor("secondary", MIXED_TRAFFIC_FACTOR))


def test_car_volume_override_wins_over_the_matched_volume():
    matched = _directional_speeds(car_volume=2000.0)
    overridden = _directional_speeds(car_volume=2000.0, car_volume_override=0.0)
    quiet = _directional_speeds(car_volume=0.0)
    assert overridden == pytest.approx(quiet)
    assert overridden[0] > matched[0]


def test_a_path_pays_for_the_road_beside_it_like_the_road_does():
    from valma_bike_and_walk import speeds

    row = {**CHAIN[0], "highway": "cycleway"}
    plain = normalise(links_frame([row]), "bike")["speed_kmh"].iloc[0]
    beside = normalise(links_frame([{**row, "adjacent_car_volume": 500.0}]), "bike")
    term = speeds.TRAFFIC_COEFFICIENT * 500.0 / speeds.AVG_ROUTE_LENGTH_KM
    expected = plain * speeds.REFERENCE_DISUTIL / (speeds.REFERENCE_DISUTIL + term)
    assert beside["speed_kmh"].iloc[0] == pytest.approx(expected)


def test_an_empty_override_leaves_the_matched_volume():
    assert _directional_speeds(car_volume=500.0, car_volume_override=np.nan) == pytest.approx(
        _directional_speeds(car_volume=500.0)
    )


def test_use_sidepath_slows_the_road_both_ways():
    plain = _directional_speeds()
    forward, reverse = _directional_speeds(bicycle="use_sidepath")
    assert forward == pytest.approx(plain[0] / links_module.SIDEPATH_FACTOR)
    assert reverse == pytest.approx(plain[1] / links_module.SIDEPATH_FACTOR)


def test_one_sided_sidepath_tags_slow_only_their_direction():
    plain, _ = _directional_speeds()
    slow = plain / links_module.SIDEPATH_FACTOR
    assert _directional_speeds(bicycle_forward="use_sidepath") == pytest.approx((slow, plain))
    assert _directional_speeds(bicycle_backward="use_sidepath") == pytest.approx((plain, slow))
    # cycleway:left=separate: the path for travel against the way is mapped apart.
    assert _directional_speeds(cycleway_left="separate") == pytest.approx((plain, slow))
    assert _directional_speeds(cycleway_both="separate") == pytest.approx((slow, slow))


def test_a_path_is_never_slowed_for_a_sidepath():
    row = {**CHAIN[0], "highway": "cycleway", "bicycle": "use_sidepath"}
    plain = normalise(links_frame([{**CHAIN[0], "highway": "cycleway"}]), "bike")
    tagged = normalise(links_frame([row]), "bike")
    assert tagged["speed_kmh"].iloc[0] == pytest.approx(plain["speed_kmh"].iloc[0])


def test_speed_override_wins_over_the_sidepath_penalty():
    forward, reverse = _directional_speeds(bicycle="use_sidepath", speed_override_kmh=20.0)
    assert (forward, reverse) == pytest.approx((20.0, 20.0))


def test_walking_ignores_use_sidepath():
    row = {**CHAIN[0], "highway": "secondary"}
    plain = normalise(links_frame([row]), "walk")
    tagged = normalise(links_frame([{**row, "bicycle": "use_sidepath"}]), "walk")
    assert tagged["speed_kmh"].iloc[0] == pytest.approx(plain["speed_kmh"].iloc[0])


def test_directional_speed_reaches_the_reverse_travel_time():
    row = {**CHAIN[0], "highway": "secondary", "cycleway_right": "lane"}
    links = normalise(links_frame([row]), "bike")
    length = links["length_m"].iloc[0]
    assert links["travel_time_s"].iloc[0] == pytest.approx(
        length / (links["speed_kmh"].iloc[0] / 3.6)
    )
    assert links["travel_time_reverse_s"].iloc[0] == pytest.approx(
        length / (links["speed_reverse_kmh"].iloc[0] / 3.6)
    )
    assert links["travel_time_reverse_s"].iloc[0] > links["travel_time_s"].iloc[0]

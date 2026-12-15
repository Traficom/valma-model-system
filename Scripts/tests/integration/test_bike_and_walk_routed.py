"""The model system with valma_bike_and_walk routing for real.

On the test network in tests/test_data/bike_and_walk: a thin cut of the
OpenStreetMap walk and bike layers, the streets around the middle of every
test zone in Finland, and the whole of the neighbours 3000 and 3003 (see the README
there). Between zone polygons we route within every zone, and between those
two; between EMME's centroids only between those two, with each zone's own
trips at 0. Every other cell must keep the assignment model's own LOS. The
values are not meant to be plausible -- the streets between zones are gone --
only to be ours.

test_bike_and_walk.py checks the hooks with the package stubbed; this checks
that what the package really routes reaches the demand model.
"""
import copy
import unittest
from unittest import mock

import geopandas
import numpy
import pandas

import utils.log as log
from travel_iteration import ModelSystem
from assignment.emme_bindings.mock_project import MockProject
from assignment.emme_assignment import EmmeAssignmentModel
from tests.integration.test_arguments import (
    TEST_DATA_PATH,
    RESULTS_PATH,
    ZONEDATA_PATH,
    COSTDATA_PATH,
    BASE_MATRICES_PATH,
    MODE_DEST_CALIBRATION_FILE,
    MUNICIPALITY_CALIBRATION_FILE
)
from tests.integration.test_bike_and_walk import (
    NETWORK, Config, mock_assignment_model)

from valma_bike_and_walk import valma as bike_and_walk

NEIGHBOURS = (3000, 3003)


#: Zones in the zone data that lie abroad, beyond the Finnish OSM extract: no
#: streets, so the model's own LOS stays there.
ABROAD = (60021, 60031)


def routed_zones():
    """Every zone in the zone data in Finland: the network has streets in each."""
    zones = geopandas.read_file(ZONEDATA_PATH)["uusimaa"].dropna()
    return sorted(int(zone) for zone in zones.unique() if zone not in ABROAD)


def routed_cells(zone_numbers):
    """Where our LOS must replace the model's own: True in a square mask."""
    index = {zone: i for i, zone in enumerate(zone_numbers)}
    mask = numpy.zeros((len(zone_numbers),) * 2, dtype=bool)
    for zone in routed_zones():
        mask[index[zone], index[zone]] = True
    a, b = (index[zone] for zone in NEIGHBOURS)
    mask[a, b] = mask[b, a] = True
    return mask


class RoutedBikeAndWalkTest(unittest.TestCase):

    def setUp(self):
        log.initialize(Config())
        # One routing per Setup and process is cached; start each test afresh.
        bike_and_walk._routed.cache_clear()

    def _model(self, ass_model, zones=None):
        return ModelSystem(
            ZONEDATA_PATH, COSTDATA_PATH, BASE_MATRICES_PATH, RESULTS_PATH,
            ass_model, "uusimaa", MODE_DEST_CALIBRATION_FILE,
            MUNICIPALITY_CALIBRATION_FILE, bike_and_walk_network=NETWORK,
            bike_and_walk_zones=zones)

    def _base_demand_with_baseline(self, model):
        """Assign base demand, and the walk and bike LOS we were handed per period."""
        baselines = {}
        set_los = model._set_bike_and_walk_los
        def spy(tp, soft_mode_impedance):
            baselines[tp] = {
                mtx_type: copy.deepcopy(soft_mode_impedance[mtx_type])
                for mtx_type in ("time", "dist") if mtx_type in soft_mode_impedance}
            return set_los(tp, soft_mode_impedance)
        with mock.patch.object(model, "_set_bike_and_walk_los", side_effect=spy):
            impedance = model.assign_base_demand()
        self.assertTrue(baselines)
        return impedance, baselines

    def _assert_routed_where_reachable(self, model, impedance, baselines):
        mask = routed_cells(model.zone_numbers)
        diagonal = numpy.eye(len(mask), dtype=bool) & mask
        a, b = (list(model.zone_numbers).index(z) for z in NEIGHBOURS)
        for tp, baseline in baselines.items():
            for mtx_type, mode_mtx in baseline.items():
                for mode, base in mode_mtx.items():
                    with self.subTest(tp=tp, mtx_type=mtx_type, mode=mode):
                        ours = impedance[tp][mtx_type][mode]
                        # Ours wherever we routed: a zone's own trips have a
                        # length now, where the model leaves 0 ...
                        self.assertTrue((ours[diagonal] > 0).all())
                        self.assertTrue((ours[mask] != base[mask]).all())
                        self.assertTrue(numpy.isfinite(ours[mask]).all())
                        # ... and the model's own everywhere else.
                        numpy.testing.assert_array_equal(
                            ours[~mask], base[~mask])
                        if mtx_type == "dist":
                            self.assertGreater(ours[a, b], 0.3)
                            self.assertLess(ours[a, b], 3.0)

    def test_mock_assignment_between_zone_polygons(self):
        ass_model = mock_assignment_model()
        model = self._model(ass_model, zones=ZONEDATA_PATH)
        impedance, baseline = self._base_demand_with_baseline(model)
        self._assert_routed_where_reachable(model, impedance, baseline)

        impedance = model.run_iteration(impedance)
        shares = model.mode_share[0]
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        # Not what test_models.py gets on the mock's LOS alone.
        self.assertNotAlmostEqual(shares["car_driver"], 0.4073524172744487)

        # The base demand assigned to the streets, as at the end of a run.
        volumes = model._assign_bike_and_walk(model.basematrices)
        self.assertEqual(set(volumes), {"walk", "bike"})
        for mode, result in volumes.items():
            self.assertTrue(result.gpkg.is_file())
            self.assertTrue(result.npz.is_file())
            self.assertEqual(set(result.kilometres), {"aht", "pt", "iht", "it"})
        # The test demand has bike trips between our zones, and no walking.
        self.assertGreater(volumes["bike"].kilometres["aht"], 0.0)

    def _emme_model(self, zones=None):
        context = MockProject()
        context.import_scenario(TEST_DATA_PATH / "Network", 19, "test")
        ass_model = EmmeAssignmentModel(context, 19, "uusimaa")
        return self._model(ass_model, zones), ass_model

    def test_emme_assignment_between_zone_polygons(self):
        model, ass_model = self._emme_model(zones=ZONEDATA_PATH)
        # EMME's mock routes nothing, so its walk and bike LOS is a constant
        # there to be laid over; its car and transit LOS is too, which is why
        # the demand model is not run on it here.
        impedance, baseline = self._base_demand_with_baseline(model)
        self._assert_routed_where_reachable(model, impedance, baseline)
        for ap in ass_model.assignment_periods:
            self.assertFalse(ap.assign_bikes_at_end)

    def test_emme_assignment_between_centroids(self):
        """Without zone polygons, between EMME's own centroids, as by default."""
        model, ass_model = self._emme_model()
        centroids = model._bike_and_walk.centroids_file
        self.assertEqual(centroids, RESULTS_PATH / "bike_and_walk" / "emme_centroids.csv")
        written = pandas.read_csv(centroids)
        numpy.testing.assert_array_equal(
            written["zone_number"], ass_model.centroid_coordinates()[:, 0])

        impedance, baselines = self._base_demand_with_baseline(model)
        index = list(model.zone_numbers)
        a, b = (index.index(z) for z in NEIGHBOURS)
        between = numpy.zeros((len(index),) * 2, dtype=bool)
        between[a, b] = between[b, a] = True
        for tp, baseline in baselines.items():
            for mtx_type, mode_mtx in baseline.items():
                for mode, base in mode_mtx.items():
                    with self.subTest(tp=tp, mtx_type=mtx_type, mode=mode):
                        ours = impedance[tp][mtx_type][mode]
                        # Routed between the neighbours' centroids ...
                        self.assertTrue((ours[between] != base[between]).all())
                        if mtx_type == "dist":
                            self.assertGreater(ours[a, b], 0.3)
                            self.assertLess(ours[a, b], 3.0)
                        # ... a zone's own trips at 0, for the demand model
                        # to take distances from zone data, where the
                        # centroid reached the network ...
                        diagonal = numpy.diagonal(ours)
                        self.assertEqual(diagonal[a], 0.0)
                        self.assertEqual(diagonal[b], 0.0)
                        self.assertTrue(numpy.all(
                            (diagonal == 0.0)
                            | (diagonal == numpy.diagonal(base))))
                        # ... and the model's own everywhere else.
                        off = ~between & ~numpy.eye(len(index), dtype=bool)
                        numpy.testing.assert_array_equal(ours[off], base[off])


if __name__ == "__main__":
    unittest.main()

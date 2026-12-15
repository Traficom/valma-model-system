"""The valma_bike_and_walk hooks in ModelSystem, with the package stubbed.

The package's own routing is tested in tests/bike_and_walk; this checks that
the model system asks for its LOS, uses it everywhere, and hands it the right
demand files.
"""
import unittest
from unittest import mock

import numpy

import utils.config
import utils.log as log
from travel_iteration import ModelSystem
from assignment.mock_assignment import MockAssignmentModel
from datahandling.matrixdata import MatrixData
from tests.integration.test_arguments import (
    TEST_DATA_PATH,
    RESULTS_PATH,
    ZONEDATA_PATH,
    COSTDATA_PATH,
    LOS_MATRIX_PATH,
    DEMAND_MATRIX_PATH,
    BASE_MATRICES_PATH,
    MODE_DEST_CALIBRATION_FILE,
    MUNICIPALITY_CALIBRATION_FILE
)

from parameters.bike_and_walk import bike_and_walk as bike_and_walk_param
from valma_bike_and_walk import valma as bike_and_walk

NETWORK = TEST_DATA_PATH / "bike_and_walk" / "network.gpkg"


class Config():
    log_format = None
    log_level = "DEBUG"
    scenario_name = "TEST"
    result_data_folder = TEST_DATA_PATH / "Results"

INTRAZONAL_KM = 0.25


def fake_skims(setup, zone_numbers, baseline):
    """Half of every baseline value, and a routed intrazonal distance."""
    result = {}
    for mtx_type, mode_mtx in baseline.items():
        for mode, mtx in mode_mtx.items():
            ours = numpy.array(mtx, dtype=numpy.float32) * 0.5
            numpy.fill_diagonal(ours, INTRAZONAL_KM)
            result.setdefault(mtx_type, {})[mode] = ours
    return result


def mock_assignment_model():
    return MockAssignmentModel(
        MatrixData(LOS_MATRIX_PATH / "uusimaa"),
        MatrixData(DEMAND_MATRIX_PATH / "uusimaa"))


class BikeAndWalkTest(unittest.TestCase):

    def _model(self, ass_model=None, zones=ZONEDATA_PATH):
        log.initialize(Config())
        if ass_model is None:
            ass_model = mock_assignment_model()
        # The network is never read here: the package is stubbed.
        with mock.patch.object(bike_and_walk, "check_network") as check:
            model = ModelSystem(
                ZONEDATA_PATH, COSTDATA_PATH, BASE_MATRICES_PATH, RESULTS_PATH,
                ass_model, "uusimaa", MODE_DEST_CALIBRATION_FILE,
                MUNICIPALITY_CALIBRATION_FILE,
                bike_and_walk_network=NETWORK, bike_and_walk_zones=zones)
        check.assert_called_once_with(model._bike_and_walk)
        return model, ass_model

    def test_without_zones_valma_bike_and_walk_routes_between_centroids(self):
        # dev-config.json's template has "BIKE_AND_WALK_ZONES": "".
        self.assertEqual(
            utils.config.read_from_file()["BIKE_AND_WALK_ZONES"], "")
        ass_model = mock_assignment_model()
        centroids = numpy.array(
            [[zone, 380000.0 + zone, 6670000.0] for zone in ass_model.zone_numbers])
        with mock.patch.object(ass_model, "centroid_coordinates",
                               return_value=centroids):
            for zones in ("", None):
                with self.subTest(zones=zones), \
                        mock.patch("travel_iteration.log.info") as info:
                    model, _ = self._model(ass_model, zones=zones)
                    self.assertIn(
                        "Walk and bike routed between centroids from the "
                        + f"EMME network ({len(centroids)} zones",
                        "\n".join(call.args[0] for call in info.call_args_list))
                    setup = model._bike_and_walk
                    self.assertIsNone(setup.zones_file)
                    self.assertEqual(
                        setup.centroids_file,
                        RESULTS_PATH / "bike_and_walk" / "emme_centroids.csv")
                    numpy.testing.assert_array_equal(
                        numpy.loadtxt(setup.centroids_file, delimiter=",",
                                      skiprows=1),
                        centroids)

    def test_the_log_says_zone_polygons_are_used(self):
        with mock.patch("travel_iteration.log.info") as info:
            self._model()
        self.assertIn(
            f"Walk and bike routed between zone polygons given in "
            + f"{ZONEDATA_PATH} (zones in column uusimaa)",
            [call.args[0] for call in info.call_args_list])

    def test_without_emme_zones_are_needed(self):
        log.initialize(Config())
        with self.assertRaisesRegex(ValueError, "--bike-and-walk-zones"):
            ModelSystem(
                ZONEDATA_PATH, COSTDATA_PATH, BASE_MATRICES_PATH, RESULTS_PATH,
                mock_assignment_model(), "uusimaa",
                MODE_DEST_CALIBRATION_FILE, MUNICIPALITY_CALIBRATION_FILE,
                bike_and_walk_network=NETWORK)

    def test_an_empty_network_leaves_valma_bike_and_walk_out(self):
        # dev-config.json's template has "BIKE_AND_WALK_NETWORK": "".
        self.assertEqual(
            utils.config.read_from_file()["BIKE_AND_WALK_NETWORK"], "")
        log.initialize(Config())
        for network in ("", "  ", None):
            with self.subTest(network=network), \
                    mock.patch.object(bike_and_walk, "check_network") as check:
                model = ModelSystem(
                    ZONEDATA_PATH, COSTDATA_PATH, BASE_MATRICES_PATH,
                    RESULTS_PATH, mock_assignment_model(), "uusimaa",
                    MODE_DEST_CALIBRATION_FILE, MUNICIPALITY_CALIBRATION_FILE,
                    bike_and_walk_network=network)
                self.assertIsNone(model._bike_and_walk)
                check.assert_not_called()

    def test_walk_and_bike_los_come_from_valma_bike_and_walk(self):
        with mock.patch.object(bike_and_walk, "skims",
                               side_effect=fake_skims) as skims:
            model, ass_model = self._model()
            impedance = model.assign_base_demand()

            setup = skims.call_args.args[0]
            self.assertEqual(setup.network_file, NETWORK)
            self.assertEqual(setup.options, bike_and_walk_param)
            self.assertEqual(setup.zones_file, ZONEDATA_PATH)
            self.assertEqual(setup.submodel, "uusimaa")
            self.assertEqual(setup.output_dir, RESULTS_PATH / "bike_and_walk")
            numpy.testing.assert_array_equal(
                skims.call_args.args[1], ass_model.zone_numbers)

            # Each period's own walk and bike LOS, replaced by ours.
            pt = ass_model.assignment_periods[1]
            self.assertEqual(pt.name, "pt")
            emme = pt.get_soft_mode_impedances()
            for mtx_type in ("time", "dist"):
                for mode in ("walk", "bike"):
                    if mode not in emme[mtx_type]:
                        continue
                    numpy.testing.assert_array_equal(
                        impedance["pt"][mtx_type][mode],
                        fake_skims(None, None, emme)[mtx_type][mode])

            car_share_before = 0.40937976247880853  # test_models.py
            impedance = model.run_iteration(impedance)
            # The demand model saw the shorter walks and rides ...
            self.assertLess(model.mode_share[0]["car_driver"],
                            car_share_before)
            # ... and the next iteration gets them again.
            numpy.testing.assert_array_equal(
                numpy.diag(impedance["pt"]["dist"]["walk"]), INTRAZONAL_KM)

    def test_emme_bike_end_assignment_is_skipped(self):
        # EMME creates its periods only in prepare_network, so flags set
        # on them any earlier would be lost.
        ass_model = mock_assignment_model()
        fresh = mock_assignment_model().assignment_periods
        for ap in fresh:
            ap.assign_bikes_at_end = True
        prepare = ass_model.prepare_network
        def prepare_network(*args):
            ass_model.assignment_periods = fresh
            return prepare(*args)
        ass_model.prepare_network = prepare_network
        with mock.patch.object(bike_and_walk, "skims",
                               side_effect=fake_skims):
            model, _ = self._model(ass_model)
            model.assign_base_demand()
        for ap in ass_model.assignment_periods:
            self.assertFalse(ap.assign_bikes_at_end)

    def test_periods_without_own_los_get_the_one_that_exists(self):
        model, _ = self._model()
        ours = numpy.full((2, 2), 3.0, dtype=numpy.float32)
        model._bike_and_walk_los = {"pt": {"time": {"bike": ours}}}
        emme = numpy.full((2, 2), 999999.0, dtype=numpy.float32)
        impedance = {"time": {"bike": emme, "car_work": emme}}
        model._use_bike_and_walk_los("aht", impedance)
        numpy.testing.assert_array_equal(impedance["time"]["bike"], ours)
        self.assertIs(impedance["time"]["car_work"], emme)
        # Modes the period did not return are not added.
        impedance = {"time": {"car_work": emme}}
        model._use_bike_and_walk_los("aht", impedance)
        self.assertNotIn("bike", impedance["time"])

    def test_demand_files_go_to_valma_bike_and_walk(self):
        with mock.patch.object(bike_and_walk, "assign") as assign:
            model, _ = self._model()
            model._assign_bike_and_walk(model.basematrices)

        demand = assign.call_args.args[1]
        folder = BASE_MATRICES_PATH / "uusimaa"
        self.assertEqual(demand, {
            tp: folder / f"demand_{tp}.omx"
            for tp in ("aht", "pt", "iht", "it")})

    def test_kms_come_from_valma_bike_and_walk(self):
        model, ass_model = self._model()
        volumes = {
            "bike": bike_and_walk.ModeVolumes(
                gpkg=RESULTS_PATH / "bike_volumes.gpkg",
                npz=RESULTS_PATH / "link_volumes_bike.npz",
                kilometres={"aht": 100.0, "vrk": 1234.4},
                trips={"aht": 10.0, "vrk": 120.0}),
            "walk": bike_and_walk.ModeVolumes(
                gpkg=RESULTS_PATH / "walk_volumes.gpkg",
                npz=RESULTS_PATH / "link_volumes_walk.npz",
                kilometres={"aht": 50.0, "vrk": 600.0},
                trips={"aht": 30.0, "vrk": 400.0}),
        }
        with mock.patch.object(ass_model, "aggregate_results") as aggregate:
            model._aggregate_results(volumes)

        # EMME's own walk and bike volumes are left out of its reporting ...
        self.assertEqual(
            set(aggregate.call_args.kwargs["exclude_classes"]), {"walk", "bike"})
        # ... and ours take their place.
        folder = model.resultdata.path
        lines = (folder / "vehicle_kilometers_by_mode.txt").read_text()
        self.assertIn("bike:\t1234", lines)
        self.assertIn("walk:\t600", lines)
        table = (folder / "bike_and_walk_kilometers.txt").read_text()
        self.assertIn("1234.4", table)
        for name in ("vehicle_kilometers_by_mode.txt",
                     "bike_and_walk_kilometers.txt"):
            (folder / name).unlink()


if __name__ == "__main__":
    unittest.main()


class BikeAndWalkParameterTest(unittest.TestCase):

    def test_parameters_are_options_the_commands_take(self):
        """A misspelt key in parameters/bike_and_walk.py fails here, not mid-run."""
        from valma_bike_and_walk.cli import _parse
        from pathlib import Path
        for zones in ({"zones_file": Path("zones.gpkg")},
                      {"centroids_file": Path("emme_centroids.csv")}):
            setup = bike_and_walk.Setup(
                network_file=Path("network.gpkg"), submodel="uusimaa",
                output_dir=Path("out"), options=bike_and_walk_param, **zones)
            for mode in bike_and_walk.MODES:
                with self.subTest(mode=mode, **zones):
                    self.assertIn(mode, bike_and_walk_param)
                    args = _parse(["matrix", *setup.flags(mode, "matrix"),
                                   *setup.overrides(mode)], []).args
                    self.assertEqual(args.max_minutes, 90.0)
                    self.assertEqual(args.zones, zones.get("zones_file"))
                    self.assertEqual(
                        args.centroids, zones.get("centroids_file"))
                    _parse(["assign", *setup.flags(mode, "assign"),
                            *setup.overrides(mode), "--demand", "demand.omx"],
                           [])
                    bike_and_walk._cutoffs(setup, mode)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import json
import unittest
from pathlib import Path

import parameters.assignment as assignment_param
import parameters.departure_time as departure_time_param
from utils.parameters_version import (
    deep_merge, load_purpose_overrides, apply_time_period_overrides,
    parameters_version_path, PARAMETERS_PATH)


TEST_PARAMETERS_PATH = (
    Path(__file__).parents[1] / "test_data" / "parameters")


class DeepMergeTest(unittest.TestCase):
    def test_nested_override(self):
        base = {
            "generation": {"has_car": {"a": 1, "b": 2}, "no_car": {"a": 3}},
            "impedance_share": {"walk": {"pt": [1.0, 1.0]}},
            "name": "x",
        }
        base_copy = copy.deepcopy(base)
        merged = deep_merge(base, {
            "generation": {"has_car": {"b": 5}},
            "impedance_share": {"walk": {"pt": [0.5, 0.5]}},
        })
        self.assertEqual(merged["generation"]["has_car"], {"a": 1, "b": 5})
        self.assertEqual(merged["generation"]["no_car"], {"a": 3})
        self.assertEqual(merged["impedance_share"]["walk"]["pt"], [0.5, 0.5])
        self.assertEqual(merged["name"], "x")
        self.assertEqual(base, base_copy)


class ParametersVersionFolderTest(unittest.TestCase):
    # Fixture folders, see tests/test_data/parameters/README.md
    path = TEST_PARAMETERS_PATH

    def setUp(self):
        self._volume_factors = copy.deepcopy(assignment_param.volume_factors)
        self._demand_share = copy.deepcopy(departure_time_param.demand_share)

    def tearDown(self):
        # Restore module dicts in place, keeping aux_transit alias
        for target, orig in (
                (assignment_param.volume_factors, self._volume_factors),
                (departure_time_param.demand_share, self._demand_share)):
            for key, val in orig.items():
                if isinstance(target.get(key), dict):
                    target[key].clear()
                    target[key].update(val)
                else:
                    target[key] = val
        assignment_param.volume_factors["aux_transit"] = (
            assignment_param.volume_factors["transit"])

    def test_no_parameters_version(self):
        self.assertIsNone(parameters_version_path(None))
        self.assertIsNone(parameters_version_path(""))
        self.assertEqual(load_purpose_overrides("", self.path), {})

    def test_unknown_parameters_version(self):
        with self.assertRaises(ValueError):
            load_purpose_overrides("no_such_version", self.path)
        with self.assertRaises(ValueError):
            parameters_version_path("demand", self.path)

    def test_purpose_overrides(self):
        overrides = load_purpose_overrides("weekday_autumn", self.path)
        # time_periods.json is not treated as a purpose file
        self.assertEqual(
            overrides,
            {"hb_work.json": {"generation": {"has_car": {"age_30_49": 0.5}}}})
        base = json.loads(
            (self.path / "demand" / "hb_work.json").read_text("utf-8"))
        merged = deep_merge(base, overrides["hb_work.json"])
        self.assertEqual(merged["generation"]["has_car"],
                         {"age_18_29": 0.25, "age_30_49": 0.5})
        self.assertEqual(merged["generation"]["no_car"],
                         base["generation"]["no_car"])
        self.assertEqual(merged["impedance_share"], base["impedance_share"])

    def test_disallowed_key(self):
        with self.assertRaisesRegex(ValueError, r"\['mode_choice'\]"):
            load_purpose_overrides("invalid_purpose_key", self.path)

    def test_unmatched_file(self):
        with self.assertRaises(ValueError):
            load_purpose_overrides("unmatched_file", self.path)

    def test_time_period_overrides(self):
        apply_time_period_overrides("weekday_autumn", self.path)
        vf = assignment_param.volume_factors
        self.assertEqual(vf["transit"]["aht"], 0.123)
        self.assertEqual(vf["transit"]["pt"], self._volume_factors["transit"]["pt"])
        self.assertEqual(vf["aux_transit"]["aht"], 0.123)
        ds = departure_time_param.demand_share
        self.assertEqual(ds["external"]["icev"]["aht"], [0.3, 0.0])
        self.assertEqual(ds["external"]["icev"]["pt"],
                         self._demand_share["external"]["icev"]["pt"])

    def test_time_period_disallowed_key(self):
        with self.assertRaises(ValueError):
            apply_time_period_overrides("invalid_time_periods_key", self.path)

    def test_shipped_parameters_versions_are_valid(self):
        for parameters_version in ("weekday_autumn", "weekend_autumn"):
            load_purpose_overrides(parameters_version, PARAMETERS_PATH)


if __name__ == "__main__":
    unittest.main()

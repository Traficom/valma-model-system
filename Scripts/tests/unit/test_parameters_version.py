#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import copy
import json
import tempfile
import unittest
from pathlib import Path

import parameters.assignment as assignment_param
import parameters.departure_time as departure_time_param
from utils.parameters_version import (
    deep_merge, load_purpose_overrides, apply_time_period_overrides,
    parameters_version_path, PARAMETERS_PATH)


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
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name)
        (self.path / "demand").mkdir()
        (self.path / "demand" / "hb_work.json").write_text(
            json.dumps({"name": "hb_work"}), "utf-8")
        (self.path / "test_version").mkdir()
        self._volume_factors = copy.deepcopy(assignment_param.volume_factors)
        self._demand_share = copy.deepcopy(departure_time_param.demand_share)

    def tearDown(self):
        self._tmp.cleanup()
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

    def _write(self, name, data):
        (self.path / "test_version" / name).write_text(
            json.dumps(data), "utf-8")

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
        self._write("hb_work.json", {"generation": {"has_car": {"a": 1}}})
        overrides = load_purpose_overrides("test_version", self.path)
        self.assertEqual(
            overrides, {"hb_work.json": {"generation": {"has_car": {"a": 1}}}})

    def test_disallowed_key(self):
        self._write("hb_work.json", {"mode_choice": {}})
        with self.assertRaises(ValueError):
            load_purpose_overrides("test_version", self.path)

    def test_unmatched_file(self):
        self._write("hb_wrok.json", {"generation": {}})
        with self.assertRaises(ValueError):
            load_purpose_overrides("test_version", self.path)

    def test_time_period_overrides(self):
        self._write("time_periods.json", {
            "volume_factors": {"transit": {"aht": 0.123}},
            "demand_share": {"external": {"icev": {"aht": [0.3, 0.0]}}},
        })
        # time_periods.json is not treated as a purpose file
        self.assertEqual(load_purpose_overrides("test_version", self.path), {})
        apply_time_period_overrides("test_version", self.path)
        vf = assignment_param.volume_factors
        self.assertEqual(vf["transit"]["aht"], 0.123)
        self.assertEqual(vf["transit"]["pt"], self._volume_factors["transit"]["pt"])
        self.assertEqual(vf["aux_transit"]["aht"], 0.123)
        ds = departure_time_param.demand_share
        self.assertEqual(ds["external"]["icev"]["aht"], [0.3, 0.0])
        self.assertEqual(ds["external"]["icev"]["pt"],
                         self._demand_share["external"]["icev"]["pt"])

    def test_time_period_disallowed_key(self):
        self._write("time_periods.json", {"time_periods": {}})
        with self.assertRaises(ValueError):
            apply_time_period_overrides("test_version", self.path)

    def test_shipped_parameters_versions_are_valid(self):
        for parameters_version in ("weekday_autumn", "weekend_autumn"):
            load_purpose_overrides(parameters_version, PARAMETERS_PATH)


if __name__ == "__main__":
    unittest.main()

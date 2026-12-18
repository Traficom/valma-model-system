import numpy
import openmatrix
import pandas
import pytest

pytest.importorskip("geopandas")
pytest.importorskip("pyogrio")

from analytics.scenario_comparison import ScenarioComparison
from analytics.scenario_data import ScenarioData


def test_scenario_reads_single_class_matrix(tmp_path):
    scenario = ScenarioData.__new__(ScenarioData)
    scenario.result_data_path = tmp_path / "scen\u00e4rio"
    scenario.name = "base"
    scenario.submodel = "test"
    matrix_path = scenario.result_data_path / "base" / "los_matrices" / "test"
    matrix_path.mkdir(parents=True)
    with openmatrix.open_file(matrix_path / "beeline_.omx", "w") as matrix_file:
        matrix_file["all"] = numpy.array([[0.0, 3.0], [3.0, 0.0]])
        matrix_file.create_mapping("zone_number", [1, 2])

    matrix, zones = scenario.get_matrix("", "beeline", "all")

    numpy.testing.assert_array_equal(matrix, [[0.0, 3.0], [3.0, 0.0]])
    assert list(zones) == [1, 2]


def test_scenario_comparison_uses_scenario_results():
    class Scenario:
        zones = pandas.DataFrame(index=[1, 2])
        zone_ids = zones.index

        def __init__(self, values):
            self.accessibility = pandas.DataFrame({"value": values}, index=self.zone_ids)

    comparison = ScenarioComparison(Scenario([1, 2]), Scenario([4, 6]))

    pandas.testing.assert_frame_equal(
        comparison.accessibility_abs,
        pandas.DataFrame({"value": [3, 4]}, index=[1, 2]),
    )


@pytest.mark.parametrize(
    "mode,period,assignment_factor,occupancy",
    [("icev", "aht", 0.436, 1.62), ("airplane", "it", 0.237, 1.0)],
)
def test_cba_uses_assignment_volume_factors(mode, period, assignment_factor, occupancy):
    class Scenario:
        zones = pandas.DataFrame(index=[1])
        zone_ids = zones.index

        def __init__(self, cost):
            self.cost = cost

        def get_matrix(self, time_period, mtx_type, ass_class):
            value = 2.0 if mtx_type == "demand" else self.cost
            return numpy.array([[value]]), [1]

    comparison = ScenarioComparison(Scenario(1.0), Scenario(2.0))
    result = comparison.cba_matrix_based([mode], [period])

    assert result.loc[1, f"{mode}_demand0"] == pytest.approx(2.0 / assignment_factor)
    assert result.loc[1, f"{mode}_time"] == pytest.approx(
        2.0 * occupancy / assignment_factor
    )


def test_cba_evening_excludes_non_transit_modes():
    class Scenario:
        zones = pandas.DataFrame(index=[1])
        zone_ids = zones.index

        def get_matrix(self, time_period, mtx_type, ass_class):
            assert ass_class != "icev"
            return numpy.array([[1.0]]), [1]

    comparison = ScenarioComparison(Scenario(), Scenario())
    result = comparison.cba_matrix_based(["icev", "transit"], ["it"])

    assert "icev_demand0" not in result.columns
    assert result.loc[1, "transit_demand0"] == pytest.approx(1.0 / 0.237)


def test_vehicle_kms_uses_assignment_road_classes(monkeypatch):
    vehicle_classes = [
        "icev", "bev", "phev", "van", "bike", "truck", "semi_trailer", "trailer_truck"
    ]
    data = pandas.DataFrame({
        "type": [101, 184, 144, 191],
        "length": [2.0, 3.0, 5.0, 7.0],
        "car_time_iht": [60.0] * 4,
        "truck_time_iht": [60.0] * 4,
        **{f"{mode}_vrk_volume": [1.0] * 4 for mode in vehicle_classes},
    })
    monkeypatch.setattr(ScenarioData, "link_volumes", property(lambda self: data))

    result = ScenarioData.__new__(ScenarioData).vehicle_kms

    assert result.loc[("icev", 0), "veh_km"] == 8.0
    assert result.loc[("icev", 1), "veh_km"] == 9.0

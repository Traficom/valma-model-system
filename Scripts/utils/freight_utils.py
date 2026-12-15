import numpy
from pandas import DataFrame

from parameters.assignment import truck_fleet
from datahandling.resultdata import ResultsData
from datahandling.matrixdata import MatrixData
from assignment.freight_assignment import FreightAssignmentPeriod


def update_diagonal_cost(impedance: dict) -> dict:
    """Updates diagonal (own zone) impedance values

    Parameters
    ----------
    impedance : dict
        Mode (truck/train/...) : dict
            Type (cost/time/dist...) : numpy 2d matrix
    
    Returns
    -------
    dict
        Mode (truck/train/...) : dict
            Type (cost/time/dist...) : numpy 2d matrix
    """
    for mode in impedance:
        if mode in truck_fleet:
            for imp_type in ("cost", "dist"):
                if imp_type not in impedance[mode]:
                    continue
                mtx = impedance[mode][imp_type]
                diag_values = numpy.min(
                    numpy.where(mtx > 0, mtx, numpy.inf), axis=1)
                numpy.fill_diagonal(mtx, diag_values)
        else:
            for imp_type in impedance[mode]:
                if "time" in imp_type or "aux_cost" in imp_type:
                    numpy.fill_diagonal(impedance[mode][imp_type], 999999)
    return impedance


def write_domestic_leg_summary(demand_trade: dict, impedance: dict,
                               resultdata: ResultsData):
    """Write summary for trade demand's domestic leg including transported
    commodity, trade type (export/import), mode, tons and ton mileage.
    """
    rows = [
        {
            "Commodity": name,
            "Type": trade_type,
            "Mode": mode,
            "Tons (t/annual)": numpy.sum(demand_trade[purpose][mode], dtype=numpy.float32),
            "Ton mileage (tkm/annual)": numpy.sum(
                demand_trade[purpose][mode] * impedance[mode]["dist"], dtype=numpy.int64),
        }
        for purpose in demand_trade
        for name, trade_type in [purpose.split("_")]
        for mode in demand_trade[purpose]
    ]
    filename = "freight_domestic_leg_summary.txt"
    resultdata.print_concat(DataFrame(rows), filename)


def write_vehicle_summary(demand: dict, impedance: dict, resultdata: ResultsData):
    """Write summary for truck classes and their mileage."""
    modes = list(demand)
    df = DataFrame(data={
        "Mode": modes,
        "Vehicle trips (day)": numpy.array([
            numpy.sum(demand[mode]) for mode in modes], dtype=numpy.int32),
        "Vehicle mileage (vkm/day)": numpy.array([
            numpy.sum(impedance["truck"]["dist"]*demand[mode])
            for mode in modes], dtype=numpy.int64)
    })
    filename = "freight_vehicle_summary.txt"
    resultdata.print_data(df, filename)

from __future__ import annotations
from typing import TYPE_CHECKING
import numpy
from pandas import DataFrame

import utils.log as log
from parameters.assignment import truck_fleet, truck_classes
from datahandling.resultdata import ResultsData
from datahandling.matrixdata import MatrixData
from assignment.freight_assignment import FreightAssignmentPeriod
from assignment.datatypes.car import TruckMode

if TYPE_CHECKING:
    from assignment.emme_bindings.emme_project import EmmeProject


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

def clean_extra_attributes(network: FreightAssignmentPeriod, ep: EmmeProject):
    """Remove temporary truck-volume extra attributes."""
    for mode in network.assignment_modes.values():
        if isinstance(mode, TruckMode):
            attribute = mode.temp_volume_attr
            if network.emme_scenario.extra_attribute(attribute) is None:
                log.info(f"Extra attribute '{attribute}' doesn't exist")
            else:
                ep._delete_extra_attribute(
                    extra_attribute=attribute, scenario=network.emme_scenario)

def clean_network_fields(network: FreightAssignmentPeriod, ep: EmmeProject):
    """Remove fleet-specific volume network fields not in base truck classes."""
    for mode in truck_fleet:
        if mode not in truck_classes:
            volume_attr = network.assignment_modes[mode].volume_attr
            network_field = f"LINK#{volume_attr[1:]}"
            if network.emme_scenario.network_field("LINK", volume_attr) is None:
                log.info(f"Network field '{network_field}' doesn't exist")
            else:
                ep._delete_network_field(
                    network_field=network_field, scenario=network.emme_scenario)

class StoreDemand():
    """Handles demand dimension compatibility when storing demand matrices 
    into Emme and omx-files.
    """

    def __init__(self, 
                 freight_network: FreightAssignmentPeriod, 
                 resultmatrices: MatrixData, 
                 all_zone_numbers: numpy.ndarray, 
                 zone_numbers: numpy.ndarray):
        self.network = freight_network
        self.resultmatrices = resultmatrices
        self.all_zones = all_zone_numbers
        self.zones = zone_numbers

    def store(self, mode: str, demand: numpy.ndarray, 
              omx_filename: str = "", key_prefix: str = ""):
        """Stores demand matrices into Emme and as omx if user has given
        name for the .omx file. 

        Parameters
        ----------
        mode : str
            freight mode/assignment class
        demand : numpy.ndarray
            matrix that is set to Emme
        omx_filename : str, by default empty string
            optional name of an external .omx file for saving results
        key_prefix : str, by default empty string
            optional name prefix for matrix e.g. purpose name
        """
        emme_mtx = self.assess_dimensions(demand)
        self.network.set_matrix(mode, emme_mtx)
        if omx_filename:
            with self.resultmatrices.open(omx_filename, self.network.name, 
                                          self.all_zones, m="a") as mtx:
                keyname = f"{key_prefix}_{mode}" if key_prefix else mode
                mtx[keyname] = emme_mtx

    def assess_dimensions(self, demand: numpy.ndarray) -> numpy.ndarray:
        """Evaluates whether given demand matrix needs to be padded with zones 
        to maintain zone compatibility with scenario's Emme network.

        Parameters
        ----------
        demand : numpy.ndarray
            type demand matrix which is assessed before setting into Emme

        Returns
        -------
        numpy.ndarray
            demand with/without zone padding
        """
        fill_mtx = demand
        nr_all_zones = self.all_zones.size
        nr_zones = self.zones.size
        if demand.size != nr_all_zones**2:
            fill_mtx = numpy.zeros([nr_all_zones, nr_all_zones], dtype=numpy.float32)
            fill_mtx[:nr_zones, :nr_zones] = demand
        return fill_mtx

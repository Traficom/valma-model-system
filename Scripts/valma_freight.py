from argparse import ArgumentParser
import sys
from pathlib import Path
import numpy
import json

import utils.log as log
import utils.config
import parameters.assignment as param
from datahandling.zonedata import FreightZoneData
from datahandling.resultdata import ResultsData
from assignment.emme_assignment import EmmeAssignmentModel
from assignment.emme_bindings.emme_project import EmmeProject
from datahandling.matrixdata import MatrixData
from datatypes.commodity import (
    DomesticCommodity, ForeignCommodity, create_commodities)
from utils.freight_utils import (
    StoreDemand, update_diagonal_cost, write_domestic_leg_summary, 
    write_vehicle_summary, clean_extra_attributes, clean_network_fields
)
from datahandling.traversaldata import transform_traversal_data
from parameters.commodity import commodity_conversion
from travel_iteration import DEMAND_MATRIX_FOLDER


def main(args):
    # Connect to emme project, set zonedata and other path variables
    zone_data_file = Path(args.zone_data_file)
    cost_data_file = Path(args.cost_data_file)
    result_data_folder = Path(args.result_data_folder, args.scenario_name)
    emme_project_path = Path(args.emme_project_file)
    parameters_path = Path(__file__).parent / "parameters" / "freight"
    trade_demand_file = Path(args.trade_demand_file)
    save_matrices = True if args.specify_commodity_names else False
    ep = EmmeProject(emme_project_path)
    ep.try_open_db("koko_suomi")
    ep.start()
    ass_model = EmmeAssignmentModel(ep,
                                    first_scenario_id=args.first_scenario_id,
                                    submodel="freight",
                                    save_matrices=save_matrices,
                                    first_matrix_id=args.first_matrix_id)
    zonedata = FreightZoneData(zone_data_file, ass_model.zone_numbers, "koko_suomi")
    resultdata = ResultsData(result_data_folder)
    resultmatrices = MatrixData(
        result_data_folder / DEMAND_MATRIX_FOLDER / "koko_suomi")
    costdata = json.loads(cost_data_file.read_text("utf-8"))
    
    # Set foreign purposes and fetch impedances
    foreign_commodities: dict[str, ForeignCommodity] = create_commodities(
        parameters_path / "foreign", zonedata, resultdata, costdata["freight"])
    ass_model.prepare_freight_network(
        costdata["vehicle_km_cost"], costdata["vehicle_hour_cost"])
    store_demand = StoreDemand(ass_model.freight_network, resultmatrices, 
                               zonedata.all_zone_numbers, zonedata.zone_numbers)
    impedance = ass_model.freight_network.assign()
    impedance = update_diagonal_cost(impedance)

    log.info("Reads marine ship impedances from network")
    trade_demand = {}
    marine_export = ass_model.freight_network.read_ship_impedances(True)
    marine_import = ass_model.freight_network.read_ship_impedances(False)
    for commodity in foreign_commodities.values():
        log.info(f"Calculating trade route for purpose: {commodity.name}")
        marine_data = marine_export if commodity.is_export else marine_import
        demand = commodity.run_trade_route_module(
            impedance, *marine_data, trade_demand_file)
        trade_demand[commodity.name] = demand
    resultdata.flush()
    fin_border_ids = list(marine_export[1].values())

    # Prepare domestic model by splicing impedances, adding common dist key
    # and initializing final demand matrix 
    for ass_class in list(impedance):
        for mtx_type, mtx in impedance[ass_class].items():
            impedance[ass_class][mtx_type] = mtx[:zonedata.nr_zones, :zonedata.nr_zones]
        if ass_class in param.freight_modes:
            impedance[ass_class]["dist"] = sum(
                mtx for key, mtx in impedance[ass_class].items()
                if key.startswith("dist_"))
    total_vehicles = {mode: numpy.zeros([zonedata.nr_zones, zonedata.nr_zones], dtype="float32")
                      for mode in param.truck_classes}
    total_tons = {mode: numpy.zeros([zonedata.nr_zones, zonedata.nr_zones], dtype="float32")
                  for mode in param.freight_modes}
    
    commodities: dict[str, DomesticCommodity] = create_commodities(
        parameters_path / "domestic", zonedata, resultdata, costdata["freight"])
    # Run domestic demand calculation
    for commodity in commodities.values():
        log.info(f"Calculating demand for purpose: {commodity.name}")
        demand = commodity.calc_traffic(impedance, args.logistics_iterations)
        for mode in demand:
            if mode in total_tons:
                total_tons[mode] += demand[mode]
            omx_filename = ("freight_demand_tons" if commodity.name
                            in args.specify_commodity_names else "")
            store_demand.store(mode, demand[mode], omx_filename, commodity.name)
        if commodity.name in args.specify_commodity_names:
            ass_model.freight_network.save_network_volumes(commodity.name, "commodity_flow")
        # Calc aux tons
        ass_model.freight_network.output_traversal_matrix(set(demand), resultdata.path)
        aux_demand = transform_traversal_data(resultdata.path, zonedata.zone_numbers)
        if "truck" in demand:
            # transform tons to vehicles
            domestic_tons = demand["truck"] + sum(aux_demand.values())
            dom_leg_tons = commodity.calc_trade_mode_share(
                demand, trade_demand, fin_border_ids)
            for mode in commodity.truck_fleet:
                ass_class = param.truck_fleet[mode]
                total_vehicles[ass_class] += commodity.calc_vehicles(domestic_tons, mode)
                for foreign_purpose in dom_leg_tons:
                    total_vehicles[ass_class] += foreign_commodities[foreign_purpose].calc_vehicles(
                        dom_leg_tons[foreign_purpose]["truck"], mode)
            write_domestic_leg_summary(dom_leg_tons, impedance, resultdata)
        commodity.write_summary(demand, aux_demand, impedance)
        commodity.write_zone_summary(demand)
    write_vehicle_summary(total_vehicles, impedance, resultdata)
    resultdata.flush()
    
    log.info("Performing end assigment for vehicles")
    for ass_class, vehicle_mtx in total_vehicles.items():
        vehicle_mtx *= param.truck_expansion_factors[ass_class]
        store_demand.store(ass_class, vehicle_mtx, "freight_demand")
    ass_model.freight_network._assign_trucks()
    log.info("Performing end assigment for tons")
    for ass_class in param.freight_modes:
        store_demand.store(ass_class, total_tons[ass_class], "freight_tons")
    ass_model.freight_network.save_network_volumes("tons", "tons_flow")

    clean_extra_attributes(ass_model.freight_network, ep)
    clean_network_fields(ass_model.freight_network, ep)
    if not args.save_matrices:
        ass_model.del_emme_matrices()
    if args.del_strat_files:
        ep.del_strat_files()
    log.info("Simulation ended")


if __name__ == "__main__":
    parser = ArgumentParser(epilog="VALMA freight model-system entry point script.")
    config = utils.config.read_from_file()
    
    parser.add_argument(
        "--log-level",
        choices={"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
    parser.add_argument(
        "--log-format",
        choices={"TEXT", "JSON"})
    parser.add_argument(
        "--scenario-name",
        type=str,
        help="Scenario name.")
    parser.add_argument(
        "--zone-data-file",
        type=str,
        help="Path to file containing forecast zonedata.")
    parser.add_argument(
        "--cost-data-file",
        type=str,
        help="Path to file containing transport cost data.")
    parser.add_argument(
        "--result-data-folder",
        type=str,
        help="Path to folder where result data is saved to.")
    parser.add_argument(
        "--emme-project-file",
        type=str,
        help="Filepath to .emp EMME-project-file.")
    parser.add_argument(
        "--first-scenario-id",
        type=int,
        help="First scenario ID within EMME project (.emp).")
    parser.add_argument(
        "--first-matrix-id",
        type=int,
        help="First matrix ID within EMME project (.emp).")
    parser.add_argument(
        "-d", "--del-strat-files",
        action="store_true",
        help="Using this flag deletes strategy files from Emme-project Database folder.")
    parser.add_argument(
        "--specify-commodity-names",
        nargs="*",
        choices=commodity_conversion,
        help="Specify commodity names to be assigned and saved as matrix.")
    parser.add_argument(
        "--trade-demand-file",
        type=str,
        help="Path to .omx file containing freight foreign trade demand.")
    parser.add_argument(
        "--logistics_iterations",
        type=int,
        help="Maximum number of performed logistics model iterations.")
    parser.add_argument(
        "-e", "--save-emme-matrices",
        dest="save_matrices",
        action="store_true",
        help="Using this flag saves matrices to Emme-project Database folder.")

    parser.set_defaults(
        **{key.lower(): val for key, val in config.items()})
    args = parser.parse_args()
    log.initialize(args)
    if sys.version_info.major == 3:
        main(args)
    else:
        log.error("Python version not supported, must use version 3")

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
from utils.freight_utils import update_diagonal_cost, write_vehicle_summary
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

    # TODO: Move dist matrix formation to assignment model
    for ass_class in list(impedance):
        if ass_class in param.freight_modes:
            impedance[ass_class]["dist"] = sum(
                mtx for key, mtx in impedance[ass_class].items()
                if key.startswith("dist_"))
    zone_numbers = zonedata.all_zone_numbers
    nr_zones = zone_numbers.size
    total_vehicles = {mode: numpy.zeros([nr_zones, nr_zones], dtype="float32")
                      for mode in param.truck_classes}
    total_tons = {mode: numpy.zeros([nr_zones, nr_zones], dtype="float32")
                  for mode in param.freight_modes}
    
    commodities: dict[str, DomesticCommodity] = create_commodities(
        parameters_path / "domestic", zonedata, resultdata, costdata["freight"])
    # Run domestic demand calculation
    for commodity in commodities.values():
        log.info(f"Calculating demand for purpose: {commodity.name}")
        tons, vehicles = commodity.calc_traffic(
            impedance, trade_demand, fin_border_ids, args.logistics_iterations)
        for ass_class in vehicles:
            total_vehicles[ass_class] += vehicles[ass_class]
        for mode, mtx in tons.items():
            ass_model.freight_network.set_matrix(mode, mtx)
            if mode in total_tons:
                total_tons[mode] += mtx
            if commodity.name in args.specify_commodity_names:
                with resultmatrices.open(
                        "freight_commodity", "tons", zone_numbers, m='a'
                        ) as omx_file:
                    omx_file[f"{commodity.name}_{mode}"] = mtx
        if commodity.name in args.specify_commodity_names:
            ass_model.freight_network.save_network_volumes(commodity.name)
        # Calc aux tons
        ass_model.freight_network.output_traversal_matrix(
            set(tons), resultdata.path)
        aux_demand = transform_traversal_data(
            resultdata.path, zone_numbers)
        if "truck" in vehicles:
            # transform tons to vehicles
            aux_tons = sum(aux_demand.values())
            for ass_class in param.truck_classes:
                total_vehicles[ass_class] += commodity.calc_vehicles(
                    aux_tons, ass_class)
        commodity.write_summary(tons, aux_demand, impedance)
    write_vehicle_summary(total_vehicles, impedance, resultdata)
    resultdata.flush()
    
    log.info("Performing end assigment for vehicles")
    with resultmatrices.open("demand", "vrk", zone_numbers, m='w') as omx_file:
        for ass_class, vehicle_mtx in total_vehicles.items():
            vehicle_mtx *= param.truck_expansion_factors[ass_class]
            ass_model.freight_network.set_matrix(ass_class, vehicle_mtx)
            omx_file[ass_class] = vehicle_mtx
    ass_model.freight_network._assign_trucks()
    log.info("Performing end assigment for tons")
    with resultmatrices.open("freight", "tons", zone_numbers, m='w') as omx_file:
        for ass_class, ton_mtx in total_tons.items():
            ass_model.freight_network.set_matrix(ass_class, ton_mtx)
            omx_file[ass_class] = ton_mtx
    ass_model.freight_network.save_network_volumes("tons")
    log.info("Simulation ready.")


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

    parser.set_defaults(
        **{key.lower(): val for key, val in config.items()})
    args = parser.parse_args()
    log.initialize(args)
    if sys.version_info.major == 3:
        main(args)
    else:
        log.error("Python version not supported, must use version 3")

from argparse import ArgumentParser
import sys
from pathlib import Path

import fiona
import pandas

from datahandling.resultdata import ResultsData
from datahandling.zonedata import ZoneData
from demand.travel import TravelDemandModel
import utils.config
import utils.log as log
from parameters.version import VALMA_VERSION, git_provenance


def main(args):
    zone_data_file = Path(args.zone_data_file)
    result_data_folder = Path(args.result_data_folder, args.scenario_name)
    if not zone_data_file.is_file():
        raise NameError(
            "Forecast data file '{}' does not exist.".format(
                zone_data_file))

    # Read zone numbers
    if len(fiona.listlayers(zone_data_file)) > 1:
            msg = f"Multiple layers found in file {zone_data_file}"
            log.error(msg)
            raise TypeError(msg)
    with fiona.open(zone_data_file, ignore_geometry=True) as colxn:
        data = pandas.DataFrame(
            [record["properties"] for record in colxn],
            columns=list(colxn.schema["properties"]))

    zonedata = ZoneData(
        zone_data_file, data["zone_id"], args.submodel,
        car_dist_cost=0.12,
        electric_car_share={"default": {"bev": 0.05, "phev": 0.05}})
    resultdata = ResultsData(result_data_folder)
    dm = TravelDemandModel(zonedata, resultdata, [])

    # Run  simulation for one iteration.
    dm.calculate_individual_car_ownership()
    resultdata.flush()
    log.info("Simulation ended.")


if __name__ == "__main__":
    # Initially read defaults from config file ("dev-config.json")
    # but allow override via command-line arguments
    config = utils.config.read_from_file()
    parser = ArgumentParser(epilog="VALMA travel model-system entry point script.")
    parser.add_argument(
        "--version",
        action="version",
        version="VALMA " + VALMA_VERSION)
    parser.add_argument(
        "--json",
        type=str,
        help="Read parameters from file, override command-line and dev-config.json arguments",
    )
    # Logging
    parser.add_argument(
        "--log-level",
        choices={"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"},
    )
    parser.add_argument(
        "--log-format",
        choices={"TEXT", "JSON"},
    )
    parser.add_argument(
        "--scenario-name",
        type=str,
        help="Name of HELMET scenario. Influences result folder name and log file name.")
    parser.add_argument(
        "--results-path",
        type=str,
        help="Path to folder where result data is saved to.")
    parser.add_argument(
        "--submodel",
        type=str,
        help="Name of submodel, used for choosing appropriate zone mapping")
    parser.add_argument(
            "--zone-data-file",
            type=str,
            help="Path to folder containing forecast zonedata")
    parser.set_defaults(
        **{key.lower(): val for key, val in config.items()})
    args = parser.parse_args()
    args_dict = vars(args)
    if args.json is not None:
        config = utils.config.read_from_file(args.json)
        for key, val in config.items():
            args_dict[key.lower()] = val

    log.initialize(args)
    log.info("VALMA_VERSION=" + VALMA_VERSION)
    log.info("GIT_PROVENANCE=" + git_provenance())
    log.debug('sys.version_info=' + str(sys.version_info[0]))
    log.debug('sys.path=' + str(sys.path))
    log.debug(utils.config.dump(args_dict))
    # Car ownership model uses neither EMME nor cost data
    log.write_run_params(utils.config.dump(
        {**args_dict, "do_not_use_emme": True, "cost_data_file": None,
         "run_name": "cars"}))

    if sys.version_info.major == 3:
        main(args)
    else:
        log.error("Python version not supported, must use version 3")

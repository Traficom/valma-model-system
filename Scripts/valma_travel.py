from argparse import ArgumentParser, ArgumentTypeError
import sys
from pathlib import Path
import shutil

import utils.config
import utils.log as log
from assignment.emme_assignment import EmmeAssignmentModel
from assignment.mock_assignment import MockAssignmentModel
from assignment.assignment_period import AssignmentPeriod
from travel_iteration import (
    ModelSystem,
    LOS_MATRIX_FOLDER,
    DEMAND_MATRIX_FOLDER,
    BUSINESS_AND_OVERNIGHT_FOLDER)
from datahandling.matrixdata import MatrixData



def main(args):
    calculate_long_dist_demand = args.long_dist_demand_forecast == "calc"
    long_dist_matrices_path = (None
        if args.long_dist_demand_forecast in ("calc", "base")
        else Path(args.long_dist_demand_forecast))
    if args.end_assignment_only or args.car_end_assignment_only:
        iterations = 0
    elif calculate_long_dist_demand or args.stored_speed_assignment is not None:
        iterations = 1
    elif args.iterations > 0:
        iterations = args.iterations
    else:
        raise ArgumentTypeError(
            "Iteration number {} not valid".format(args.iterations))
    base_matrices_path = Path(args.base_data_folder, DEMAND_MATRIX_FOLDER)
    freight_matrices_path = (Path(args.freight_matrix_path)
        if args.freight_matrix_path is not None else None)
    zone_data_file = Path(args.zone_data_file)
    cost_data_file = Path(args.cost_data_file)
    result_data_folder = Path(args.result_data_folder, args.scenario_name)
    emme_project_path = Path(args.emme_project_file)
    log_extra = {
        "status": {
            "name": args.scenario_name,
            "state": "starting",
            "current": 0,
            "completed": 0,
            "failed": 0,
            "total": iterations,
            "log": str(log.filename),
            "converged": 0,
        }
    }
    if not base_matrices_path.is_dir():
        raise NameError(
            "Baseline matrix directory '{}' does not exist.".format(
                base_matrices_path))
    if not zone_data_file.is_file():
        raise NameError(
            "Forecast data file '{}' does not exist.".format(
                zone_data_file))

    # Choose and initialize the Traffic Assignment (supply)model
    kwargs = {
        "use_free_flow_speeds": calculate_long_dist_demand,
        "delete_extra_matrices": args.delete_extra_matrices,
        "delete_strat_files": args.del_strat_files,
    }
    if calculate_long_dist_demand:
        kwargs["time_periods"] = {"vrk": "WholeDayPeriod"}
    if args.do_not_use_emme:
        log.info("Initializing MockAssignmentModel...")
        subfolder = (BUSINESS_AND_OVERNIGHT_FOLDER
                     if calculate_long_dist_demand else args.submodel)
        mock_result_path = result_data_folder / LOS_MATRIX_FOLDER / subfolder
        mock_demand_path = result_data_folder / DEMAND_MATRIX_FOLDER / subfolder
        if not mock_result_path.is_dir():
            raise NameError(
                "Mock Results directory {} does not exist.".format(
                    mock_result_path))
        ass_model = MockAssignmentModel(
            MatrixData(mock_result_path), MatrixData(mock_demand_path),
            **kwargs)
    else:
        if not emme_project_path.is_file():
            raise NameError(
                ".emp project file not found in given '{}' location.".format(
                    emme_project_path))
        log.info("Initializing Emme...")
        from assignment.emme_bindings.emme_project import EmmeProject
        ep = EmmeProject(emme_project_path)
        ep.try_open_db(args.submodel)
        ep.start()
        ass_model = EmmeAssignmentModel(
            ep, first_scenario_id=args.first_scenario_id,
            submodel=args.submodel,
            separate_emme_scenarios=args.separate_emme_scenarios,
            save_matrices=args.save_matrices,
            first_matrix_id=args.first_matrix_id, **kwargs)
    # Initialize model system (wrapping Assignment-model,
    # and providing demand calculations as Python modules)
    # Read input matrices (.omx) and zonedata (.csv)
    log.info("Initializing matrices and models...", extra=log_extra)
    model_args = (zone_data_file, cost_data_file,
                  base_matrices_path, result_data_folder, ass_model, args.submodel,
                  args.mode_dest_calibration_file, args.municipality_calibration_file,
                  long_dist_matrices_path, freight_matrices_path)
    model = ModelSystem(
        *model_args, bike_and_walk_network=args.bike_and_walk_network,
        bike_and_walk_zones=args.bike_and_walk_zones)
    log_extra["status"]["results"] = model.mode_share

    # Run traffic assignment simulation for N iterations,
    # on last iteration model-system will save the results
    log_extra["status"]["state"] = "preparing"
    log.info(
        "Starting simulation with {} iterations...".format(iterations),
        extra=log_extra)
    stored_speed_assignment = (None if args.stored_speed_assignment is None
        else [Path(path) for path in args.stored_speed_assignment])
    try:
        if len(stored_speed_assignment) == 0:
            stored_speed_assignment.append(result_data_folder)
    except TypeError:
        pass
    try:
        impedance = model.assign_base_demand(
            iterations==0, args.car_end_assignment_only,
            stored_speed_assignment)
    except Exception as error:
        log.error("Error occurred while assigning base demand.", error)
        if not args.save_matrices and not args.do_not_use_emme:
            del_emme_matrices(ass_model)
        if args.del_strat_files:
            del_strat_files(emme_project_path)
        return
    log_extra["status"]["state"] = "running"
    i = 1
    while i <= iterations:
        log_extra["status"]["current"] = i
        try:
            log.info(f"--- STARTING ITERATION {i} ---", extra=log_extra)
            impedance = (model.run_iteration(impedance, "last")
                         if i == iterations
                         else model.run_iteration(impedance, i))
            log_extra["status"]["completed"] += 1
        except Exception as error:
            log_extra["status"]["failed"] += 1
            log.error(f"Exception at iteration {i}", error)
            log.error(
                "Fatal error occured, simulation aborted.", extra=log_extra)
            break
        gap = model.convergence[-1] # Last iteration convergence
        convergence_criteria_fulfilled = gap["max_gap"] < args.max_gap and gap["rel_gap"] < args.rel_gap
        if i == iterations:
            log_extra["status"]['state'] = 'finished'
        elif convergence_criteria_fulfilled:
            iterations = i + 1
        #This is here separately because the model can converge in the last iteration as well
        if convergence_criteria_fulfilled: 
            log_extra["status"]["converged"] = 1
        i += 1
    
    if not log_extra["status"]["converged"]: log.warn("Model has not converged")

    if not args.save_matrices and not args.do_not_use_emme:
        del_emme_matrices(ass_model)

    if args.del_strat_files:
        del_strat_files(emme_project_path)
    log.info("Simulation ended.", extra=log_extra)


def del_emme_matrices(ass_model: EmmeAssignmentModel):
    try:
        matrix_ids = [mtx.id for mtx
                      in ass_model.emme_project.modeller.emmebank.matrices()]
        for idx in matrix_ids:
            ass_model.emme_project.modeller.emmebank.delete_matrix(idx)
        log.info("EMME matrices deleted")
    except Exception as error:
        log.error("Error occurred while deleting EMME matrices.", error)


def del_strat_files(emme_project_path: Path):
    db_path = emme_project_path.parent / "database"
    for f in list(db_path.glob("STRAT_s*")) + list(db_path.glob("STRATS_s*/*")):
        try:
            f.unlink()
        except:
            log.info(f"Not able to remove file {f}.")
    log.info(f"Removed strategy files in {db_path}")


if __name__ == "__main__":
    # Initially read defaults from config file ("dev-config.json")
    # but allow override via command-line arguments
    config = utils.config.read_from_file()
    parser = ArgumentParser(epilog="VALMA travel model-system entry point script.")
    parser.add_argument(
        "--version",
        action="version",
        version="helmet " + str(config.VERSION))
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
        "-o", "--end-assignment-only",
        action="store_true",
        help="Using this flag runs only end assignment of base demand matrices.",
    )
    parser.add_argument(
        "-c", "--car-end-assignment-only",
        action="store_true",
        help=("Using this flag runs only end assignment of base demand "
              + "matrices for car trips."),
    )
    parser.add_argument(
        "-l", "--long-dist-demand-forecast",
        type=str,
        help=("If 'calc', runs assigment with free-flow speed and "
              + "calculates demand for long-distance trips. "
              + "If 'base', takes long-distance trips from base matrices. "
              + "If path, takes long-distance trips from that path.")
    )
    parser.add_argument(
        "-f", "--freight-matrix-path",
        type=str,
        help=("If specified, take freight demand matrices from path.")
    )
    parser.add_argument(
        "-x", "--stored-speed-assignment",
        type=str,
        nargs="*",
        help=("Using this flag runs assigment with stored (fixed) speed. "
              + "If argument is followed by list of scenarios, "
              + "stored speeds will be imported from result path "
              + "for these scenarios.")
    )
    parser.add_argument(
        "-a", "--run-agent-simulation",
        dest="is_agent_model",
        action="store_true",
        help="Using this flag runs agent simulations instead of aggregate model.",
    )
    parser.add_argument(
        "-m", "--do-not-use-emme",
        action="store_true",
        help="Using this flag runs with MockAssignmentModel instead of EmmeAssignmentModel, not requiring EMME.",
    )
    parser.add_argument(
        "-s", "--separate-emme-scenarios",
        action="store_true",
        help="Using this flag creates four new EMME scenarios and saves network time-period specific results in them.",
    )
    parser.add_argument(
        "-e", "--save-emme-matrices",
        dest="save_matrices",
        action="store_true",
        help="Using this flag saves matrices for all time periods to Emme-project Database folder.",
    )
    parser.add_argument(
        "-d", "--del-strat-files",
        action="store_true",
        help="Using this flag deletes strategy files from Emme-project Database folder.",
    )
    parser.add_argument(
        "--scenario-name",
        type=str,
        help="Name of HELMET scenario. Influences result folder name and log file name."),
    parser.add_argument(
        "--result-data-folder",
        type=str,
        help="Path to folder where result data is saved to."),
    parser.add_argument(
        "--submodel",
        type=str,
        help="Name of submodel, used for choosing appropriate zone mapping"),
    parser.add_argument(
        "--emme-project-file",
        type=str,
        help="Filepath to .emp EMME-project-file"),
    parser.add_argument(
        "--first-scenario-id",
        type=int,
        help="First (biking) scenario ID within EMME project (.emp)."),
    parser.add_argument(
        "--first-matrix-id",
        type=int,
        help="First matrix ID within EMME project (.emp). Used only if --save-emme-matrices."),
    parser.add_argument(
        "--base-data-folder",
        type=str,
        help="Path to folder containing both baseline zonedata and -matrices (Given privately by project manager)"),
    parser.add_argument(
        "--zone-data-file",
        type=str,
        help="Path to folder containing forecast zonedata"),
    parser.add_argument(
        "--bike-and-walk-network",
        type=str,
        help=("GeoPackage with the walk and bike networks as layers 'walk' "
              + "and 'bike', for valma_bike_and_walk. If given, walk and bike "
              + "LOS and link volumes come from it instead of EMME. "
              + "Empty: not used.")),
    parser.add_argument(
        "--bike-and-walk-zones",
        type=str,
        help=("GeoPackage of zone polygons, with a --submodel column naming "
              + "their zones, for valma_bike_and_walk to route between, "
              + "giving every zone a routed intrazonal distance. Empty: route "
              + "between EMME's centroids, keeping EMME's intrazonal times "
              + "and distances. Needed with --do-not-use-emme.")),
    parser.add_argument(
        "--cost-data-file",
        type=str,
        help="Path to file containing transport cost data"),
    parser.add_argument(
        "--mode-dest-calibration-file",
        type=str,
        help="Path to file containing mode and destination choice calibration data"),
    parser.add_argument(
        "--municipality-calibration-file",
        type=str,
        help="Path to file containing municipality calibration data"),
    parser.add_argument(
        "--iterations",
        type=int,
        help="Maximum number of demand model iterations to run (each using re-calculated impedance from traffic and transit assignment)."),
    parser.add_argument(
        "--max-gap",
        type=float,
        help="Car work matrix maximum change between iterations"),
    parser.add_argument(
        "--rel-gap",
        type=float,
        help="Car work matrix relative change between iterations"),
    parser.add_argument(
        "-t", "--use-fixed-transit-cost",
        action="store_true",
        help="Using this flag activates use of pre-calculated (fixed) transit costs."),
    parser.add_argument(
        "--delete-extra-matrices",
        action="store_true",
        help="Using this flag means that only matrices needed in demand calculation will be stored.")
    parser.set_defaults(
        **{key.lower(): val for key, val in config.items()})
    args = parser.parse_args()
    args_dict = vars(args)
    if args.json is not None:
        config = utils.config.read_from_file(args.json)
        for key, val in config.items():
            args_dict[key.lower()] = val

    log.initialize(args)
    log.debug("lem_version=" + str(config.VERSION))
    log.debug('sys.version_info=' + str(sys.version_info[0]))
    log.debug('sys.path=' + str(sys.path))
    json_dump = utils.config.dump(args_dict)
    log.debug(json_dump)
    p = Path(args.result_data_folder, args.scenario_name, "runtime_params.json")
    with open(p, 'w') as file:
        file.write(json_dump)

    if sys.version_info.major == 3:
        main(args)
    else:
        log.error("Python version not supported, must use version 3")

from argparse import ArgumentParser
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import utils.config
import utils.log as log
import parameters.assignment as param
from parameters.version import VALMA_VERSION, git_provenance


# Parameters that are taken from the model run being archived
RUN_PARAMETERS = (
    "zone_data_file",
    "cost_data_file",
    "submodel",
    "emme_project_file",
    "do_not_use_emme",
    "first_scenario_id",
    "separate_emme_scenarios",
    "long_dist_demand_forecast",
)


def main(args):
    result_data_folder = Path(args.result_data_folder, args.scenario_name)
    zone_data_file = Path(args.zone_data_file)
    cost_data_file = Path(args.cost_data_file)
    runtime_params_file = result_data_folder / "runtime_params.json"
    if not zone_data_file.is_file():
        raise NameError(
            "Forecast data file '{}' does not exist.".format(
                zone_data_file))
    if not cost_data_file.is_file():
        raise NameError(
            "Cost data file '{}' does not exist.".format(cost_data_file))

    archive_path = Path(args.result_data_folder, f"{args.scenario_name}.zip")
    # Temporary folder is in result data folder, so that the finished
    # archive can be moved in place without destroying an existing
    # archive if something fails
    with TemporaryDirectory(dir=args.result_data_folder) as temp_dir:
        files = {path.name: path for path
                 in (zone_data_file, cost_data_file, runtime_params_file)}
        if not args.do_not_use_emme:
            scenario_folder = Path(temp_dir, "emme_scenarios")
            export_emme_scenarios(
                Path(args.emme_project_file), args.submodel,
                get_scenario_ids(args), scenario_folder)
            for path in scenario_folder.rglob("*"):
                if path.is_file():
                    files[path.relative_to(temp_dir).as_posix()] = path
        log.info(f"Creating archive {archive_path}")
        # Includes also rotated log files
        for path in result_data_folder.glob("*.log*"):
            files[path.name] = path
        temp_archive_path = Path(temp_dir, archive_path.name)
        with ZipFile(temp_archive_path, 'w', ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
        temp_archive_path.replace(archive_path)
    log.info(f"Archive saved to {archive_path}")


def get_scenario_ids(args):
    """Get ids of the EMME scenarios used in the model run."""
    first_id = args.first_scenario_id
    if not args.separate_emme_scenarios:
        return [first_id]
    time_periods = (["vrk"] if args.long_dist_demand_forecast == "calc"
                    else param.time_periods)
    # First scenario is followed by day scenario and one scenario
    # per time period, see EmmeAssignmentModel.prepare_network()
    return list(range(first_id, first_id + len(time_periods) + 2))


def export_emme_scenarios(emme_project_path: Path,
                          submodel: str,
                          scenario_ids: list,
                          export_folder: Path):
    """Export scenarios from EMME database.

    Parameters
    ----------
    emme_project_path : Path
        Path to EMME project (.emp) file
    submodel : str
        Name of submodel, used for choosing EMME database
    scenario_ids : list
        Ids of EMME scenarios to export
    export_folder : Path
        Folder where one sub-folder per scenario is created,
        named after scenario title
    """
    if not emme_project_path.is_file():
        raise NameError(
            ".emp project file not found in given '{}' location.".format(
                emme_project_path))
    log.info("Initializing Emme...")
    from assignment.emme_bindings.emme_project import EmmeProject
    ep = EmmeProject(emme_project_path)
    ep.try_open_db(submodel)
    ep.start()
    export_scenario = ep.modeller.tool(
        "inro.emme.data.scenario.export_scenario")
    scenario_folders = []
    # All scenarios are checked before the time-consuming export
    for scenario_id in scenario_ids:
        scenario = ep.modeller.emmebank.scenario(scenario_id)
        if scenario is None:
            raise ValueError(f"EMME project has no scenario {scenario_id}")
        title = scenario.title
        # Windows would silently drop a trailing dot or space
        if (not title or title.endswith((".", " "))
                or re.search(r'[<>:"/\\|?*\x00-\x1f]', title)):
            raise ValueError(
                f"Title '{title}' of EMME scenario {scenario.number} "
                + "cannot be used as folder name.")
        scenario_folder = export_folder / title
        if scenario_folder.exists():
            raise ValueError(
                f"Title '{title}' of EMME scenario {scenario.number} "
                + "is used by another scenario.")
        scenario_folder.mkdir(parents=True)
        scenario_folders.append((scenario, scenario_folder))
    for scenario, scenario_folder in scenario_folders:
        export_scenario(export_path=str(scenario_folder), scenario=scenario)
        log.info(f"EMME scenario {scenario.number} exported")


if __name__ == "__main__":
    # Initially read defaults from config file ("dev-config.json")
    # but allow override via command-line arguments
    config = utils.config.read_from_file()
    parser = ArgumentParser(epilog="VALMA project archiving script.")
    parser.add_argument(
        "--version",
        action="version",
        version="VALMA " + VALMA_VERSION)
    parser.add_argument(
        "-m", "--do-not-use-emme",
        action="store_true",
        help="Using this flag leaves EMME scenario out of the archive, not requiring EMME.",
    )
    parser.add_argument(
        "--scenario-name",
        type=str,
        required=True,
        help="Name of scenario to archive. Influences result folder name and archive file name.")
    parser.add_argument(
        "--result-data-folder",
        type=str,
        required=True,
        help="Path to project folder where result data is saved to.")
    parser.add_argument(
        "--submodel",
        type=str,
        help="Name of submodel, used for choosing EMME database")
    parser.add_argument(
        "--emme-project-file",
        type=str,
        help="Filepath to .emp EMME-project-file")
    parser.add_argument(
        "--first-scenario-id",
        type=int,
        help="ID of the EMME scenario within EMME project (.emp) to archive.")
    parser.add_argument(
        "--zone-data-file",
        type=str,
        help="Path to folder containing forecast zonedata")
    parser.add_argument(
        "--cost-data-file",
        type=str,
        help="Path to file containing transport cost data")
    parser.set_defaults(
        **{key.lower(): val for key, val in config.items()})
    # valma_travel.py parameters not relevant for archiving are allowed
    args, ignored_args = parser.parse_known_args()

    runtime_params_file = Path(
        args.result_data_folder, args.scenario_name, "runtime_params.json")
    if not runtime_params_file.is_file():
        parser.error(
            f"'{runtime_params_file}' does not exist. "
            + "Run the scenario before archiving it.")
    # Parameters of the model run override dev-config.json,
    # but can still be overridden by command-line arguments
    run_config = utils.config.read_from_file(runtime_params_file)
    parser.set_defaults(
        **{key: run_config[key.upper()] for key in RUN_PARAMETERS})
    args, ignored_args = parser.parse_known_args()

    # Everything is logged, regardless of dev-config.json
    args.log_level = "DEBUG"
    args.log_format = "TEXT"
    log.initialize(args)
    log.info("VALMA_VERSION=" + VALMA_VERSION)
    log.info("GIT_PROVENANCE=" + git_provenance())
    if ignored_args:
        log.warn("Ignored arguments: " + " ".join(ignored_args))
    log.debug(utils.config.dump(vars(args)))

    try:
        main(args)
    except Exception as error:
        log.error("Error occurred while archiving the scenario.", error)
        sys.exit(1)

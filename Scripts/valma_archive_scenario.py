from argparse import ArgumentParser
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import utils.config
import utils.log as log
import parameters.assignment as param
from parameters.version import VALMA_VERSION, git_provenance


def main(args):
    result_data_folder = Path(args.result_data_folder, args.scenario_name)
    log_files = [result_data_folder / name for name in args.log_files]
    runs = {}
    for log_file in log_files:
        run = read_run_params(log_file)
        if run["RUN_NAME"] in runs:
            raise ValueError(
                f"Several log files are from model run {run['RUN_NAME']}.")
        runs[run["RUN_NAME"]] = run
    log.info("Archiving model runs: " + ", ".join(runs))
    input_files = get_input_files(runs)

    archive_path = Path(args.result_data_folder, f"{args.scenario_name}.zip")
    # Temporary folder is in result data folder, so that the finished
    # archive can be moved in place without destroying an existing
    # archive if something fails
    with TemporaryDirectory(dir=args.result_data_folder) as temp_dir:
        files = {**input_files, **{path.name: path for path in log_files}}
        emme_runs = {name: run for name, run in runs.items()
                     if not (args.do_not_use_emme or run["DO_NOT_USE_EMME"])}
        if emme_runs:
            scenario_folder = Path(temp_dir, "emme_scenarios")
            export_emme_scenarios(
                emme_runs, args.emme_project_file, scenario_folder)
            for path in scenario_folder.rglob("*"):
                if path.is_file():
                    files[path.relative_to(temp_dir).as_posix()] = path
        log.info(f"Creating archive {archive_path}")
        temp_archive_path = Path(temp_dir, archive_path.name)
        with ZipFile(temp_archive_path, 'w', ZIP_DEFLATED) as archive:
            for name, path in files.items():
                archive.write(path, name)
        temp_archive_path.replace(archive_path)
    log.info(f"Archive saved to {archive_path}")


def read_run_params(log_file: Path) -> dict:
    """Read parameters of a model run from its log file.

    Parameters
    ----------
    log_file : Path
        Log file of one model run

    Returns
    -------
    dict
        Parameters of model run
    """
    text = log_file.read_text(encoding="utf-8", errors="replace")
    start = text.find(log.RUN_PARAMS_MARKER)
    if start < 0:
        raise ValueError(f"No run parameters in log file '{log_file.name}'.")
    # Log entries continue after the parameters
    params, _ = json.JSONDecoder().raw_decode(
        text, start + len(log.RUN_PARAMS_MARKER))
    return utils.config.create_config(params)


def get_input_files(runs: dict) -> dict:
    """Get zone data and cost data files used in the model runs.

    Parameters
    ----------
    runs : dict
        key : str
            Name of model run
        value : dict
            Parameters of model run

    Returns
    -------
    dict
        key : str
            File name in archive
        value : Path
            Path to file
    """
    files = {}
    for run in runs.values():
        for key in ("ZONE_DATA_FILE", "COST_DATA_FILE"):
            if run[key] is None:
                continue
            path = Path(run[key]).resolve()
            if not path.is_file():
                raise NameError(f"Input file '{path}' does not exist.")
            if files.setdefault(path.name, path) != path:
                raise ValueError(
                    f"Model runs use different files named '{path.name}'.")
    return files


def get_scenario_ids(run: dict) -> list:
    """Get ids of the EMME scenarios used in the model run."""
    first_id = run["FIRST_SCENARIO_ID"]
    if not run["SEPARATE_EMME_SCENARIOS"]:
        return [first_id]
    time_periods = (["vrk"] if run["LONG_DIST_DEMAND_FORECAST"] == "calc"
                    else param.time_periods)
    # First scenario is followed by day scenario and one scenario
    # per time period, see EmmeAssignmentModel.prepare_network()
    return list(range(first_id, first_id + len(time_periods) + 2))


def export_emme_scenarios(runs: dict,
                          emme_project_file: str,
                          export_folder: Path):
    """Export the scenarios of all model runs from EMME databases.

    Parameters
    ----------
    runs : dict
        key : str
            Name of model run
        value : dict
            Parameters of model run
    emme_project_file : str
        Path to EMME project (.emp) file, overriding the one used in runs,
        or None
    export_folder : Path
        Folder where scenarios are exported to sub-folders
        `<run name>/<scenario title>`
    """
    projects = {}

    def open_database(run):
        path = Path(emme_project_file or run["EMME_PROJECT_FILE"])
        if path not in projects:
            if not path.is_file():
                raise NameError(
                    ".emp project file not found in given '{}' location.".format(
                        path))
            log.info("Initializing Emme...")
            from assignment.emme_bindings.emme_project import EmmeProject
            ep = EmmeProject(path)
            default_db = ep.emme_desktop.data_explorer().active_database()
            ep.start()
            projects[path] = ep, default_db
        ep, default_db = projects[path]
        # Same database is chosen as in the model run
        default_db.open()
        ep.try_open_db(run["SUBMODEL"])
        return ep.modeller

    planned_exports = {}
    found_scenarios = set()
    # All scenarios are checked before the time-consuming export
    for run_name, run in runs.items():
        emmebank = open_database(run).emmebank
        for scenario_id in get_scenario_ids(run):
            scenario = emmebank.scenario(scenario_id)
            if scenario is None:
                raise ValueError(
                    f"EMME database of run {run_name} "
                    + f"has no scenario {scenario_id}")
            # Several runs can use the same scenario
            if (emmebank.path, scenario_id) in found_scenarios:
                continue
            found_scenarios.add((emmebank.path, scenario_id))
            title = scenario.title
            # Windows would silently drop a trailing dot or space
            if (not title or title.endswith((".", " "))
                    or re.search(r'[<>:"/\\|?*\x00-\x1f]', title)):
                raise ValueError(
                    f"Title '{title}' of EMME scenario {scenario_id} "
                    + "cannot be used as folder name.")
            scenario_folder = export_folder / run_name / title
            if scenario_folder in planned_exports:
                raise ValueError(
                    f"Title '{title}' of EMME scenario {scenario_id} "
                    + "is used by another scenario.")
            planned_exports[scenario_folder] = run, scenario_id
    for scenario_folder, (run, scenario_id) in planned_exports.items():
        modeller = open_database(run)
        export_scenario = modeller.tool(
            "inro.emme.data.scenario.export_scenario")
        scenario_folder.mkdir(parents=True)
        export_scenario(
            export_path=str(scenario_folder),
            scenario=modeller.emmebank.scenario(scenario_id))
        log.info(f"EMME scenario {scenario_id} exported")


if __name__ == "__main__":
    parser = ArgumentParser(epilog="VALMA project archiving script.")
    parser.add_argument(
        "--version",
        action="version",
        version="VALMA " + VALMA_VERSION)
    parser.add_argument(
        "-m", "--do-not-use-emme",
        action="store_true",
        help="Using this flag leaves EMME scenarios out of the archive, not requiring EMME.",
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
        "--log-numbers",
        type=int,
        nargs="+",
        required=True,
        help="Logs of the model runs to archive, one for each run. 0 is the latest log.")
    parser.add_argument(
        "--emme-project-file",
        type=str,
        help="Filepath to .emp EMME-project-file, if moved after model runs")
    # valma_travel.py parameters not relevant for archiving are allowed
    args, ignored_args = parser.parse_known_args()

    # Checked before logging, which would create the scenario folder
    scenario_folder = Path(args.result_data_folder, args.scenario_name)
    args.log_files = [f"{args.scenario_name}.log" + (f".{n}" if n else "")
                      for n in args.log_numbers]
    for name in args.log_files:
        path = scenario_folder / name
        if not path.is_file():
            parser.error(f"No log file '{name}' in '{scenario_folder}'.")

    # Everything is logged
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

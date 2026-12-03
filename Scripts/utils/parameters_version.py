"""Parameter overrides from an alternative parameters version.

A parameters version is a folder ``parameters/<parameters_version>/``
(e.g. ``weekday_autumn``) that overrides a subset of the basic model
parameters:

- ``<purpose>.json`` files are recursively merged onto the
  corresponding ``parameters/demand/<purpose>.json`` file.
  Only keys in `PURPOSE_OVERRIDE_KEYS` may be given.
- An optional ``time_periods.json`` file is recursively merged (in place)
  onto ``parameters.assignment.volume_factors`` and
  ``parameters.departure_time.demand_share`` / ``backup_demand_share``.
  Only keys in `TIME_PERIOD_OVERRIDE_KEYS` may be given.

Anything not given in the parameters version folder is kept from the
basic version.
"""
import json
from pathlib import Path
from typing import Any, Dict, Optional

import utils.log as log


PARAMETERS_PATH = Path(__file__).parents[1] / "parameters"
BASE_DEMAND_FOLDER = "demand"
TIME_PERIODS_FILE = "time_periods.json"

# Keys in purpose specification files that a parameters version may override
PURPOSE_OVERRIDE_KEYS = frozenset({
    "generation",
    "tour_generation",
    "sec_dest_rate",
    "impedance_share",
    "demand_share",
})
# Top-level keys in time_periods.json that a parameters version may override
TIME_PERIOD_OVERRIDE_KEYS = frozenset({
    "volume_factors",
    "demand_share",
    "backup_demand_share",
})


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return new dict where `override` is recursively merged onto `base`.

    Nested dicts are merged key by key, all other values
    (numbers, lists, ...) are replaced. `base` is not modified.
    """
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def deep_update(target: Dict[str, Any], override: Dict[str, Any]):
    """Recursively merge `override` onto `target` in place.

    Same rules as `deep_merge`, but nested dicts in `target` keep
    their identity, so references to them elsewhere stay valid.
    """
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], val)
        else:
            target[key] = val


def parameters_version_path(parameters_version: Optional[str],
                parameters_path: Path = PARAMETERS_PATH) -> Optional[Path]:
    """Return path to parameters version folder.

    Returns None if no parameters version is set.

    Raises
    ------
    ValueError
        If parameters version folder does not exist
    """
    if not parameters_version:
        return None
    path = Path(parameters_path) / parameters_version
    if parameters_version == BASE_DEMAND_FOLDER or not path.is_dir():
        msg = f"Parameters version folder '{path}' not found."
        log.error(msg)
        raise ValueError(msg)
    return path


def _check_keys(file: Path, data: Dict[str, Any], allowed: frozenset):
    disallowed = set(data) - allowed
    if disallowed:
        msg = (f"Parameters version file {file} contains parameters "
               + f"that cannot be overridden: {sorted(disallowed)}. "
               + f"Allowed: {sorted(allowed)}.")
        log.error(msg)
        raise ValueError(msg)


def load_purpose_overrides(parameters_version: Optional[str],
                           parameters_path: Path = PARAMETERS_PATH
                           ) -> Dict[str, Dict[str, Any]]:
    """Read version-specific purpose parameter overrides.

    Parameters
    ----------
    parameters_version : str or None
        Parameters version name (folder name under `parameters_path`)
    parameters_path : Path (optional)
        Folder containing `demand` and parameters version folders

    Returns
    -------
    dict
        key : str
            File name (e.g. "hb_work.json")
        value : dict
            Parameters to be merged onto basic purpose specification
    """
    path = parameters_version_path(parameters_version, parameters_path)
    if path is None:
        return {}
    base_files = {f.name for f
                  in (Path(parameters_path) / BASE_DEMAND_FOLDER).glob("*.json")}
    overrides = {}
    for file in sorted(path.glob("*.json")):
        if file.name == TIME_PERIODS_FILE:
            continue
        if file.name not in base_files:
            msg = (f"Parameters version file {file} does not match "
                   + "any file in "
                   + f"'{BASE_DEMAND_FOLDER}' parameter folder.")
            log.error(msg)
            raise ValueError(msg)
        data = json.loads(file.read_text("utf-8"))
        _check_keys(file, data, PURPOSE_OVERRIDE_KEYS)
        overrides[file.name] = data
    log.info(f"Using parameters version: {parameters_version} "
             + "(purpose overrides: "
             + f"{', '.join(Path(f).stem for f in overrides) or 'none'})")
    return overrides


def apply_time_period_overrides(parameters_version: Optional[str],
                                parameters_path: Path = PARAMETERS_PATH):
    """Override time-period parameters in parameter modules in place.

    Reads `time_periods.json` from parameters version folder (if it
    exists) and merges it onto `parameters.assignment.volume_factors` and
    `parameters.departure_time.demand_share` / `backup_demand_share`.
    Must be called before assignment and demand models are initialized.
    """
    path = parameters_version_path(parameters_version, parameters_path)
    if path is None:
        return
    file = path / TIME_PERIODS_FILE
    if not file.is_file():
        return
    data = json.loads(file.read_text("utf-8"))
    _check_keys(file, data, TIME_PERIOD_OVERRIDE_KEYS)
    import parameters.assignment as assignment_param
    import parameters.departure_time as departure_time_param
    targets = {
        "volume_factors": assignment_param.volume_factors,
        "demand_share": departure_time_param.demand_share,
        "backup_demand_share": departure_time_param.backup_demand_share,
    }
    for key, override in data.items():
        deep_update(targets[key], override)
        log.info(f"Parameters version {parameters_version}: "
                 + f"overriding {key} for {', '.join(override)}")

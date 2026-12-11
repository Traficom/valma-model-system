"""``valma pipeline``: extract, dem, traffic, connect, matrix, overlay and assign, each only when needed.

Each step is run exactly as its own command would be, with the same settings
files, and is skipped when nothing it depends on has changed since it last
succeeded. What it depends on is recorded, after each success, in
``<output_dir>/pipeline_<mode>.json`` as a signature over:

- its own resolved settings (paths absolute; thread counts and the like left
  out, since they do not change the result) and the package version;
- the size and modification time of every input file from outside the
  pipeline: the OSM extract, the traffic volumes, the zones, the baseline
  matrix, the demand;
- the version of every pipeline file it read -- the mode's link layer and its
  connector layer in the network GeoPackage, the travel-time matrix. A layer's
  version is its own (:func:`~valma_bike_and_walk.cache.layer_stamp`), so the
  other mode's pipeline writing its layers into the same file changes nothing
  here.

The link layer is the subtle one, because three steps write it *in place*:
extract writes it, dem rewrites it, traffic rewrites it again. Its timestamp
alone cannot tell "dem has already run" from "the input dem saw has changed",
so each writer's version of the file is recorded, and a step reading it is
compared with the version the writer before it left. A rerun with nothing
changed then runs nothing, however many steps rewrote the file.

A link layer edited by hand after the pipeline wrote it -- a speed override
typed in QGIS -- is a new input for the steps that read it *after* its last
writer (connect, matrix and assign), so they run again. The steps before are not rerun:
extract would overwrite the edit.

A step also runs when one of its outputs is missing, and every step after one
that ran sees its new output and runs too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from valma_bike_and_walk.cache import file_stamp, layer_stamp
from valma_bike_and_walk.links import connectors_layer, links_layer

logger = logging.getLogger(__name__)

#: In the order they run.
STEPS = ("extract", "dem", "traffic", "connect", "matrix", "overlay", "assign")

#: Settings that change how fast a step runs or how it reports, not its result.
_NOT_SIGNED = frozenset(
    {
        # A credential: changes nothing in the result, and must not be
        # written into pipeline_<mode>.json.
        "api_key",
        "workers",
        "dem_workers",
        "chunk_size",
        "verbose",
        "force_reload",
        "config",
        "show_config",
        "command",
        "func",
        "config_files",
    }
)

STATE_VERSION = 2  # 2: link layers stamped by themselves, not the whole file


@dataclass(frozen=True)
class PipelineFile:
    """A file the pipeline writes and reads back, or one layer of a GeoPackage."""

    path: Path
    layer: str | None = None

    def stamp(self) -> dict[str, Any] | None:
        """Its version as it is now, or None while it does not exist."""
        if self.layer is not None:
            return layer_stamp(self.path, self.layer)
        return _stamp(self.path)

    def exists(self) -> bool:
        return self.stamp() is not None

    def __str__(self) -> str:
        if self.layer is None:
            return self.path.name
        return f"{self.path.name}, layer {self.layer}"


@dataclass
class Step:
    name: str
    #: The command line it runs with, after the settings files.
    argv: list[str]
    args: argparse.Namespace
    #: Pipeline files it reads, by name ("links", "connectors").
    reads: list[str] = field(default_factory=list)
    #: Pipeline files it writes, by name.
    writes: list[str] = field(default_factory=list)
    #: Input files from outside the pipeline.
    external: list[Path] = field(default_factory=list)
    #: Results that must exist for the step to count as done.
    outputs: list[Path] = field(default_factory=list)


@dataclass
class Plan:
    steps: list[Step]
    files: dict[str, PipelineFile]
    state_path: Path
    skipped: dict[str, str]


def settings_of(args: argparse.Namespace) -> dict[str, Any]:
    """A step's settings as plain JSON values, without the ones that only affect speed."""
    out: dict[str, Any] = {}
    for key, value in sorted(vars(args).items()):
        if key in _NOT_SIGNED or key.startswith("_") or callable(value):
            continue
        out[key] = _plain(value)
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def build_plan(
    resolve: Callable[[list[str]], argparse.Namespace | None],
    skip: set[str] = frozenset(),
) -> Plan:
    """
    Resolve every step's settings and wire their files together.

    ``resolve(argv)`` returns a command's arguments as the settings files and
    ``argv`` make them, or None when the command cannot run as configured.
    """
    matrix = resolve(["matrix"])
    if matrix is None:
        raise ValueError("valma matrix cannot run with these settings; see the error above.")
    links = Path(matrix.links).resolve()
    mode = matrix.mode
    travel_times = (Path(matrix.output_dir) / f"travel_times_{mode}.npz").resolve()
    files = {
        "links": PipelineFile(links, links_layer(mode)),
        "connectors": PipelineFile(links, connectors_layer(mode)),
        "travel_times": PipelineFile(travel_times),
    }
    # Every step names the mode itself: dem, traffic and connect would
    # otherwise work on the other mode's layers too.
    for_mode = ["--mode", mode]
    skipped: dict[str, str] = {name: "--skip" for name in STEPS if name in skip}
    steps: list[Step] = []

    def add(name: str, argv: list[str], **kwargs: Any) -> argparse.Namespace | None:
        if name in skip:
            return None
        args = resolve(argv)
        if args is None:
            skipped[name] = "not configured"
            return None
        step = Step(name, argv, args, **kwargs)
        steps.append(step)
        return args

    # --force-reload: given an existing --out, extract reuses it as the user's
    # own layer. When the pipeline runs extract it is because the layer must
    # be rebuilt, so it has to say so.
    extract = add(
        "extract",
        ["extract", "--out", str(links), *for_mode, "--force-reload"],
        writes=["links"],
    )
    if extract is not None:
        if extract.pbf is None:
            raise ValueError("The extract step needs pbf (an OSM extract) in the settings.")
        steps[-1].external = [Path(extract.pbf)]

    add(
        "dem",
        ["dem", "--links", str(links), *for_mode],
        reads=["links"],
        writes=["links"],
    )

    traffic = add(
        "traffic",
        ["traffic", "--links", str(links), *for_mode],
        reads=["links"],
        writes=["links"],
    )
    if traffic is not None:
        steps[-1].external = [Path(traffic.volumes)]

    # Connect always writes its layer -- empty when the network is in one
    # piece -- and matrix and assign route with it whenever it is there.
    add(
        "connect",
        ["connect", "--links", str(links), *for_mode],
        reads=["links"],
        writes=["connectors"],
    )
    routed = add(
        "matrix",
        ["matrix", "--links", str(links)],
        reads=["links", "connectors"],
        writes=["travel_times"],
    )
    if routed is not None:
        steps[-1].external = [
            Path(p)
            for p in (
                getattr(routed, "centroids", None),
                getattr(routed, "zones", None),
                getattr(routed, "weights", None),
            )
            if p is not None
        ]

    # Only with a baseline matrix configured: without one there is nothing to
    # lay the routed times over.
    laid = add(
        "overlay",
        ["overlay", "--model", str(travel_times)],
        reads=["travel_times"],
    )
    if laid is not None:
        steps[-1].external = [Path(laid.baseline)]
        steps[-1].outputs = [Path(laid.out)]

    # Only with demand configured: without it there is nothing to assign.
    assigned = add(
        "assign",
        ["assign", "--links", str(links)],
        reads=["links", "connectors"],
    )
    if assigned is not None:
        steps[-1].external = [
            Path(p)
            for p in (
                getattr(assigned, "centroids", None),
                getattr(assigned, "zones", None),
                getattr(assigned, "demand", None),
                getattr(assigned, "weights", None),
            )
            if p is not None
        ]
        steps[-1].outputs = [Path(assigned.output_dir) / f"link_volumes_{mode}.npz"]

    state_path = Path(matrix.output_dir) / f"pipeline_{mode}.json"
    return Plan(steps, files, state_path, skipped)


def _load_state(path: Path) -> dict[str, Any]:
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": STATE_VERSION, "steps": {}, "files": {}}
    if state.get("version") != STATE_VERSION:
        return {"version": STATE_VERSION, "steps": {}, "files": {}}
    state.setdefault("steps", {})
    state.setdefault("files", {})
    return state


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def _stamp(path: Path) -> dict[str, Any] | None:
    return file_stamp(path) if Path(path).exists() else None


def _what_changed(before: dict[str, Any] | None, now: dict[str, Any]) -> str:
    """Name the settings that differ from the last run, or say it was an input."""
    if before is None:
        return "inputs or settings changed"
    changed = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
    if not changed:
        return "inputs changed"
    shown = ", ".join(f"{k} {before.get(k)!r} -> {now.get(k)!r}" for k in changed[:3])
    more = f" and {len(changed) - 3} more" if len(changed) > 3 else ""
    return f"settings changed: {shown}{more}"


def _signature(step: Step, read_versions: dict[str, Any], version: str) -> str:
    payload = {
        "version": version,
        "settings": settings_of(step.args),
        "external": [_stamp(p) or {"missing": str(p)} for p in step.external],
        "reads": read_versions,
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_pipeline(
    plan: Plan,
    run: Callable[[list[str]], int],
    version: str,
    force: bool = False,
    dry_run: bool = False,
    mark_done: bool = False,
    report: Callable[[str], None] = print,
) -> int:
    """
    Run the steps that need it, in order; returns the first failing exit code, or 0.

    ``mark_done`` records every step as done against the files as they are now,
    running nothing: for outputs made by hand-run commands before the pipeline
    kept track, so its first run does not redo them all.
    """
    state = _load_state(plan.state_path)
    files_state: dict[str, dict[str, Any]] = state["files"]  # name -> {writer: stamp}
    names = [s.name for s in plan.steps]
    order = {name: i for i, name in enumerate(STEPS)}

    def writers(file: str) -> list[str]:
        return [s.name for s in plan.steps if file in s.writes]

    # A file changed since its last writer left it was edited by hand: adopt
    # the edit as that writer's version, so whoever reads it after re-runs.
    for file, tracked in plan.files.items():
        recorded = files_state.get(file, {})
        last = [w for w in writers(file) if w in recorded]
        current = tracked.stamp()
        if not last or current is None:
            continue
        if current != recorded[last[-1]]:
            report(f"  {file}: {tracked} changed since {last[-1]} wrote it; "
                   "steps reading it after that will run")
            recorded[last[-1]] = current

    for name, why in plan.skipped.items():
        report(f"  {name}: skipped ({why})")

    rewritten: dict[str, str] = {}  # file -> step that wrote it in this run
    for step in plan.steps:
        read_versions: dict[str, Any] = {}
        for file in step.reads:
            before = [w for w in writers(file) if order[w] < order[step.name]]
            recorded = files_state.get(file, {})
            if before:
                read_versions[file] = recorded.get(before[-1])
            else:
                # Nothing in this pipeline writes it before this step: an input.
                read_versions[file] = plan.files[file].stamp()
        signature = _signature(step, read_versions, version)
        previous = state["steps"].get(step.name, {})

        reason = None
        if force:
            reason = "--force"
        elif not previous:
            reason = "never run"
        else:
            for file in step.reads:
                if file in rewritten:
                    reason = f"{file} rewritten by {rewritten[file]}"
                    break
            missing = [Path(p).name for p in step.outputs if not Path(p).exists()]
            # A file the step recorded producing is missing.
            missing += [
                str(plan.files[f])
                for f in step.writes
                if not plan.files[f].exists()
                and files_state.get(f, {}).get(step.name) is not None
            ]
            if reason is None and missing:
                reason = f"{missing[0]} missing"
            if reason is None and previous.get("signature") != signature:
                reason = _what_changed(previous.get("settings"), settings_of(step.args))

        if mark_done:
            # As a run would leave it: the files as they are now are this
            # step's output, and what it read is what the step before recorded.
            for file in step.writes:
                stamp = plan.files[file].stamp()
                if stamp is not None:
                    files_state.setdefault(file, {})[step.name] = stamp
            state["steps"][step.name] = {"signature": signature, "settings": settings_of(step.args)}
            report(f"  {step.name}: marked done")
            continue
        if reason is None:
            report(f"  {step.name}: up to date")
            continue
        if dry_run:
            report(f"  {step.name}: would run ({reason})")
            for file in step.writes:
                rewritten[file] = step.name
            continue

        report(f"  {step.name}: running ({reason})")
        argv = list(step.argv)
        inputs_before = [_stamp(p) for p in step.external]
        code = run(argv)
        if code != 0:
            report(f"  {step.name}: failed (exit code {code}); stopping")
            return code
        for file in step.writes:
            files_state.setdefault(file, {})[step.name] = plan.files[file].stamp()
            rewritten[file] = step.name
        # Signed with what it read before it ran, so an edit saved meanwhile
        # still shows up next time -- unless the step wrote one of its own
        # inputs (traffic building or rebuilding its volumes from assignment
        # results): then as written, or the next run would see the change and
        # run the step again, and with rebuild_volumes set, again every time.
        if [_stamp(p) for p in step.external] != inputs_before:
            signature = _signature(step, read_versions, version)
        state["steps"][step.name] = {"signature": signature, "settings": settings_of(step.args)}
        _save_state(plan.state_path, state)

    if not dry_run:
        _save_state(plan.state_path, state)
    if mark_done:
        report(f"Recorded the current files as up to date in {plan.state_path}.")
        return 0
    done = ", ".join(names) if names else "nothing"
    report(f"Pipeline {'checked' if dry_run else 'done'}: {done}.")
    return 0

"""OD matrix estimation (ODME) of the combined demand, by mode group.

Calibrates the mode shares of all trips (short- and long-distance together)
at municipality level with the EMME demand adjustment tools:

- car:      inro.emme.demand_adjust.multiclass_demand_adjust
            (classes icev, bev, phev, fitted together to vehicle counts;
            vans held fixed)
- transit:  inro.emme.demand_adjust.transit_demand_adjust
            (class transit: local and long-distance transit, all modes)
- airplane: inro.emme.demand_adjust.transit_demand_adjust
            (class airplane)

Procedure
---------
1. Prior demand: the demand of a combined model run, i.e.
   ``valma_travel.py --long-dist-demand-forecast <Valma demand folder>``,
   which adds the long-distance demand to the short-distance demand and
   saves it by time period (``demand_matrices/<submodel>/demand_<tp>.omx``).
   Whole-day matrices are built as sum(period demand / volume factor), the
   same expansion the model uses for 24h volumes.
2. Network: one whole-day period ("vrk") with all transit modes. Cars are
   assigned all-or-nothing with the combined run's congested link times,
   averaged over the day (``#car_time_vrk``, weighted by the periods' shares
   of daily car traffic).
3. Counts. The counts file is tied to network elements. Car counts become
   link counts: one global screen line per counted link, so the sum of the
   car classes is fitted to the count minus the background. Modelled van
   volumes are added to the car background (if VANS_IN_CAR_COUNTS). Line and
   stop counts become segment boarding counts, spread over the counted
   segments in proportion to the prior model boardings.
4. Car ODME: all car classes in one multiclass demand adjustment.
5. Transit and airplane ODME: one demand matrix at a time, each fitted to
   the counts minus the boardings of the other transit classes (and minus
   the ``background`` column).
6. Final assignment of the adjusted demand (results stay in the EMME
   scenario), and reports:
   - prior and adjusted whole-day matrices (``prior_demand_vrk.omx``,
     ``odme_demand_vrk.omx``), and the adjusted period matrices
     (``odme_demand_<tp>.omx``: period demand * adjusted/prior),
   - count fit before and after (``odme_counts.csv``, ``odme_fit.csv``),
   - EMME tool reports by iteration (``odme_iterations.csv``,
     ``odme_tool_reports.json``),
   - trip ends and mode shares by municipality (``odme_municipality.csv``),
   - adjusted/prior ratios by municipality pair (``odme_municipality_pairs.csv``)
     and a proposed municipality calibration file
     (``municipality_calibration_odme.txt``): the current constants plus
     ``damping * ln(adjusted / prior)`` for each pair and mode. The
     constants enter the destination choice of every mode in both the
     short- and long-distance models: use the file as the municipality
     calibration file of both the Valma long-distance run and the combined
     run in the next round, then repeat until the ratios are close to 1.

ODME absorbs every error into demand. Check the network, the assignment
and the counts first, and look at how much the matrices change.

Counts file (CSV, from odme_counts.py)
--------------------------------------
One row per count, whole-day (vrk) values. Columns:

    mode_group : car | transit | airplane
    type       : link (car), line or stop (transit, airplane)
    i_node     : link start node, or the stop node for type=stop
    j_node     : link end node (type=link only)
    line       : EMME transit line id (type=line only)
    modes      : EMME transit modes counted at the stop, e.g. "l" or "jr"
                 (type=stop only)
    agency     : optional (type=stop only); count only lines whose
                 #agency_name is this operator, e.g. "OnniBus". Empty = all.
    count      : observed vehicles/day (car) or boardings/day (transit)
    background : optional; part of the count that the model does not cover
                 (e.g. foreign transfer passengers at airports). Empty = 0.
    weight     : optional; confidence weight of the count (>= 0). Empty = 1.
    holdout    : optional; 1 = only report this count, do not fit to it.
    label      : optional free text (LAM station id, operator, airport, ...)

A fitted count must not share a link or segment with another fitted count
(a held-back count may). The EMME tools need at least 3 fitted counts for
each class they adjust; a group or class with fewer is skipped with a
warning.

Usage
-----
Set the variables in the SETTINGS section below, then run
    python valma_odme.py
"""
from __future__ import annotations

# =========================================================================
# SETTINGS: edit these before running
# =========================================================================

# EMME
EMME_PROJECT_FILE = r""            # .emp file
SUBMODEL = "koko_suomi"            # submodel of the combined run
FIRST_SCENARIO_ID = 1
FIRST_MATRIX_ID = 100

# Model inputs of the combined run
BASE_DATA_FOLDER = r""
ZONE_DATA_FILE = r""
COST_DATA_FILE = r""
MODE_DEST_CALIBRATION_FILE = None  # path, or None
MUNICIPALITY_CALIBRATION_FILE = None  # path used in the combined run, or None

# Results folder of the combined run (<result-data-folder>/<scenario-name>),
# which holds demand_matrices/<SUBMODEL>/demand_<tp>.omx and
# aggregated_results/<SUBMODEL>/netfield_links_<SUBMODEL>.txt
COMBINED_RUN_FOLDER = r""

# Output: results go to RESULT_DATA_FOLDER/SCENARIO_NAME/odme
RESULT_DATA_FOLDER = r""
SCENARIO_NAME = "odme"
SAVE_MATRICES = False              # keep the EMME matrices after the run
LOG_LEVEL = "INFO"                 # DEBUG, INFO, WARNING or ERROR
LOG_FORMAT = "TEXT"                # TEXT or JSON

# ODME
COUNTS_FILE = r"counts_vrk.csv"    # from odme_counts.py
GROUPS_TO_ADJUST = ["car", "transit", "airplane"]
ITERATIONS = 5                     # gradient steps per EMME tool run
# Weights of the objective terms: flow, demand, origins, destinations.
# Demand > 0 keeps the matrix closer to the prior; origins/destinations > 0
# keep each class's prior trip ends. Flow 0.0001-10, the others 0-10.
COEFFICIENTS = (1, 0, 0, 0)
LOG_WORKSHEETS = False             # EMME scatterplot worksheets to logbook
# LAM light-vehicle counts include vans: modelled van volumes are held fixed
# as background of the car counts
VANS_IN_CAR_COUNTS = True

# Municipality calibration proposal
CAR_OCCUPANCY = 1.0                # persons per car, for mode shares only
CALIBRATION_MIN_TRIPS = 10.0       # least prior trips/day for a pair
CALIBRATION_DAMPING = 1.0          # change = damping * ln(adjusted / prior)
CALIBRATION_MAX_DELTA = 1.0        # largest absolute change in one round
# Demand model modes that get the car group's constant changes
CAR_CALIBRATION_MODES = ["car_driver", "car_passenger"]

# =========================================================================

import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy
import pandas

import utils.log as log
import parameters.assignment as param
from assignment.datatypes.emme_matrix import EmmeMatrix
from datahandling.matrixdata import MatrixData
from travel_iteration import ModelSystem, DEMAND_MATRIX_FOLDER
if TYPE_CHECKING:
    from assignment.assignment_period import AssignmentPeriod


ODME_FOLDER = "odme"
TIME_PERIOD = "vrk"
# Time periods of the combined run, expanded to the whole day
PERIODS = ("aht", "pt", "iht", "it")
# Classes read from the combined run (vans only as fixed car background)
PRIOR_CLASSES = param.car_classes + ("van",) + param.simple_transit_classes
CAR_TIME_FOLDER = "car_times"
CAR_TOOL = "inro.emme.demand_adjust.multiclass_demand_adjust"
TRANSIT_TOOL = "inro.emme.demand_adjust.transit_demand_adjust"
LINK_SCREEN_ATTR = "@odme_sli"
SEG_COUNT_ATTR = "@odme_cnt_s"
SEG_WEIGHT_ATTR = "@odme_wgt_s"
GROUPS = ("car", "transit", "airplane")
# Demand model modes whose municipality constants each group updates
DEFAULT_CALIBRATION_MODES = {
    "car": ["car_driver", "car_passenger"],
    "transit": ["transit"],
    "airplane": ["airplane"],
}
OUTSIDE = "outside_finland"


def link_count_attr(ass_class: str) -> str:
    return f"@odme_cnt_{ass_class}"


def link_weight_attr(ass_class: str) -> str:
    return f"@odme_wgt_{ass_class}"


def mode_groups(ap: AssignmentPeriod) -> Dict[str, List[str]]:
    """Assignment classes adjusted in each mode group."""
    classes = ap.assignment_modes
    return {
        "car": [c for c in param.car_classes if c in classes],
        "transit": [c for c in ("transit",) if c in classes],
        "airplane": [c for c in ("airplane",) if c in classes],
    }


def read_counts(path: Path) -> pandas.DataFrame:
    counts = pandas.read_csv(
        path, dtype={"line": str, "modes": str, "agency": str})
    missing = {"mode_group", "type", "count"} - set(counts.columns)
    if missing:
        raise ValueError(f"Columns {sorted(missing)} missing from {path}")
    defaults = {"background": 0.0, "weight": 1.0, "holdout": 0, "label": "",
                "i_node": numpy.nan, "j_node": numpy.nan, "line": "",
                "modes": "", "agency": ""}
    for col, val in defaults.items():
        if col not in counts:
            counts[col] = val
    counts = counts.fillna(defaults)
    counts["holdout"] = counts["holdout"].astype(int)
    unknown = set(counts["mode_group"]) - set(GROUPS)
    if unknown:
        raise ValueError(f"Unknown mode groups in counts: {sorted(unknown)}")
    if (counts["count"] < 0).any() or (counts["weight"] < 0).any():
        raise ValueError("Counts and weights must be >= 0")
    return counts


class CountElements:
    """Counts of one mode group, tied to links or transit segments.

    Holds a partial network of links and segments that is only used for
    reading and writing attribute values, never published.
    """

    def __init__(self, scenario, counts: pandas.DataFrame, group: str):
        self.scenario = scenario
        self.group = group
        self.df = counts[counts["mode_group"] == group].reset_index(drop=True)
        self.is_road = group == "car"
        self.domain = "LINK" if self.is_road else "TRANSIT_SEGMENT"
        # TRANSIT_LINE for the #agency_name of stop counts
        self.network = scenario.get_partial_network(
            ["LINK", "TRANSIT_LINE", "TRANSIT_SEGMENT"],
            include_attributes=True)
        self.elements = [self._elements(row) for row in self.df.itertuples()]
        # Fitted counts must not overlap (held-back ones are only reported)
        seen = {}
        for i, elements in enumerate(self.elements):
            if self.df.at[i, "holdout"]:
                continue
            for el in elements:
                if el.id in seen:
                    raise ValueError(
                        f"Counts {self._label(seen[el.id])} and "
                        f"{self._label(i)} share element {el.id}")
                seen[el.id] = i
        self.observed = self.df["count"].to_numpy(float)
        self.background = self.df["background"].to_numpy(float)
        self.fit = self.df["holdout"].to_numpy(int) == 0

    def add_background(self, values: numpy.ndarray, what: str):
        """Add modelled volumes that ODME does not adjust to the background.
        """
        self.background = self.background + values
        log.info(f"ODME {self.group}: {what} added to the background, "
                 f"{values.sum():.0f} in total at the counts")

    def _label(self, i: int) -> str:
        row = self.df.iloc[i]
        return f"#{i} ({row['type']} {row['label']})".strip()

    def _elements(self, row) -> list:
        if self.is_road:
            if row.type != "link":
                raise ValueError(f"Car counts must be of type link: {row}")
            link = self.network.link(int(row.i_node), int(row.j_node))
            if link is None:
                raise ValueError(
                    f"Link {int(row.i_node)}-{int(row.j_node)} not in network "
                    f"({row.label})")
            return [link]
        if row.type == "line":
            line = self.network.transit_line(str(row.line))
            if line is None:
                raise ValueError(f"Transit line {row.line} not in network")
            # The last segment of a line has no boardings
            return [seg for seg in line.segments() if seg.j_node is not None]
        if row.type == "stop":
            modes = set(str(row.modes))
            if not modes:
                raise ValueError(f"Stop count needs modes: {row}")
            agency = str(row.agency).strip().lower()
            segments = [seg for seg in self.network.transit_segments()
                        if seg.i_node.number == int(row.i_node)
                        and seg.j_node is not None
                        and seg.line.mode.id in modes
                        and (not agency
                             or str(seg.line["#agency_name"]).strip().lower()
                             == agency)]
            if not segments:
                raise ValueError(
                    f"No {row.modes} segments"
                    + (f" of {row.agency}" if agency else "")
                    + f" start at node {int(row.i_node)} ({row.label})")
            return segments
        raise ValueError(f"Unknown count type for {self.group}: {row.type}")

    def refresh(self, attrs: Sequence[str]):
        """Load current scenario values of attributes into the network."""
        existing = set(self.network.attributes(self.domain))
        for attr in attrs:
            if attr not in existing:
                # Created in the scenario after the network was loaded
                self.network.create_attribute(self.domain, attr)
        values = self.scenario.get_attribute_values(self.domain, list(attrs))
        self.network.set_attribute_values(self.domain, list(attrs), values)

    def store(self, attrs: Sequence[str]):
        """Write network values of attributes to the scenario."""
        values = self.network.get_attribute_values(self.domain, list(attrs))
        self.scenario.set_attribute_values(self.domain, list(attrs), values)

    def element_values(self, attr: str) -> List[numpy.ndarray]:
        """Values of an attribute on the elements of each count."""
        return [numpy.array([el[attr] for el in elements], dtype=float)
                for elements in self.elements]

    def all_elements(self):
        return (self.network.links() if self.is_road
                else self.network.transit_segments())


class TransitBoardings:
    """Segment boardings by transit class, for one mode group's counts."""

    def __init__(self, ap: AssignmentPeriod, counts: CountElements):
        self.ap = ap
        self.counts = counts
        self.classes = [c for c in param.transit_classes
                        if c in ap.assignment_modes]
        self.by_class: Dict[str, List[numpy.ndarray]] = {}

    def assign(self, ass_class: str):
        """Assign one class alone and store its boardings at the counts."""
        ap = self.ap
        mode = ap.assignment_modes[ass_class]
        # Mixed modes keep parking costs on links, set per class
        mode._set_link_parking_costs()
        ap.emme_project.transit_assignment(
            specification=mode.transit_spec, scenario=ap.emme_scenario,
            add_volumes=False, save_strategies=True, class_name=ass_class)
        self.counts.refresh(["transit_boardings"])
        self.by_class[ass_class] = self.counts.element_values(
            "transit_boardings")

    def assign_all(self):
        for ass_class in self.classes:
            self.assign(ass_class)

    def total(self, exclude: Optional[str] = None) -> List[numpy.ndarray]:
        """Boardings at the counted segments summed over classes."""
        n = len(self.counts.elements)
        return [sum(self.by_class[c][i] for c in self.classes if c != exclude)
                for i in range(n)]


def count_totals(per_element: List[numpy.ndarray]) -> numpy.ndarray:
    return numpy.array([v.sum() for v in per_element])


def segment_shares(prior_boardings: List[numpy.ndarray]
                   ) -> List[numpy.ndarray]:
    """Split of each count over its segments, by prior model boardings."""
    shares = []
    for b in prior_boardings:
        total = b.sum()
        shares.append(b / total if total > 0 else numpy.full(len(b), 1/len(b)))
    return shares


class OdmeRunner:
    """Run the EMME demand adjustment tools for the Valma whole-day period."""

    def __init__(self, ap: AssignmentPeriod, args):
        self.ap = ap
        self.ep = ap.emme_project
        self.scenario = ap.emme_scenario
        self.args = args
        self.coefficients = [float(c) for c in args.coefficients.split(",")]
        self.car_tool = self.ep.modeller.tool(CAR_TOOL)
        self.transit_tool = self.ep.modeller.tool(TRANSIT_TOOL)
        self.reports: Dict[str, dict] = {}
        self._temp_matrices: List[str] = []

    # Helpers ------------------------------------------------------------

    def _new_full_matrix(self, name: str) -> EmmeMatrix:
        mtx = EmmeMatrix(name, name, self.ep, self.scenario.id,
                         default_value=0)
        mtx.init()
        self._temp_matrices.append(mtx.id)
        return mtx

    def _new_vector(self, kind: str, name: str,
                    data: Optional[numpy.ndarray] = None) -> str:
        """Create an origin (mo) or destination (md) matrix."""
        emmebank = self.ep.modeller.emmebank
        mtx_id = emmebank.available_matrix_identifier(kind)
        mtx = emmebank.create_matrix(mtx_id, default_value=0)
        mtx.name = name[:20]
        if data is not None:
            mtx.set_numpy_data(data.astype("float32"),
                               scenario_id=self.scenario.id)
        self._temp_matrices.append(mtx_id)
        return mtx_id

    def release(self):
        emmebank = self.ep.modeller.emmebank
        for mtx_id in self._temp_matrices:
            if emmebank.matrix(mtx_id) is not None:
                emmebank.delete_matrix(mtx_id)
        self._temp_matrices.clear()

    def _with_demand(self, classes: Sequence[str], group: str) -> List[str]:
        """Classes with demand; the tools refuse an empty prior matrix."""
        kept = [c for c in classes if self.ap.get_matrix(c).sum() > 0]
        empty = [c for c in classes if c not in kept]
        if empty:
            log.warn(f"ODME {group}: no demand in {empty}, not adjusted")
        return kept

    def _trip_end_matrices(self, name: str, prior: numpy.ndarray) -> dict:
        """Trip-end totals (prior row/column sums) for coefficients 3 and 4."""
        _, _, c_orig, c_dest = self.coefficients
        out = {}
        if c_orig > 0:
            out["origin"] = (
                self._new_vector("ORIGIN", f"odme_tot_o_{name}",
                                 prior.sum(axis=1)),
                self._new_vector("ORIGIN", f"odme_adj_o_{name}"))
        if c_dest > 0:
            out["destination"] = (
                self._new_vector("DESTINATION", f"odme_tot_d_{name}",
                                 prior.sum(axis=0)),
                self._new_vector("DESTINATION", f"odme_adj_d_{name}"))
        return out

    def assign_cars(self, counts: CountElements,
                    classes: Sequence[str] = param.car_classes
                    ) -> numpy.ndarray:
        """Assign current car and van demand, return the volumes of
        `classes` at the counts."""
        ap = self.ap
        ap._assign_cars(ap.stopping_criteria["coarse"])
        return self.volumes_at(counts, classes)

    def volumes_at(self, counts: CountElements,
                   classes: Sequence[str]) -> numpy.ndarray:
        """Volumes of the last car assignment at the counts."""
        ap = self.ap
        attrs = [ap.assignment_modes[c].temp_volume_attr
                 for c in classes if c in ap.assignment_modes]
        if not attrs:
            return numpy.zeros(len(counts.elements))
        counts.refresh(attrs)
        return sum(count_totals(counts.element_values(a)) for a in attrs)

    # Car ----------------------------------------------------------------

    def run_car(self, counts: CountElements, classes: Sequence[str],
                prior_volumes: numpy.ndarray) -> Dict[str, numpy.ndarray]:
        """Adjust car classes together to the link counts."""
        ap, args = self.ap, self.args
        classes = self._with_demand(classes, "car")
        if not classes:
            return {}
        net_counts = counts.observed - counts.background
        use = counts.fit & (net_counts > 0)
        if (counts.fit & ~use).any():
            log.warn(f"ODME car: {(counts.fit & ~use).sum()} counts have "
                     "background >= count and are not fitted")
        # Demand adjustment scales existing flows: a count on a link that
        # no route uses cannot be fitted (check the network instead)
        no_flow = use & (prior_volumes <= 0)
        if no_flow.any():
            labels = counts.df.loc[no_flow, "label"].astype(str).tolist()
            log.warn(f"ODME car: {no_flow.sum()} counted links have no model "
                     f"flow and are not fitted: {labels}")
            use &= ~no_flow
        if use.sum() < 3:
            log.warn(f"ODME car: only {use.sum()} usable counts, at least "
                     "3 needed. Car demand not adjusted.")
            return {}
        cnt_attrs = [link_count_attr(c) for c in classes]
        wgt_attrs = [link_weight_attr(c) for c in classes]
        for attr in [LINK_SCREEN_ATTR] + cnt_attrs + wgt_attrs:
            self.ep.create_extra_attribute(
                "LINK", attr, "ODME", overwrite=True, scenario=self.scenario)
        counts.refresh([LINK_SCREEN_ATTR] + cnt_attrs + wgt_attrs)
        for link in counts.all_elements():
            for attr in [LINK_SCREEN_ATTR] + cnt_attrs + wgt_attrs:
                link[attr] = 0.0
        # Every counted link is its own global screen line (index > 0):
        # the sum of the class volumes is fitted to the count
        for i, (link,) in enumerate(counts.elements):
            if use[i]:
                link[LINK_SCREEN_ATTR] = i + 1
                for cnt, wgt in zip(cnt_attrs, wgt_attrs):
                    link[cnt] = net_counts[i]
                    link[wgt] = counts.df.at[i, "weight"]
        counts.store([LINK_SCREEN_ATTR] + cnt_attrs + wgt_attrs)

        c_flow, c_demand, _, _ = self.coefficients
        base_spec = ap._car_spec._spec
        traffic_spec = {
            "type": base_spec["type"],
            "background_traffic": copy.deepcopy(
                base_spec["background_traffic"]),
            # The demand adjustment schema accepts only the processor count
            "performance_settings": {
                "number_of_processors":
                    base_spec["performance_settings"]["number_of_processors"],
            },
            # Stored speeds: all-or-nothing, max_iterations 0
            "stopping_criteria": copy.deepcopy(
                ap.stopping_criteria["coarse"]),
            "classes": [],
        }
        adjust_spec = {"type": "MULTICLASS_DEMAND_ADJUSTMENT", "classes": []}
        adjusted = {}
        for c, cnt, wgt in zip(classes, cnt_attrs, wgt_attrs):
            mode = ap.assignment_modes[c]
            mode.init_matrices()
            adjusted[c] = self._new_full_matrix(f"odme_{c}")
            class_spec = copy.deepcopy(mode.spec)
            class_spec["demand"] = adjusted[c].id
            class_spec["results"] = {"link_volumes": mode.temp_volume_attr}
            class_spec["path_analyses"] = []
            traffic_spec["classes"].append(class_spec)
            adjustment = {
                "coefficient_flow": c_flow,
                "matrices": {
                    "coefficient_demand": c_demand,
                    "original_demand": mode.demand.id,
                    "mask": None,
                },
                "link_counts": {
                    "counts": cnt,
                    "weights": wgt,
                    "screen_index_class": None,
                },
                "turn_counts": None,
            }
            trip_ends = self._trip_end_matrices(c, mode.demand.data)
            if "origin" in trip_ends:
                adjustment["trip_ends_at_origins"] = {
                    "coefficient_origin": self.coefficients[2],
                    "totals_origin": trip_ends["origin"][0],
                    "demand_origin": trip_ends["origin"][1],
                    "mask_origin": None,
                }
            if "destination" in trip_ends:
                adjustment["trip_ends_at_destinations"] = {
                    "coefficient_destination": self.coefficients[3],
                    "totals_destination": trip_ends["destination"][0],
                    "demand_destination": trip_ends["destination"][1],
                    "mask_destination": None,
                }
            adjust_spec["classes"].append({
                "mode": class_spec["mode"],
                "demand": adjusted[c].id,
                "adjustment": adjustment,
            })
        log.info(f"ODME car: classes {list(classes)}, {use.sum()} counts, "
                 f"{args.iterations} iterations")
        self.reports["car"] = self.car_tool(
            traffic_assignment_spec=traffic_spec,
            demand_adjustment_spec=adjust_spec,
            screen_index_global=LINK_SCREEN_ATTR,
            adjust_iter=args.iterations,
            log_worksheets=args.log_worksheets,
            scenario=self.scenario)
        return {c: mtx.data.astype(float) for c, mtx in adjusted.items()}

    # Transit and airplane -----------------------------------------------

    def run_transit(self, counts: CountElements, classes: Sequence[str],
                    boardings: TransitBoardings,
                    shares: List[numpy.ndarray]
                    ) -> Dict[str, numpy.ndarray]:
        """Adjust the classes of a transit group in turn to boardings."""
        ap, args = self.ap, self.args
        group = counts.group
        classes = self._with_demand(classes, group)
        for attr in (SEG_COUNT_ATTR, SEG_WEIGHT_ATTR):
            self.ep.create_extra_attribute(
                "TRANSIT_SEGMENT", attr, "ODME", overwrite=True,
                scenario=self.scenario)
        counts.refresh([SEG_COUNT_ATTR, SEG_WEIGHT_ATTR])
        result = {}
        for c in classes:
            others = boardings.total(exclude=c)
            for seg in counts.all_elements():
                seg[SEG_COUNT_ATTR] = 0.0
                seg[SEG_WEIGHT_ATTR] = 0.0
            n_counts = 0
            for i, segments in enumerate(counts.elements):
                if not counts.fit[i]:
                    continue
                observed = shares[i] * counts.observed[i]
                background = shares[i] * counts.background[i]
                net = observed - background - others[i]
                for seg, value in zip(segments, net):
                    # A segment without a positive net count gives no
                    # information on this class: the other classes and the
                    # background already explain the count
                    if value > 0:
                        seg[SEG_COUNT_ATTR] = value
                        seg[SEG_WEIGHT_ATTR] = counts.df.at[i, "weight"]
                        n_counts += 1
            if n_counts < 3:
                log.warn(f"ODME {group}: only {n_counts} segments with a "
                         f"positive count for class {c}, at least 3 needed. "
                         f"Class {c} not adjusted.")
                continue
            counts.store([SEG_COUNT_ATTR, SEG_WEIGHT_ATTR])
            mode = ap.assignment_modes[c]
            mode._set_link_parking_costs()
            adjusted = self._new_full_matrix(f"odme_{c}")
            spec = copy.deepcopy(mode.transit_spec)
            spec["demand"] = adjusted.id
            kwargs = {}
            trip_ends = self._trip_end_matrices(c, mode.demand.data)
            if "origin" in trip_ends:
                kwargs["totals_by_origin"] = trip_ends["origin"][0]
                kwargs["adj_dem_by_origin"] = trip_ends["origin"][1]
            if "destination" in trip_ends:
                kwargs["totals_by_dest"] = trip_ends["destination"][0]
                kwargs["adj_dem_by_dest"] = trip_ends["destination"][1]
            log.info(f"ODME {group}: class {c}, {n_counts} counted segments,"
                     f" {args.iterations} iterations")
            self.reports[f"{group}/{c}"] = self.transit_tool(
                original_demand=mode.demand.id,
                adjusted_demand=adjusted.id,
                transit_assignment_spec=spec,
                seg_counts_boa=SEG_COUNT_ATTR,
                seg_weights_boa=SEG_WEIGHT_ATTR,
                adjust_iter=args.iterations,
                coefficients=args.coefficients,
                log_worksheets=args.log_worksheets,
                scenario=self.scenario,
                **kwargs)
            result[c] = adjusted.data.astype(float)
            # The next class sees this class at its adjusted level
            ap.set_matrix(c, result[c].astype("float32"))
            boardings.assign(c)
        return result


# Reports ----------------------------------------------------------------

def geh(model: numpy.ndarray, observed: numpy.ndarray) -> numpy.ndarray:
    """GEH statistic. Its usual thresholds are for hourly volumes."""
    return numpy.sqrt(2 * (model - observed)**2
                      / numpy.maximum(model + observed, 1e-9))


def fit_stats(model: numpy.ndarray, observed: numpy.ndarray,
              idx: numpy.ndarray) -> dict:
    if not idx.any():
        return {}
    m, c = model[idx], observed[idx]
    return {
        "counts": int(idx.sum()),
        "observed_total": c.sum(),
        "model_total": m.sum(),
        "rmse_pct": 100 * numpy.sqrt(((m - c)**2).mean()) / c.mean(),
        "geh_below_5_pct": 100 * (geh(m, c) < 5).mean(),
        "r2": (numpy.corrcoef(m, c)[0, 1]**2 if idx.sum() > 1 else numpy.nan),
    }


def fit_table(count_reports: List[pandas.DataFrame]) -> pandas.DataFrame:
    rows = []
    for df in count_reports:
        group = df["mode_group"].iat[0]
        observed = df["count"].to_numpy(float)
        for subset, idx in (("fit", df["holdout"].to_numpy() == 0),
                            ("holdout", df["holdout"].to_numpy() != 0)):
            for label in ("prior", "odme"):
                stats = fit_stats(df[f"{label}_model"].to_numpy(float),
                                  observed, idx)
                if stats:
                    rows.append({"mode_group": group, "subset": subset,
                                 "demand": label, **stats})
    return pandas.DataFrame(rows)


def flatten_reports(reports: Dict[str, dict]) -> pandas.DataFrame:
    """One row per adjustment step and tool run."""
    rows = []
    for name, report in reports.items():
        for step, values in report.items():
            if str(step).isdigit() and isinstance(values, dict):
                flat = pandas.json_normalize(values, sep=".").iloc[0]
                rows.append({"run": name, "step": int(step),
                             **flat.to_dict()})
    return pandas.DataFrame(rows)


def municipality_report(prior: Dict[str, Dict[str, numpy.ndarray]],
                        adjusted: Dict[str, Dict[str, numpy.ndarray]],
                        municipality: pandas.Series,
                        car_occupancy: float) -> pandas.DataFrame:
    """Trip ends, ratios and mode shares by municipality and group.

    Trip ends = (origin + destination) / 2. Car demand is in vehicles and
    is turned into persons with `car_occupancy`, for the shares only.
    Shares are within the groups in the reports (car, transit, airplane).
    """
    out = []
    for group in prior:
        occ = car_occupancy if group == "car" else 1.0
        part = {}
        for label, mtxs in (("prior", prior[group]),
                            ("adjusted", adjusted[group])):
            total = sum(mtxs.values())
            ends = pandas.Series(
                (total.sum(axis=0) + total.sum(axis=1)) / 2,
                index=municipality.index)
            part[label] = ends.groupby(municipality).sum()
        part = pandas.DataFrame(part)
        part["group"] = group
        part["ratio"] = part["adjusted"] / part["prior"]
        part["prior_persons"] = part["prior"] * occ
        part["adjusted_persons"] = part["adjusted"] * occ
        out.append(part)
    out = pandas.concat(out).rename_axis("municipality").reset_index()
    for col in ("prior", "adjusted"):
        total = out.groupby("municipality")[f"{col}_persons"].transform("sum")
        out[f"share_{col}"] = out[f"{col}_persons"] / total
    out["share_change_pp"] = 100 * (out["share_adjusted"]
                                    - out["share_prior"])
    return out[["municipality", "group", "prior", "adjusted", "ratio",
                "prior_persons", "adjusted_persons", "share_prior",
                "share_adjusted", "share_change_pp"]]


def municipality_pairs(prior: Dict[str, Dict[str, numpy.ndarray]],
                       adjusted: Dict[str, Dict[str, numpy.ndarray]],
                       municipality: pandas.Series,
                       min_trips: float, damping: float, max_delta: float
                       ) -> pandas.DataFrame:
    """Adjusted/prior ratios and constant changes by municipality pair.

    Trips in both directions are summed, so a pair gets the same change in
    both directions. Pairs with less than `min_trips` prior trips a day, and
    pairs outside Finland, get no change.
    """
    names = pandas.Index(sorted(set(municipality)))
    member = numpy.zeros((len(municipality), len(names)))
    member[numpy.arange(len(municipality)),
           names.get_indexer(municipality)] = 1.0
    frames = []
    for group in prior:
        totals = {}
        for label, mtxs in (("prior", prior[group]),
                            ("adjusted", adjusted[group])):
            agg = member.T @ sum(mtxs.values()) @ member
            totals[label] = agg + agg.T
        valid = totals["prior"] >= min_trips
        valid[names.get_loc(OUTSIDE) if OUTSIDE in names else [], :] = False
        valid[:, names.get_loc(OUTSIDE) if OUTSIDE in names else []] = False
        with numpy.errstate(divide="ignore", invalid="ignore"):
            ratio = totals["adjusted"] / totals["prior"]
            delta = numpy.where(
                valid & (ratio > 0),
                numpy.clip(damping * numpy.log(ratio), -max_delta, max_delta),
                0.0)
        idx = pandas.MultiIndex.from_product(
            [names, names], names=["generation", "attraction"])
        frames.append(pandas.DataFrame({
            "group": group,
            "prior": totals["prior"].ravel(),
            "adjusted": totals["adjusted"].ravel(),
            "ratio": ratio.ravel(),
            "calibrated": valid.ravel(),
            "delta": delta.ravel(),
        }, index=idx))
    pairs = pandas.concat(frames).reset_index()
    return pairs[pairs["prior"] > 0]


def calibration_proposal(pairs: pandas.DataFrame,
                         calibration_modes: Dict[str, List[str]],
                         current_file: Optional[Path]) -> pandas.DataFrame:
    """Current municipality calibration plus the ODME constant changes."""
    if current_file is not None and Path(current_file).is_file():
        current = pandas.read_csv(
            current_file, sep="\t", index_col=["generation", "attraction"])
    else:
        current = pandas.DataFrame(
            index=pandas.MultiIndex.from_tuples(
                [], names=["generation", "attraction"]))
    deltas = {}
    for group, part in pairs[pairs["calibrated"]].groupby("group"):
        delta = part.set_index(["generation", "attraction"])["delta"]
        for mode in calibration_modes.get(group, []):
            deltas[mode] = delta
    if not deltas:
        return current
    index = current.index.union(
        pandas.concat(list(deltas.values())).index.unique())
    new = current.reindex(index).fillna(0.0)
    for mode, delta in deltas.items():
        old = new[mode] if mode in new else 0.0
        new[mode] = old + delta.reindex(index, fill_value=0.0)
    new = new[(new != 0).any(axis=1)]
    return new.round(4).sort_index()


# Main -------------------------------------------------------------------

def day_car_times(combined_folder: Path, submodel: str, out_folder: Path
                  ) -> Path:
    """Whole-day car link times from the combined run's period times.

    #car_time_vrk = weighted mean of #car_time_<tp>, weights = the periods'
    shares of daily car traffic (1 / volume factor of icev), over the
    periods with a time on the link. Written as a netfield_links file that
    the stored-speed assignment imports.
    """
    path = (combined_folder / "aggregated_results" / submodel
            / f"netfield_links_{submodel}.txt")
    times = pandas.read_csv(path, sep="\t", index_col=["i_node", "j_node"])
    weights = {f"#car_time_{tp}": 1 / param.volume_factors["icev"][tp]
               for tp in PERIODS}
    cols = [c for c in weights if c in times.columns]
    if not cols:
        raise ValueError(f"No #car_time_<period> columns in {path}")
    t = times[cols].where(times[cols] > 0)
    w = pandas.Series({c: weights[c] for c in cols})
    has = t.notna()
    day = (t.fillna(0) * w).sum(axis=1) / has.mul(w).sum(axis=1)
    day = day[has.any(axis=1)].rename("#car_time_vrk")
    folder = out_folder / CAR_TIME_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    day.to_frame().to_csv(folder / "netfield_links_vrk.txt", sep="\t",
                          float_format="%1.5f", header=True)
    log.info(f"ODME: whole-day car times for {len(day)} links from {path}")
    return folder


def combined_day_demand(combined_folder: Path, submodel: str,
                        zone_numbers: numpy.ndarray
                        ) -> Dict[str, numpy.ndarray]:
    """Whole-day demand by class: sum(period demand / volume factor)."""
    folder = MatrixData(combined_folder / DEMAND_MATRIX_FOLDER / submodel)
    day = {}
    for tp in PERIODS:
        with folder.open("demand", tp, zone_numbers,
                         transport_classes=[]) as mtx:
            available = set(mtx.matrix_list)
            for c in PRIOR_CLASSES:
                if c in available:
                    data = mtx[c].astype(float) / param.volume_factors[c][tp]
                    day[c] = day.get(c, 0.0) + data
    missing = [c for c in PRIOR_CLASSES if c not in day]
    if missing:
        raise ValueError(f"Classes {missing} not in the combined run's "
                         f"demand files in {folder.path}")
    for c in PRIOR_CLASSES:
        log.info(f"ODME prior: {c} {day[c].sum():.0f} trips a day")
    return day


def period_ratio_matrices(combined_folder: Path, submodel: str,
                          zone_numbers: numpy.ndarray, out_folder: Path,
                          prior: Dict[str, numpy.ndarray],
                          adjusted: Dict[str, numpy.ndarray]):
    """Adjusted period demand = period demand * adjusted / prior (whole day).
    """
    folder = MatrixData(combined_folder / DEMAND_MATRIX_FOLDER / submodel)
    ratios = {}
    for c in adjusted:
        with numpy.errstate(divide="ignore", invalid="ignore"):
            ratios[c] = numpy.where(prior[c] > 0, adjusted[c] / prior[c], 1.0)
    for tp in PERIODS:
        with folder.open("demand", tp, zone_numbers,
                         transport_classes=[]) as mtx:
            data = {c: mtx[c] for c in mtx.matrix_list}
        with MatrixData(out_folder).open(
                "odme_demand", tp, zone_numbers, m='w') as mtx:
            for c, d in data.items():
                mtx[c] = (d * ratios[c] if c in ratios else d).astype(
                    "float32")


def main(args):
    result_folder = Path(args.result_data_folder, args.scenario_name)
    out_folder = result_folder / ODME_FOLDER
    out_folder.mkdir(parents=True, exist_ok=True)
    combined = Path(args.combined_run_folder)
    counts = read_counts(Path(args.counts_file))
    calibration_modes = dict(DEFAULT_CALIBRATION_MODES)
    calibration_modes["car"] = args.car_calibration_modes

    from assignment.emme_bindings.emme_project import EmmeProject
    from assignment.emme_assignment import EmmeAssignmentModel
    from valma_travel import del_emme_matrices
    ep = EmmeProject(Path(args.emme_project_file))
    ep.try_open_db(args.submodel)
    ep.start()
    # One whole-day period of the standard (short-distance) type: all
    # transit modes, and cars with stored speeds
    ass_model = EmmeAssignmentModel(
        ep, first_scenario_id=args.first_scenario_id,
        submodel=args.submodel, use_free_flow_speeds=False,
        time_periods={TIME_PERIOD: "AssignmentPeriod"},
        first_matrix_id=args.first_matrix_id)
    runner = None
    try:
        # 1. Network and prior demand
        model = ModelSystem(
            Path(args.zone_data_file), Path(args.cost_data_file),
            Path(args.base_data_folder, DEMAND_MATRIX_FOLDER),
            result_folder, ass_model, args.submodel,
            args.mode_dest_calibration_file,
            args.municipality_calibration_file, None, None)
        car_time_folder = day_car_times(combined, args.submodel, out_folder)
        ass_model.prepare_network(
            model.car_dist_cost, model.car_time_cost, [car_time_folder])
        ass_model.calc_transit_cost(model.transit_cost)
        ap: AssignmentPeriod = ass_model.assignment_periods[0]
        ap._set_car_vdfs()
        ap._calc_extra_wait_time()
        zone_numbers = ass_model.zone_numbers
        prior_all = combined_day_demand(combined, args.submodel, zone_numbers)
        for c, data in prior_all.items():
            ap.set_matrix(c, data.astype("float32"))
        with MatrixData(out_folder).open(
                "prior_demand", TIME_PERIOD, zone_numbers, m='w') as mtx:
            for c, data in prior_all.items():
                mtx[c] = data.astype("float32")

        # 2. ODME by mode group
        groups = mode_groups(ap)
        runner = OdmeRunner(ap, args)
        priors, adjusted, count_reports = {}, {}, []
        for group in args.groups:
            if not (counts["mode_group"] == group).any():
                log.warn(f"ODME {group}: no counts, skipping")
                continue
            classes = groups[group]
            elements = CountElements(ap.emme_scenario, counts, group)
            log.info(f"ODME {group}: {elements.fit.sum()} fitted and "
                     f"{(~elements.fit).sum()} held-back counts")
            if group == "car":
                prior_volumes = runner.assign_cars(elements)
                if args.vans_in_car_counts:
                    elements.add_background(
                        runner.volumes_at(elements, ["van"]), "van volume")
                result = runner.run_car(elements, classes, prior_volumes)
                for c, data in result.items():
                    ap.set_matrix(c, data.astype("float32"))
                odme_volumes = runner.assign_cars(elements)
            else:
                boardings = TransitBoardings(ap, elements)
                boardings.assign_all()
                prior_per_segment = boardings.total()
                prior_volumes = count_totals(prior_per_segment)
                result = runner.run_transit(
                    elements, classes, boardings,
                    segment_shares(prior_per_segment))
                odme_volumes = count_totals(boardings.total())
            priors[group] = {c: prior_all[c] for c in classes}
            adjusted[group] = {c: ap.get_matrix(c).astype(float)
                               for c in classes}
            bg = elements.background
            count_reports.append(elements.df.assign(
                background_used=bg,
                prior_model=prior_volumes + bg,
                odme_model=odme_volumes + bg,
                geh_prior=geh(prior_volumes + bg, elements.observed),
                geh_odme=geh(odme_volumes + bg, elements.observed)))
        if not count_reports:
            log.warn("ODME: nothing adjusted")
            return

        # 3. Final assignment of the adjusted demand (results stay in the
        # EMME scenario)
        log.info("ODME: final assignment of adjusted demand")
        ap._assign_cars(ap.stopping_criteria["coarse"])
        for i, c in enumerate(c for c in param.simple_transit_classes
                              if c in ap.assignment_modes):
            mode = ap.assignment_modes[c]
            mode._set_link_parking_costs()
            ep.transit_assignment(
                specification=mode.transit_spec, scenario=ap.emme_scenario,
                add_volumes=(i > 0), save_strategies=True, class_name=c)

        # 4. Outputs
        adjusted_all = {c: ap.get_matrix(c).astype(float)
                        for c in prior_all}
        with MatrixData(out_folder).open(
                "odme_demand", TIME_PERIOD, zone_numbers, m='w') as mtx:
            for c, data in adjusted_all.items():
                mtx[c] = data.astype("float32")
        period_ratio_matrices(
            combined, args.submodel, zone_numbers, out_folder, prior_all,
            {c: adjusted_all[c] for g in adjusted for c in adjusted[g]})
        count_reports = [df for df in count_reports if len(df)]
        pandas.concat(count_reports).to_csv(
            out_folder / "odme_counts.csv", index=False)
        fit_table(count_reports).to_csv(
            out_folder / "odme_fit.csv", index=False)
        flatten_reports(runner.reports).to_csv(
            out_folder / "odme_iterations.csv", index=False)
        with open(out_folder / "odme_tool_reports.json", "w",
                  encoding="utf-8") as f:
            json.dump(runner.reports, f, indent=2, default=str)
        municipality = (model._zone_datas["domestic"]
                        .demand_aggs.mappings["municipality"]
                        .reindex(zone_numbers).fillna(OUTSIDE).astype(str))
        municipality_report(
            priors, adjusted, municipality, args.car_occupancy).to_csv(
                out_folder / "odme_municipality.csv", index=False)
        pairs = municipality_pairs(
            priors, adjusted, municipality, args.calibration_min_trips,
            args.calibration_damping, args.calibration_max_delta)
        pairs.to_csv(out_folder / "odme_municipality_pairs.csv", index=False)
        calibration_proposal(
            pairs, calibration_modes, args.municipality_calibration_file
        ).to_csv(out_folder / "municipality_calibration_odme.txt", sep="\t")
        log.info(f"ODME results written to {out_folder}")
    finally:
        if runner is not None:
            runner.release()
        if not args.save_matrices:
            del_emme_matrices(ass_model)


def settings() -> SimpleNamespace:
    """Settings from the SETTINGS section, checked, as an args object."""
    coefficients = [float(c) for c in COEFFICIENTS]
    if (len(coefficients) != 4 or not 0.0001 <= coefficients[0] <= 10
            or not all(0 <= c <= 10 for c in coefficients[1:])):
        raise ValueError(
            "COEFFICIENTS: give 4 numbers: flow (0.0001-10), demand, "
            "origins, destinations (0-10)")
    unknown = set(GROUPS_TO_ADJUST) - set(GROUPS)
    if unknown:
        raise ValueError(f"GROUPS_TO_ADJUST: unknown groups {sorted(unknown)}")
    if LOG_LEVEL not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ValueError(f"LOG_LEVEL: {LOG_LEVEL}")
    if LOG_FORMAT not in {"TEXT", "JSON"}:
        raise ValueError(f"LOG_FORMAT: {LOG_FORMAT}")
    for name in ("EMME_PROJECT_FILE", "BASE_DATA_FOLDER", "ZONE_DATA_FILE",
                 "COST_DATA_FILE", "COMBINED_RUN_FOLDER",
                 "RESULT_DATA_FOLDER", "COUNTS_FILE"):
        if not globals()[name]:
            raise ValueError(f"Set {name} in the SETTINGS section")
    return SimpleNamespace(
        emme_project_file=EMME_PROJECT_FILE,
        submodel=SUBMODEL,
        first_scenario_id=FIRST_SCENARIO_ID,
        first_matrix_id=FIRST_MATRIX_ID,
        base_data_folder=BASE_DATA_FOLDER,
        zone_data_file=ZONE_DATA_FILE,
        cost_data_file=COST_DATA_FILE,
        mode_dest_calibration_file=MODE_DEST_CALIBRATION_FILE,
        municipality_calibration_file=MUNICIPALITY_CALIBRATION_FILE,
        result_data_folder=RESULT_DATA_FOLDER,
        scenario_name=SCENARIO_NAME,
        save_matrices=SAVE_MATRICES,
        log_level=LOG_LEVEL,
        log_format=LOG_FORMAT,
        counts_file=COUNTS_FILE,
        combined_run_folder=COMBINED_RUN_FOLDER,
        vans_in_car_counts=VANS_IN_CAR_COUNTS,
        groups=list(GROUPS_TO_ADJUST),
        iterations=int(ITERATIONS),
        coefficients=",".join(str(c) for c in coefficients),
        log_worksheets=LOG_WORKSHEETS,
        car_occupancy=float(CAR_OCCUPANCY),
        calibration_min_trips=float(CALIBRATION_MIN_TRIPS),
        calibration_damping=float(CALIBRATION_DAMPING),
        calibration_max_delta=float(CALIBRATION_MAX_DELTA),
        car_calibration_modes=list(CAR_CALIBRATION_MODES),
    )


if __name__ == "__main__":
    args = settings()
    log.initialize(args)
    if sys.version_info.major == 3:
        main(args)
    else:
        log.error("Python version not supported, must use version 3")

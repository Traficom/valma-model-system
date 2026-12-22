from __future__ import annotations
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Tuple, Union, Optional, cast, Iterable
from collections import defaultdict
from pathlib import Path
from itertools import chain
import numpy
import pandas
from math import log10

import utils.log as log
from utils.print_links import geometries, Node, Link, Line, Segment
import utils.sum_24h as sum24
import parameters.assignment as param
from assignment.abstract_assignment import AssignmentModel
from assignment.datatypes.emme_matrix import EmmeMatrix
import assignment.off_peak_period as periods
from assignment.freight_assignment import FreightAssignmentPeriod
if TYPE_CHECKING:
    from assignment.emme_bindings.emme_project import EmmeProject
    from datahandling.resultdata import ResultsData
    from inro.emme.database.scenario import Scenario # type: ignore
    from inro.emme.network.Network import Network # type: ignore


class EmmeAssignmentModel(AssignmentModel):
    """
    Emme assignment definition.

    Parameters
    ----------
    emme_context : assignment.emme_bindings.emme_project.EmmeProject
        Emme projekt to connect to this assignment
    first_scenario_id : int
        Id fo EMME scenario where network is stored and modified.
    submodel : str
        Name of regional submodel (or koko_suomi)
    separate_emme_scenarios : bool (optional)
        Whether four new scenarios will be created in EMME
        (with ids following directly after first scenario id)
        for storing time-period specific network results:
        day, morning rush hour, midday hour and afternoon rush hour.
    save_matrices : bool (optional)
        Whether matrices will be saved in Emme format for all time periods.
    use_free_flow_speeds : bool (optional)
        Whether traffic assignment is all-or-nothing with free-flow speeds.
    delete_extra_matrices : bool (optional)
        If True, only matrices needed for demand calculation will be
        returned from end assignment.
    delete_strat_files : bool (optional)
            If True, strategy files will be deleted immediately after usage.
    time_periods : dict (optional)
        key : str
            Time period names, default is aht, pt, iht
        value : str
            Name of `AssignmentPeriod` sub-class
    first_matrix_id : int (optional)
        Where to save matrices (if saved),
        300 matrix ids will be reserved, starting from first_matrix_id.
        Default is 100(-399).
    """
    def __init__(self, 
                 emme_context: EmmeProject,
                 first_scenario_id: int,
                 submodel: str,
                 separate_emme_scenarios: bool = False,
                 save_matrices: bool = False,
                 use_free_flow_speeds: bool = False,
                 delete_extra_matrices: bool = False,
                 delete_strat_files: bool = False,
                 time_periods: dict[str, str] = param.time_periods,
                 first_matrix_id: int = 100):
        self.submodel = submodel
        self.separate_emme_scenarios = separate_emme_scenarios
        self.save_matrices = save_matrices
        self.use_free_flow_speeds = use_free_flow_speeds
        self.delete_extra_matrices = delete_extra_matrices
        self._delete_strat_files = delete_strat_files
        self.time_periods = time_periods
        EmmeMatrix.id_counter = first_matrix_id if save_matrices else 0
        self.emme_project = emme_context
        self.mod_scenario = self.emme_project.modeller.emmebank.scenario(
            first_scenario_id)
        if self.mod_scenario is None:
            raise ValueError(f"EMME project has no scenario {first_scenario_id}")

    def prepare_network(self, car_dist_unit_cost: Dict[str, float],
                        car_time_unit_cost: Dict[str, float],
                        car_time_files: Optional[List[Path]] = None):
        """Create matrices, extra attributes and calc background variables.

        Parameters
        ----------
        dist_unit_cost : dict
            key : str
                Assignment class (car/truck/...)
            value : float
                Car cost per km in euros
        time_unit_cost : dict
            key : str
                Assignment class (car_work/truck/...)
            value : float
                Value of time in euros per hour for truck modes
        car_time_files : list (optional)
            List of paths, where car time data is stored.
            If set, traffic assignment is all-or-nothing with speeds stored
            in `#car_time_xxx`. Overrides `use_free_flow_speeds`.
            List can be empty, if car times are already stored on network.
        """
        if car_time_files is not None:
            for path in car_time_files:
                for file in path.rglob("netfield_links*"):
                    self.emme_project.import_network_fields(
                        file, field_separator="TAB",
                        revert_on_error=False, scenario=self.mod_scenario)
        self._add_bus_stops()
        self.emme_project.create_extra_attribute(
            "LINK", param.free_flow_time_attr, "free-flow car time",
            overwrite=True, scenario=self.mod_scenario)
        if self.separate_emme_scenarios:
            self.day_scenario = self.emme_project.copy_scenario(
                self.mod_scenario, self.mod_scenario.number + 1,
                self.mod_scenario.title + '_' + "vrk",
                overwrite=True, copy_paths=False, copy_strategies=False)
        else:
            self.day_scenario = self.mod_scenario
        self.assignment_periods: List[periods.AssignmentPeriod] = []
        for i, tp in enumerate(self.time_periods):
            if self.separate_emme_scenarios:
                scen_id = self.mod_scenario.number + i + 2
                self.emme_project.copy_scenario(
                    self.mod_scenario, scen_id,
                    self.mod_scenario.title + '_' + tp,
                    overwrite=True, copy_paths=False, copy_strategies=False)
            else:
                scen_id = self.mod_scenario.number
            self.assignment_periods.append(vars(periods)[self.time_periods[tp]](
                tp, scen_id, self.emme_project,
                separate_emme_scenarios=self.separate_emme_scenarios,
                use_stored_speeds=(car_time_files is not None),
                delete_extra_matrices=self.delete_extra_matrices,
                delete_strat_files=self._delete_strat_files))
        ass_classes = (param.car_classes + param.transit_classes + ("bike",)
            if self.use_free_flow_speeds else param.simple_transport_classes)
        self._create_attributes(
            self.day_scenario, ass_classes, self._extra, self._netfield)
        self._segment_results = self._create_transit_attributes(
            self.day_scenario, self._extra)
        for ap in self.assignment_periods:
            self._create_attributes(
                ap.emme_scenario, ass_classes, ap.extra, ap.netfield)
            self._create_transit_attributes(ap.emme_scenario, ap.extra)
            ap.prepare(
                car_dist_unit_cost, car_time_unit_cost, self.day_scenario,
                self.save_matrices)
            log.debug(
                f"Created extra attrs for scen {ap.emme_scenario}, {ap.name}")
        self._init_functions()
        #add ferry wait time
        self.emme_project.set_extra_function_parameters(el1=param.ferry_wait_attr)

    def prepare_freight_network(self, car_dist_unit_cost: Dict[str, float],
                                car_time_unit_cost: Dict[str, float]):
        """Create matrices, extra attributes and calc background variables.

        Parameters
        ----------
        dist_unit_cost : dict
            key : str
                Assignment class (car/truck/...)
            value : float
                Car cost per km in euros
        time_unit_cost : dict
            key : str
                Assignment class (car_work/truck/...)
            value : float
                Value of time in euros per hour for the assignment class
        """
        self.freight_network = FreightAssignmentPeriod(
            "vrk", self.mod_scenario.number, self.emme_project)
        self.assignment_periods = [self.freight_network]
        self.emme_project.create_extra_attribute(
            "LINK", param.free_flow_time_attr, "free-flow car time",
            overwrite=True, scenario=self.mod_scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.terminal_cost_attr, "terminal cost",
            overwrite=True, scenario=self.mod_scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.freight_time_perception_attr,
            "freight time perception",
            overwrite=True, scenario=self.mod_scenario)
        self.emme_project.create_extra_attribute(
            "LINK", param.aux_commodity_flow_attr, "commodity flow",
            overwrite=True, scenario=self.mod_scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_SEGMENT", param.commodity_flow_attr, "commodity flow",
            overwrite=True, scenario=self.mod_scenario)
        for attr in param.terminal_change_attrs.values():
            self.emme_project.create_extra_attribute(
                "TRANSIT_LINE", attr, "terminal cost",
                overwrite=True, scenario=self.mod_scenario)
        self._create_attributes(
            self.mod_scenario,
            list(param.truck_fleet) + list(param.freight_modes),
            self._extra, self._netfield)
        self.freight_network.prepare(
            car_dist_unit_cost, car_time_unit_cost, self.save_matrices)
        self._init_functions()
        self.emme_project.set_extra_function_parameters(el1=param.ferry_wait_attr)

    def _init_functions(self):
        for idx in param.volume_delay_funcs:
            try:
                self.emme_project.modeller.emmebank.delete_function(idx)
            except Exception:
                pass
            self.emme_project.modeller.emmebank.create_function(
                idx, param.volume_delay_funcs[idx])

    def init_assign(self):
        for ap in self.assignment_periods:
            ap.init_assign()

    @property
    def zone_numbers(self) -> List[int]:
        """List of all zone numbers. ???types"""
        return self.mod_scenario.zone_numbers

    @property
    def mapping(self) -> Dict[int, int]:
        """dict: Dictionary of zone numbers and corresponding indices."""
        mapping = {}
        for idx, zone in enumerate(self.zone_numbers):
            mapping[zone] = idx
        return mapping

    @property
    def nr_zones(self) -> int:
        """int: Number of zones in assignment model."""
        return len(self.zone_numbers)

    @property
    def beeline_dist(self):
        log.info("Calculating beeline distances from network centroids...")
        network = self.mod_scenario.get_network()
        xy = 0.001 * numpy.array(
            [[node.x, node.y] for node in network.centroids()],
            dtype=numpy.float32)
        return numpy.sqrt(
            sum((xy[:, axis] - xy[:, axis, None])**2 for axis in (0, 1)))

    def aggregate_results(self, resultdata: ResultsData, linkdata: ResultsData):
        """Aggregate results to 24h and print vehicle kms.

        Parameters
        ----------
        resultdata : datahandling.resultdata.Resultdata
            Result data container to print to
        linkdata : datahandling.resultdata.Resultdata
            Link data container to print to
        """
        car_times = pandas.DataFrame(
            {ap.netfield("car_time"): ap.get_car_times()
                for ap in self.assignment_periods})
        if not car_times.empty:
            car_times.index.names = ("i_node", "j_node")
            resultdata.print_data(
                car_times, f"netfield_links_{self.submodel}.txt")

        # Aggregate results to 24h
        network = self.day_scenario.get_network()
        networks = {ap.name: ap.emme_scenario.get_network()
            for ap in self.assignment_periods}
        self._node_seg_24h(network, networks)
        self._link_24h(network, networks)
        self.day_scenario.publish_network(network)
        log.info("Attributes aggregated to 24h (scenario {})".format(
            self.day_scenario.id))

        # Aggregate and print transit vehicle kms
        transit_modes = [veh.description for veh in network.transit_vehicles()]
        miles = {miletype: pandas.Series(0.0, transit_modes)
            for miletype in ("dist", "time")}
        for ap in self.assignment_periods:
            volume_factor = param.volume_factors["bus"][ap.name]
            for line in networks.pop(ap.name).transit_lines():
                mode = line.vehicle.description
                headway = line[ap.netfield("hdw")]
                if 0 < headway < 990:
                    departures = 60 / headway / volume_factor
                    for segment in line.segments():
                        miles["dist"][mode] += departures * segment.link.length
                        miles["time"][mode] += departures * segment.transit_time
        resultdata.print_data(miles, "transit_kms.txt")

        # Aggregate and print vehicle kms and link lengths
        ass_classes = (param.car_classes if self.use_free_flow_speeds
                       else param.private_classes + param.truck_classes)
        mode_kms = dict.fromkeys(ass_classes, 0.0)
        roadtypes = list(dict.fromkeys(
            [rc.type for rc in param.roadclasses.values()]))
        roadtypes.append("walkway")  # Links with car traffic prohibited
        # For backward compatibility, to be removed in future versions
        ykr_attr_exists = (self.mod_scenario.network_field(
            "LINK", param.ykr_attr) is not None)
        ykr_types = ["urban", "rural", "unknown"] if ykr_attr_exists else ["unknown"]
        road_kms = pandas.concat(
            {ass_class: pandas.concat(
                    {ykr_type: pandas.DataFrame(
                        {"veh_km": 0.0, "veh_hrs": 0.0}, roadtypes)
                     for ykr_type in ykr_types})
                for ass_class in ass_classes},
            names=["class", "ykr", "road_type"])
        linktypes = roadtypes + list(dict.fromkeys(param.railtypes.values()))
        linklengths = pandas.Series(0.0, linktypes, name="length")
        vol_attrs = {ass_class: f"{self._netfield(ass_class)}_volume"
                     for ass_class in ass_classes}
        for link in network.links():
            if link.i_node[param.submodel_attr] == 2:
                linktype = link.type % 100
                if linktype in param.roadclasses:
                    roadtype = param.roadclasses[linktype].type
                    linktime = (link.length
                                / param.roadclasses[linktype].free_flow_speed)
                elif linktype in param.custom_roadtypes:
                    roadtype = param.custom_roadtypes[linktype]
                    linktime = link.length / link.data2
                else:
                    roadtype = "walkway"
                    linktime = link.length / 5
                if ykr_attr_exists:
                    try:
                        match link[param.ykr_attr][0]:
                            case 'K':
                                ykr_type = "urban"
                            case 'M':
                                ykr_type = "rural"
                            case _:
                                ykr_type = "unknown"
                    except IndexError:
                        ykr_type = "unknown"
                else:
                    ykr_type = "unknown"
                for ass_class in ass_classes:
                    vol = link[vol_attrs[ass_class]]
                    veh_kms = vol * link.length
                    veh_hrs = vol * linktime
                    mode_kms[ass_class] += veh_kms
                    row = (ass_class, ykr_type, roadtype)
                    try:
                        road_kms.at[row, "veh_km"] += veh_kms
                        road_kms.at[row, "veh_hrs"] += veh_hrs
                    except KeyError:
                        pass
                if linktype in param.railtypes:
                    linklengths[param.railtypes[linktype]] += link.length
                else:
                    linklengths[roadtype] += link.length / 2
        transit_kms = defaultdict(float)
        for ap in self.assignment_periods:
            for tc in ap.assignment_modes:
                if tc in param.transit_classes:
                    vol_fac = param.volume_factors[tc][ap.name]
                    for mode, km in ap.assignment_modes[tc].mode_kms.items():
                        transit_kms[f"{tc}_{mode}"] += km / vol_fac
        mode_kms.update(transit_kms)
        resultdata.print_concat(
            road_kms, "vehicle_kilometers_by_road_class.txt")
        for ass_class in mode_kms:
            resultdata.print_line(
                "{}:\t{:1.0f}".format(ass_class, mode_kms[ass_class]),
                "vehicle_kilometers_by_mode")
        resultdata.print_data(linklengths, "link_lengths.txt")

        # Export link, node and segnment extra attributes to GeoPackage file
        fname = f"assignment_results_{self.submodel}.gpkg"
        for geom_type, objects in (
                (Node, network.nodes()),
                (Link, network.links()),
                (Segment, network.transit_segments()),
                (Line, network.transit_lines())):
            obj = next(objects)
            objects = chain([obj], objects)
            attrs = {attr_name: type(getattr(obj, attr_name)).__name__.rstrip("0123456789_")
                     for attr_name in self.day_scenario.attributes(geom_type.name)}
            attrs.update({attr_name: "str" for attr_name in geom_type.special_attr_names})
            linkdata.print_gpkg(
                *geometries(attrs, objects, geom_type), fname, geom_type.name)
        log.info(f"EMME extra attributes exported to file {fname}")

    def calc_transit_cost(self, fares: pandas.DataFrame):
        """Insert line costs.
        
        Parameters
        ----------
        fares : pandas.DataFrame
            Transit fare zone specification
        """
        if self.separate_emme_scenarios:
            for ap in self.assignment_periods:
                ap.calc_transit_cost(fares)
        else:
            self.assignment_periods[0].calc_transit_cost(fares)

    def del_emme_matrices(self):
        """Delete matrices in EMME."""
        try:
            matrix_ids = [mtx.id for mtx
                        in self.emme_project.modeller.emmebank.matrices()]
            for idx in matrix_ids:
                self.emme_project.modeller.emmebank.delete_matrix(idx)
            log.info("EMME matrices deleted")
        except Exception as error:
            log.error("Error occurred while deleting EMME matrices.", error)

    def _extra(self, attr: str) -> str:
        """Add prefix "@" and suffix "_vrk".

        Parameters
        ----------
        attr : str
            Attribute string to modify

        Returns
        -------
        str
            Modified string
        """
        return "@{}_{}".format(attr, "vrk")

    def _netfield(self, attr: str) -> str:
        """Add prefix "#" and suffix "_vrk".

        Parameters
        ----------
        attr : str
            Attribute string to modify

        Returns
        -------
        str
            Modified string
        """
        return "#{}_{}".format(attr, "vrk")

    def _add_bus_stops(self):
        network: Network = self.mod_scenario.get_network()
        for line in network.transit_lines():
            if line.mode.id in param.stop_codes:
                if not line[param.keep_stops_attr]:
                    is_stop_field = param.stop_codes[line.mode.id]
                    for segment in line.segments():
                        is_stop = segment.i_node[is_stop_field]
                        segment.allow_alightings = is_stop
                        segment.allow_boardings = is_stop
            try:
                dwell_time = param.bus_dwell_time[line.mode.id]
            except KeyError:
                pass
            else:
                for segment in line.segments():
                    if segment.dwell_time < 2:
                        # Unless a longer stop is scheduled,
                        # we set default dwell time for buses
                        segment.dwell_time = (dwell_time
                            if segment.allow_boardings else 0)
        self.mod_scenario.publish_network(network)

    def _create_attributes(self,
                           scenario: Any,
                           assignment_classes: List[str],
                           extra: Callable[[str], str],
                           netfield: Callable[[str], str]):
        """Create extra attributes needed in assignment.

        Parameters
        ----------
        scenario : inro.modeller.emmebank.scenario
            Emme scenario to create attributes for
        assignment_classes : list of str
            Names of assignment classes to create volume attributes for
        extra : function
            Small helper function which modifies string
            (e.g., self._extra)
        netfield : function
            Small helper function which modifies string
            (e.g., self._netfield)
        """
        if TYPE_CHECKING: scenario = cast(Scenario, scenario)
        for ass_class in assignment_classes:
            self.emme_project.create_extra_attribute(
                "LINK", f"@{ass_class}", f"{ass_class} volume",
                overwrite=True, scenario=scenario)
        self.emme_project.create_extra_attribute(
            "LINK", param.aux_car_time_attr, "walk time",
            overwrite=True, scenario=scenario)
        self.emme_project.create_extra_attribute(
            "LINK", extra("truck_time"), "truck time",
            overwrite=True, scenario=scenario)
        if scenario.network_field("LINK", netfield("hinta")) is not None:
            self.emme_project.create_extra_attribute(
                "LINK", extra("toll_cost"), "toll cost",
                overwrite=True, scenario=scenario)

    def _create_transit_attributes(self,
                                   scenario: Any,
                                   extra: Callable[[str], str],
            ) -> Tuple[Dict[str,Dict[str,str]], Dict[str, str]]:
        """Create extra attributes needed in assignment.

        Parameters
        ----------
        scenario : inro.modeller.emmebank.scenario
            Emme scenario to create attributes for
        extra : function
            Small helper function which modifies string
            (e.g., self._extra)

        """
        # Create link attributes
        self.emme_project.create_extra_attribute(
            "LINK", param.park_cost_attr_l, "terminal parking cost",
            overwrite=True, scenario=scenario)
        self.emme_project.create_extra_attribute(
            "LINK", param.aux_transit_time_attr, "walk time",
            overwrite=True, scenario=scenario)
        # Create transit line attributes
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.board_fare_attr,
            "boarding fare attribute", overwrite=True, scenario=scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.long_dist_boarding_cost_attr,
            "long distance boarding fare attribute", overwrite=True,
            scenario=scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.boarding_penalty_attr,
            "boarding penalty attribute", overwrite=True,
            scenario=scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_LINE", param.long_dist_boarding_penalty_attr,
            "long distance boarding penalty attribute", overwrite=True,
            scenario=scenario)
        # Create transit segment attributes
        self.emme_project.create_extra_attribute(
            "TRANSIT_SEGMENT", param.dist_fare_attr,
            "distance fare attribute", overwrite=True, scenario=scenario)
        self.emme_project.create_extra_attribute(
            "TRANSIT_SEGMENT", param.extra_waiting_time["penalty"],
            "wait time st.dev.", overwrite=True, scenario=scenario)
        for result, attr_name in param.segment_results.items():
            self.emme_project.create_extra_attribute(
                "TRANSIT_SEGMENT", attr_name, result, overwrite=True,
                scenario=scenario)
        self.emme_project.create_extra_attribute(
            "LINK", param.park_ride_vol_attr, "park-and-ride car volume",
            overwrite=True, scenario=scenario)

    def _link_24h(self, network: Network, networks: Dict[str, Network]):
        """ 
        Sums and expands link volumes to 24h.

        Parameters
        ----------
        network : inro.emme.network.Network.Network
            Day network
        networks : dict
            key : str
                Time period
            value : inro.emme.network.Network.Network
                Time-period networks
        """
        day_attrs = {}
        hour_attrs = {}
        for ap in self.assignment_periods:
            hour_attrs[ap.name] = {}
            for mode in ap.assignment_modes.values():
                hour_attrs[ap.name][mode.name] = mode.volume_attr
                day_attrs[mode.name] = (
                    f"{self._netfield(mode.name)}_transit_leg_volume"
                    if mode.name in param.mixed_mode_classes
                    else f"{self._netfield(mode.name)}_volume"
                )
        for attr in day_attrs:
            self.emme_project.create_network_field(
                "LINK", "REAL", day_attrs[attr], day_attrs[attr],
                overwrite=True, scenario=self.day_scenario, network=network)
        # save link volumes to result network
        for link in network.links():
            sum24.sum_24h(link, networks, hour_attrs, day_attrs, sum24.get_link)
        return network

    def _node_seg_24h(self, network: Network, networks: Dict[str, Network]):
        """ 
        Sums and expands node and segment attributes to 24h.

        Parameters
        ----------
        network : inro.emme.network.Network.Network
            Day network
        networks : dict
            key : str
                Time period
            value : inro.emme.network.Network.Network
                Time-period networks
        """
        node_day_attrs = {}
        node_hour_attrs = {}
        segment_day_attrs = {}
        segment_hour_attrs = {}
        for ap in self.assignment_periods:
            node_hour_attrs[ap.name] = {}
            segment_hour_attrs[ap.name] = {}
            for tc in param.simple_transit_classes:
                for result in ap.assignment_modes[tc].node_results.values():
                    node_hour_attrs[ap.name][tc] = result[ap.name]
                    node_day_attrs[tc] = result["vrk"]
                for result in ap.assignment_modes[tc].segment_results.values():
                    segment_hour_attrs[ap.name][tc] = result[ap.name]
                    segment_day_attrs[tc] = result["vrk"]
        # save node volumes to result network
        for node in network.nodes():
            sum24.sum_24h(
                node, networks, node_hour_attrs, node_day_attrs, sum24.get_node)
        # save segment volumes to result network
        for segment in network.transit_segments():
            sum24.sum_24h(
                segment, networks, segment_hour_attrs, segment_day_attrs,
                sum24.get_segment)
        return network

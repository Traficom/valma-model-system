from __future__ import annotations
from typing import Dict, Iterator, Optional
from copy import copy
from collections import defaultdict
from contextlib import nullcontext
import numpy # type: ignore
import pandas

from datahandling.resultdata import ResultsData
from datahandling.zonedata import ZoneData
from datahandling.matrixdata import MatrixData
import utils.log as log
import parameters.zone as param
import models.logit as logit
from parameters.assignment import (
    intermodals,
    mixed_mode_classes,
    mode_impedance
)
import parameters.cost as cost
from parameters.departure_time import demand_share
import models.generation as generation
from datatypes.demand import Demand
from datatypes.histogram import TourLengthHistogram
from utils.calibrate import attempt_calibration
from utils.matrix_calibration import fratar
import openmatrix as omx # type: ignore


class Purpose:
    """Generic container class without methods.

    The subclasses contain tour-purpose-specific or goods-type-specific
    methods for calculating demand.
    """

    def __init__(self, 
                 specification: Dict[str,Optional[str]],
                 zone_datas: Dict[str, ZoneData],
                 resultdata: ResultsData):
        """Set the purpose zone bounds.

        Parameters
        ----------
        specification : dict
            "name" : str
                Tour purpose name
            "orig" : str
                Origin of the tours
            "dest" : str
                Destination of the tours
            "generation_area" : str
                Model area for tour generation
            "attraction_area" : str
                Model area for tour attraction
        zone_datas : Dict
            key : str
                Model area (domestic/foreign)
            val : ZoneData
                Data used for all demand calculations
        resultdata : ResultsData
            Writer object to result directory
        """
        self.name = specification["name"]
        self.orig = specification["orig"]
        self.dest = specification["dest"]
        self.generation_area = specification["generation_area"]
        self.attraction_area = specification["attraction_area"]
        self.generation_zone_data = zone_datas[self.generation_area]
        self.attraction_zone_data = zone_datas[self.attraction_area]
        zone_numbers = self.generation_zone_data.all_zone_numbers
        self.bounds = slice(*zone_numbers.searchsorted(
            param.purpose_areas[self.generation_area]))
        self.dest_interval = slice(*zone_numbers.searchsorted(
            param.purpose_areas[self.attraction_area]))
        self.resultdata = resultdata

    @property
    def orig_zone_numbers(self):
        return self.generation_zone_data.zone_numbers

    @property
    def dest_zone_numbers(self):
        return self.attraction_zone_data.zone_numbers


class TravelPurpose(Purpose):

    def __init__(self,
                 specification,
                 zone_datas,
                 resultdata = None,
                 mtx_adjustment = None):
        """Create purpose for two-way tour or for secondary destination of tour.

        Parameters
        ----------
        specification : dict
            "name" : str
                Tour purpose name (hw/oo/hop/sop/...)
            "orig" : str
                Origin of the tours (home/source)
            "dest" : str
                Destination of the tours (work/other/source/...)
            "generation_area" : str
                Model area (domestic/foreign)
            "attraction_area" : str
                Model area (domestic/foreign)
            "struct" : str
                Model structure (dest>mode/mode>dest)
            "impedance_share" : dict
                Impedance shares
            "demand_share" : dict
                Demand shares
            "discount" : dict
                Discount factors for LOS components
            "activity_time" : dict
                Time spent at activity in minutes when parking at destination
            "parking_cost_share" : float
                Share of drivers paying for parking at destination
            "occupancy" : dict
                "car_driver" : float
                    Average occupancy of car driver trips
                "car_passenger" : float
                    Average occupancy of car passenger trips
            "car_cost_sharing" : float
                Share of car cost that is shared among passengers
            "tour_duration" : dict
                Average tour duration in days for park-and-ride modes
            "destination_choice" : dict
                Destionation choice parameters
            "mode_choice" dict
                Mode choice parameters
        zone_data : ZoneData
            Data used for all demand calculations
        resultdata : ResultData
            Writer object for result directory
        mtx_adjustment : dict (optional)
            Dict of matrix adjustments for testing elasticities
        """
        Purpose.__init__(self, specification, zone_datas, resultdata)
        self.impedance_share = specification["impedance_share"]
        self.demand_share = specification["demand_share"]
        self.discount = specification.get("discount", {})
        self.activity_time = specification["activity_time"]
        self.park_cost_share = specification["parking_cost_share"]
        self.occupancy = specification["occupancy"]
        self.cost_share = specification["car_cost_sharing"]
        self.cost_share_access = 0.0
        self.tour_duration = specification.get("tour_duration", {})
        self.mtx_adjustment = mtx_adjustment
        self.generated_tours: Dict[str, numpy.array] = {}
        self.generated_distance: Dict[str, numpy.array] = {}
        self.attracted_tours: Dict[str, numpy.array] = {}
        self.attracted_distance: Dict[str, numpy.array] = {}
        try:
            self.sources = specification["source"]
        except KeyError:
            pass

    def transform_impedance(self, impedance):
        """Perform transformation from time period dependent matrices
        to aggregate impedance matrices for specific travel purpose.

        Parameters
        ----------
        impedance: dict
            key : str
                Time period (aht/pt/iht)
            value : dict
                key : str
                    Impedance type (time/cost/dist)
                value : dict
                    key : str
                        Assignment class (car/transit/...)
                    value : numpy.ndarray
                        Impedance (float 2-d matrix)

        Return
        ------
        dict
            key : str
                Mode (car/transit/bike/walk)
            value : dict
                key : str
                    Type (time/cost/dist)
                value : numpy 2-d matrix
                    Impedance (float 2-d matrix)
        """
        rows = self.bounds
        cols = self.dest_interval
        day_imp = defaultdict(lambda: defaultdict(float))
        for mode in self.modes:
            share_sum = 0
            for ass_class in mode_impedance[mode]:
                for time_period in self.impedance_share[mode]:
                    for mtx_type in impedance[time_period]:
                        if ass_class in impedance[time_period][mtx_type]:
                            imp = impedance[time_period][mtx_type][ass_class]
                            share = self.impedance_share[ass_class][time_period]
                            share_sum += sum(share)
                            day_imp[mode][mtx_type] += share[0] * imp[rows, cols]
                            day_imp[mode][mtx_type] += share[1] * imp[cols, rows].T
            try:
                share_sum = share_sum.mean()
            except AttributeError:
                pass
            if mode in day_imp and abs(share_sum/len(day_imp[mode]) - 2) > 0.001:
                raise ValueError(f"False impedance shares: {self.name} : {mode}")
        day_imp = {mode: dict(day_imp[mode]) for mode in day_imp}
        # Apply cost change to validate model elasticities
        if self.mtx_adjustment is not None:
            for t in self.mtx_adjustment:
                for m in self.mtx_adjustment[t]:
                    p = self.mtx_adjustment[t][m]
                    try:
                        # If `t` is one word (e.g., "time"),
                        # `los_component` is also that word.
                        # Then the calculation breaks down to
                        # `day_imp[m][t] *= p`, where `p` is the relative
                        # adjustment parameter.
                        # If t is "inv_time" for instance,
                        # `los_component` becomes "time".
                        los_component = t.split('_')[-1]
                        day_imp[m][los_component] += (p-1) * day_imp[m][t]
                        msg = (f"Purpose {self.name}: "
                            + f"Added {round(100*(p-1))} % to {t} : {m}.")
                        log.warn(msg)
                    except KeyError:
                        pass
        # Apply discounts and transformations to LOS matrices
        for mode in self.discount:
            for mtx_type in self.discount[mode]:
                day_imp[mode][mtx_type] *= self.discount[mode][mtx_type]
        self._add_destination_impedances(day_imp)
        if self.occupancy:
            if "car_driver" in day_imp:
                day_imp["car_driver"]["cost"] *= (1 - self.cost_share
                                               * (self.occupancy["car_driver"]-1)
                                               / self.occupancy["car_driver"])
            if "car_passenger" in day_imp:
                day_imp["car_passenger"]["cost"] *= (self.cost_share
                                            / self.occupancy["car_passenger"])
        for mode in day_imp:
            if mode in mixed_mode_classes:
                day_imp[mode]["cost"] = (day_imp[mode]["cost"]
                                         + day_imp[mode]["park_cost"]
                                         * self.tour_duration[mode]
                                         / cost.avg_tour_duration[mode])
            if "vrk" in self.impedance_share[mode] and mode != "walk":
                if "taxi" in mode:
                    share = 0.0
                else:
                    share = 1.0
                vot = cost.value_of_time[mode_impedance[mode][0]]
                day_imp[mode]["gen_cost"] = (day_imp[mode].pop("cost") * share
                                             + vot*day_imp[mode].pop("time")/60)
                log.info(f"Generalized cost calculated for {self.name} {mode}.")
        return day_imp

    def _add_destination_impedances(self, day_imp):
        dzd = self.attraction_zone_data
        ozd = self.generation_zone_data
        for mode in day_imp:
            for mtx_type in day_imp[mode]:
                label = f"{mtx_type}_{mode.split('_')[0]}"
                if label in ("time_car", "cost_car", "dist_walk", "dist_bike"):
                    # Get intra-zonal impendances from zone data
                    numpy.fill_diagonal(day_imp[mode][mtx_type], dzd[label])
            if "car" in mode:
                day_imp[mode]["time"] += numpy.asarray(ozd["avg_walk_time"])[:, numpy.newaxis]
                day_imp[mode]["time"] += numpy.asarray(dzd["avg_park_time"] + dzd["avg_walk_time"])
                day_imp[mode]["cost"] += (self.activity_time * self.park_cost_share
                                          * numpy.asarray(dzd["avg_park_cost"]))

    def __new__(cls, *args):
        specification = args[0]
        attempt_calibration(specification)
        if "sec_dest" in specification:
            purpose_cls = SecDestPurpose
        elif specification["name"] == "hb_abroad_other":
            purpose_cls = ForeignExternalPurpose
        else:
            purpose_cls = TourPurpose
        return object.__new__(purpose_cls)


class TourPurpose(TravelPurpose):
    """Standard two-way tour purpose."""

    def __init__(self, specification, zone_datas, resultdata, mtx_adjustment, basematrices_path=None):
        TravelPurpose.__init__(
            self, specification, zone_datas, resultdata, mtx_adjustment)
        if (self.orig == "home" and 
            specification["gen_model"] == "rate"):
            self.gen_model = generation.GenerationModel(
                self, resultdata, specification["generation"])
        elif (self.orig == "source" and 
              specification["gen_model"] == "rate"):
            self.gen_model = generation.NonHomeGeneration(
                self, resultdata, specification["generation"])
        elif (self.orig == "home" and 
              specification["gen_model"] == "logit"):
            self.gen_model = generation.LogitTourGeneration(
                self, specification["generation"], self.generation_zone_data,
                self.bounds, resultdata)
        else:
            log.error(f"Tour generation model not defined for {self.name}")
        args = (self, specification, self.generation_zone_data,
                self.attraction_zone_data, resultdata)
        if specification["struct"] == "mode>dest":
            self.model = logit.ModeDestModel(*args)
        elif specification["struct"] == "dest>mode":
            self.model = logit.DestModeModel(*args)
        else:
            log.error(f"Unknown struct in {self.name} parameters.")
        imp_sh = self.impedance_share
        zd = self.generation_zone_data
        for mode in list(imp_sh):
            for ass_cl in mode_impedance[mode]:
                # Split impedance and demand shares by vehicle type
                veh_share = (numpy.asarray(zd[f"sh_{ass_cl}"])[:, numpy.newaxis]
                             if len(mode_impedance[mode]) > 1 else 1.0)
                imp_sh[ass_cl] = {tp: [veh_share * share for share in tp_sh]
                                  for tp, tp_sh in imp_sh[mode].items()}
        for mode in self.impedance_share:
            if mode not in self.demand_share:
                self.demand_share[mode] = self.impedance_share[mode]
        self.modes = list(self.model.mode_choice_param)
        self.intermodals = {key: intermodals[key] for key in self.modes if key in intermodals}
        self.connection_models: Dict[str, logit.LogitModel] = {}
        if "access_mode_choice" in specification:
            for mode in self.intermodals:
                self.modes += self.intermodals[mode]
                new_spec = copy(specification)
                new_spec["mode_choice"] = new_spec["access_mode_choice"][mode]
                self.connection_models[mode] = logit.LogitModel(
                    self, new_spec, self.generation_zone_data,
                    self.attraction_zone_data, resultdata)
        self.histograms = {mode: TourLengthHistogram(self.name)
            for mode in self.modes}
        self.orig_mappings = self.generation_zone_data.result_aggs.mappings
        self.dest_mappings = self.attraction_zone_data.result_aggs.mappings
        self.aggregates = {name: {} for name in self.dest_mappings}
        self.within_zone_tours = {}
        self.sec_dest_purpose: SecDestPurpose = None
        self.sec_dest_rates = specification["sec_dest_rate"]

    @property
    def dist(self):
        return ZoneData.beeline_dist[self.bounds, self.dest_interval]
    
    @property
    def generated_tours_all(self):
        return pandas.Series(
            sum(self.generated_tours.values()), self.orig_zone_numbers)
    
    @property
    def generated_dist_all(self):
        return pandas.Series(
            sum(self.generated_distance.values()), self.orig_zone_numbers)
    
    @property
    def attracted_dist_all(self):
        return pandas.Series(
            sum(self.attracted_distance.values()), self.dest_zone_numbers)

    @property
    def attracted_tours_all(self):
        return pandas.Series(
            sum(self.attracted_tours.values()), self.dest_zone_numbers)
    
    @property
    def generation_mode_shares(self):
        idx = self.generation_zone_data.is_in_submodel
        shares = {mode: (self.generated_tours[mode][idx].sum()
                          / self.generated_tours_all[idx].sum())
            for mode in self.modes}
        return pandas.concat({self.name: pandas.Series(shares, name="mode_share")},
                             names=["purpose", "mode"])
    
    @property
    def tour_lengths(self):
        lengths = {mode: self.histograms[mode].histogram for mode in self.histograms}
        return pandas.concat(lengths, names=["mode", "purpose", "interval"])

    def init_sums(self):
        for name in self.aggregates:
            orig_agg = self.orig_mappings[name].drop_duplicates()
            dest_agg = self.dest_mappings[name].drop_duplicates()
            for mode in self.modes:
                self.aggregates[name][mode] = pandas.DataFrame(
                    0, orig_agg, dest_agg)
        for mode in self.modes:
            self.generated_tours[mode] = numpy.zeros_like(self.orig_zone_numbers)
            self.attracted_tours[mode] = numpy.zeros_like(self.dest_zone_numbers)
            self.histograms[mode].__init__(self.name)
            self.within_zone_tours[mode] = pandas.Series(
                0, self.dest_zone_numbers, name="{}_{}".format(self.name, mode))

    def calc_soft_mode_prob(self, impedance):
        """Calculate walk and bike utilities.

        Parameters
        ----------
        impedance : dict
            Time period (aht/pt/iht/it) : dict
                Type (time/dist) : dict
                    Mode (bike/walk) : numpy.ndarray
        """
        purpose_impedance = self.transform_impedance(impedance)
        self.model.calc_soft_mode_exps(purpose_impedance)

    def calc_prob(self, impedance, is_last_iteration):
        """Calculate mode and destination probabilities.
        
        Parameters
        ----------
        impedance : dict
            Time period (aht/pt/iht/it) : dict
                Type (time/cost/dist) : dict
                    Mode (car/transit/bike/...) : numpy.ndarray
        is_last_iteration : bool
            Whether to calclulate and store accessibility indicators

        Returns
        -------
        dict
            Mode (car/transit/bike/walk) : numpy 2-d matrix
                Choice probabilities
        """
        purpose_impedance = self.transform_impedance(impedance)

        if "vrk" in impedance and self.intermodals:
            prob = self._calc_joint_connection_prob(purpose_impedance)
        else:
            prob = self.model.calc_prob(purpose_impedance, is_last_iteration)
        log.info(f"Mode and dest probabilities calculated for {self.name}")
        return prob

    def _calc_joint_connection_prob(self, purpose_impedance):
        """Combine access and main-mode probabilities within each household group."""
        if not isinstance(self.model, logit.DestModeModel):
            raise TypeError("Access-mode choice requires destination-over-mode choice")
        prob = defaultdict(float)
        for dummy, share in self.model.individual_shares(
                *self.connection_models.values()):
            segment_impedance = dict(purpose_impedance)
            splits = self._calc_connection_prob(
                segment_impedance, dummy, save_logsum=dummy is None)
            main_prob = self.model._calc_prob(
                segment_impedance, dummy, store_logsum=dummy is None)
            for mode, mode_prob in main_prob.items():
                if mode in splits:
                    for access_mode, access_prob in splits[mode].items():
                        prob[access_mode] += share * mode_prob * access_prob
                else:
                    prob[mode] += share * mode_prob
        return dict(prob)

    def _calc_connection_prob(self, purpose_impedance, dummy=None,
                              save_logsum=True):
        """Calculate mode probabilities for connection modes.

        The saved logsum represents the no-dummy reference group.

        Parameters
        ----------
        purpose_impedance : dict
            key : str
                Mode (transit/airplane)
            value : dict
                key : str
                    Type (time/cost/dist)
                value : numpy.ndarray
                    Impedance (float 2-d matrix)
        dummy : str or None
            Household group whose access-mode coefficients are applied.
        save_logsum : bool
            Whether to save the reference-group logsum.

        Returns
        -------
        dict
            key: str
                Mode (transit/airplane)
            value : dict
                key : str
                    Connection mode (transit/airplane_car_access...)
                value : numpy.ndarray
                    Choice probabilities
        """
        acc_splits = {}
        matrixdata = MatrixData(self.resultdata.path / "Matrices")
        output = (matrixdata.open(
            f"logsum_{self.name}", "vrk", list(self.orig_zone_numbers), m='w')
            if save_logsum else nullcontext())
        with output as mtx:
            for main_mode, acc_modes in self.intermodals.items():
                mode_impedance = {mode: purpose_impedance.pop(mode)
                    for mode in [main_mode] + acc_modes}
                if main_mode == "airplane":
                    mode_impedance["airplane_taxi_access"] = mode_impedance["airplane_car_access"]
                model = self.connection_models[main_mode]
                prob, logsum = model.calc_mode_prob(mode_impedance, dummy)
                if "airplane_taxi_access" in prob:
                    prob["airplane_car_access"] += prob.pop("airplane_taxi_access")
                acc_splits[main_mode] = prob
                purpose_impedance[main_mode] = {"logsum": logsum}
                if save_logsum:
                    mtx[main_mode] = logsum
        return acc_splits

    def _calc_weighted_connection_prob(self, purpose_impedance):
        """Average access probabilities over household groups for fixed demand."""
        acc_splits = {mode: defaultdict(float) for mode in self.intermodals}
        for dummy, share in self.model.individual_shares(
                *self.connection_models.values()):
            segment_impedance = dict(purpose_impedance)
            splits = self._calc_connection_prob(
                segment_impedance, dummy, save_logsum=dummy is None)
            for main_mode, modes in splits.items():
                for mode, probability in modes.items():
                    acc_splits[main_mode][mode] += share * probability
        return acc_splits

    def calc_basic_prob(self, impedance, is_last_iteration):
        """Calculate mode and destination probabilities.

        Individual dummy variables are not included.
        In `SimpleTourPurpose`, this method is used for calculating demand,
        but here it returns an empty list.

        Parameters
        ----------
        impedance : dict
            Time period (aht/pt/iht/it) : dict
                Type (time/cost/dist) : dict
                    Mode (car/transit/bike/...) : numpy.ndarray

        Returns
        -------
        list
            Empty list
        """
        purpose_impedance = self.transform_impedance(impedance)
        self.model.calc_basic_prob(
            purpose_impedance, is_last_iteration and self.name[0] != 's')
        log.info(f"Mode and dest probabilities calculated for {self.name}")
        return []

    def calc_demand(
            self, impedance, is_last_iteration: bool) -> Iterator[Demand]:
        """Calculate purpose specific demand matrices.

        Parameters
        ----------
        impedance : dict
            Time period (aht/pt/iht/it) : dict
                Type (time/cost/dist) : dict
                    Mode (car/transit/bike/...) : numpy.ndarray
        is_last_iteration : bool
            Whether to calculate and store accessibility indicators

        Yields
        -------
        Demand
                Mode-specific demand matrix for whole day
        """
        self.gen_model.add_tours()
        prob = self.calc_prob(impedance, is_last_iteration)
        tours = self.gen_model.get_tours()
        for mode in self.modes:
            mtx = (prob.pop(mode) * tours).T
            try:
                self.sec_dest_purpose.gen_model.add_secondary_tours(
                    mtx, mode, self)
            except AttributeError:
                pass
            self._aggregate_results(mode, mtx)
            if self.dest != "source":
                yield Demand(self, mode, mtx)
        log.info(f"Demand calculated for {self.name}")

    def _aggregate_results(self, mode, mtx):
        self.attracted_tours[mode] = mtx.sum(0)
        self.generated_tours[mode] = mtx.sum(1)
        self.attracted_distance[mode] = (self.dist*mtx).sum(0)
        self.generated_distance[mode] = (self.dist*mtx).sum(1)
        self.histograms[mode].count_tour_dists(mtx, self.dist)
        orig_agg = self.generation_zone_data.result_aggs
        dest_agg = self.attraction_zone_data.result_aggs
        for mapping in self.aggregates:
            df = pandas.DataFrame(
                mtx, self.orig_zone_numbers, self.dest_zone_numbers)
            df = orig_agg.aggregate_array(df, mapping).T
            df = dest_agg.aggregate_array(df, mapping).T
            self.aggregates[mapping][mode] = df
        self.within_zone_tours[mode] = pandas.Series(
            numpy.diag(mtx).copy(), self.dest_zone_numbers,
            name="{}_{}".format(self.name, mode))


class SecDestPurpose(TravelPurpose):
    """Purpose for secondary destination of tour."""

    def __init__(self, specification, zone_data, resultdata, mtx_adjustment, basematrices_path=None):
        args = (self, specification, zone_data, resultdata)
        TravelPurpose.__init__(*args, mtx_adjustment)
        self.gen_model = generation.SecDestGeneration(
            self, resultdata, specification["generation"])
        self.model = logit.SecDestModel(*args)
        self.modes = list(self.model.dest_choice_param)
        for mode in self.demand_share:
            self.demand_share[mode]["vrk"] = [[0.5, 0.5], [0.5, 0.5]]

    def _init_sums(self):
        for mode in self.model.dest_choice_param:
            self.generated_tours[mode] = numpy.zeros_like(self.orig_zone_numbers)
        for purpose in self.gen_model.param:
            for mode in self.gen_model.param[purpose]:
                self.attracted_tours[mode] = numpy.zeros_like(
                    self.attraction_zone_data.zone_numbers, float)

    def calc_basic_prob(self, *args):
        self._init_sums()

    def calc_prob(self, impedance, is_last_iteration):
        self.gen_model.init_tours()
        return self.transform_impedance(impedance)

    def generate_tours(self):
        """Generate the source tours without secondary destinations."""
        self.gen_model.init_tours()
        self.tours = {}
        self._init_sums()
        for mode in self.model.dest_choice_param:
            self.tours[mode] = self.gen_model.get_tours(mode)

    def distribute_tours(self, mode, impedance, orig, orig_offset=0):
        """Decide the secondary destinations for all tours (generated 
        earlier) starting from one specific zone.
        
        Parameters
        ----------
        mode : str
            Mode (car/transit/bike)
        impedance : dict
            Type (time/cost/dist) : numpy 2d matrix
        orig : int
            The relative zone index from which these tours origin
        orig_offset : int (optional)
            Absolute zone index of orig is orig_offset + orig

        Returns
        -------
        Demand
            Matrix of destination -> secondary_destination pairs
            The origin zone for all of these tours
        """
        generation = self.tours[mode][orig, :]
        # All o-d pairs below threshold are neglected,
        # total demand is increased for other pairs.
        dests = generation > param.secondary_destination_threshold
        if not dests.any():
            # If no o-d pairs have demand above threshold,
            # the sole destination with largest demand is picked
            dests = [generation.argmax()]
            generation.fill(0)
            generation[dests] = generation.sum()
        else:
            generation[dests] *= generation.sum() / generation[dests].sum()
            generation[~dests] = 0
        prob = self.calc_sec_dest_prob(mode, impedance, orig, dests)
        demand = numpy.zeros_like(impedance["time"])
        demand[dests, :] = (prob * generation[dests]).T
        self.attracted_tours[mode][self.bounds] += demand.sum(0)
        return Demand(self, mode, demand, orig_offset + orig)

    def calc_sec_dest_prob(self, mode, impedance, orig, dests):
        """Calculate secondary destination probabilites.
        
        For tours starting in specific zone and ending in some zones.
        
        Parameters
        ----------
        mode : str
            Mode (car/transit/bike)
        impedance : dict
            Type (time/cost/dist) : numpy 2d matrix
        orig : int
            Origin zone index
        dests : list or boolean array
            Destination zone indices

        Returns
        -------
        numpy.ndarray
            Probability matrix for chosing zones as secondary destination
        """
        dest_imp = {}
        for mtx_type in impedance:
            dest_imp[mtx_type] = (impedance[mtx_type][dests, :]
                                  + impedance[mtx_type][:, orig]
                                  - impedance[mtx_type][dests, orig][:, numpy.newaxis])
        return self.model.calc_prob(mode, dest_imp)

    def print_data(self):
        self.resultdata.print_data(
            pandas.Series(
                sum(self.attracted_tours.values()),
                self.dest_zone_numbers, name=self.name),
            "attraction.txt")
    
class ForeignExternalPurpose(TourPurpose):
    """External two-way tour purpose.

    Parameters
    ----------
        See `new_tour_purpose()`
    zone_datas : Dict
        key : str
            Model area (domestic/foreign)
        val : ZoneData
            Data used for all demand calculations
    resultdata : ResultData
        Writer object for result directory
    mtx_adjustment : dict (optional)
        Dict of matrix adjustments for testing elasticities
    basematrices_path : Path
        Path to base matrices for calculating foreign external demand
    """

    def __init__(self, specification, zone_datas, resultdata, mtx_adjustment, *args):
        attempt_calibration(specification)
        TourPurpose.__init__(
            self, specification, zone_datas, resultdata, mtx_adjustment)
        self.dest_interval = slice(
            *self.generation_zone_data.all_zone_numbers.searchsorted(
                param.purpose_areas["external"]))
        self.dest_mappings = []
        self.tour_generation = specification["tour_generation"]
        self._zone_datas = zone_datas

    @property
    def dest_zone_numbers(self):
        return self.generation_zone_data.all_zone_numbers[self.dest_interval]

    def _add_destination_impedances(self, day_imp):
        pass

    def calc_demand(self, impedance, is_last_iteration: bool) -> Iterator[Demand]:
        """Calculate purpose specific demand matrices.

        Parameters
        ----------
        impedance : dict
            Time period (aht/pt/iht/it) : dict
                Type (time/cost/dist) : dict
                    Mode (car/transit/bike/...) : numpy.ndarray
        is_last_iteration : bool
            Whether this is the final model iteration. Included to match the
            common purpose demand-calculation interface.

        Yields
        -------
        Demand
                Mode-specific demand matrix for whole day
        """
        purpose_impedance = self.transform_impedance(impedance)
        # Calculate probabilities for all access modes of the main mode
        access_mode_probs = self._calc_weighted_connection_prob(purpose_impedance)
        with omx.open_file(self.base_demand_path, "r") as matrix_file:
            base_matrices = {
                mode: numpy.array(matrix_file[mode]).clip(0.000001, None)
                for mode in self.intermodals
            }
            omx_zone_numbers = matrix_file.mapping("zone_number")
        for main_mode in self.intermodals:
            foreign_ext_mtx = self.calc_mode_demand(
                main_mode, base_matrices[main_mode], omx_zone_numbers)
            for access_mode, probs in access_mode_probs[main_mode].items():
                access_mode_mtx = foreign_ext_mtx * probs.T
                self._aggregate_results(access_mode, access_mode_mtx)
                yield Demand(self, access_mode, access_mode_mtx)
            log.info(f"Demand calculated for {self.name}")

    def calc_mode_demand(
            self, mode: str, base_matrix: numpy.ndarray,
            omx_zone_numbers) -> numpy.ndarray:
        """Calculate a foreign external passenger matrix for a mode."""
        generation = pandas.Series(self.tour_generation[mode])
        zone_data = self._zone_datas["domestic"].get_foreign_external_data()
        production = (generation * zone_data).sum(1) + 0.001
        demand = fratar(production, base_matrix.sum(0), base_matrix)

        desired_dest_zones = self.generation_zone_data.all_zone_numbers[
            self.dest_interval]
        new_demand = numpy.zeros((demand.shape[0], len(desired_dest_zones)))
        index_by_zone = {index: int(zone) for index, zone in omx_zone_numbers.items()}
        for column, zone in enumerate(desired_dest_zones):
            source_column = index_by_zone.get(int(zone))
            if source_column is not None:
                new_demand[:, column] = demand[:, source_column]
        new_demand[new_demand < 0.0001] = 0
        return new_demand

class ExternalPurpose:
    """Purpose descriptor for externally supplied traffic matrices."""

    def __init__(self, zone_numbers: numpy.ndarray):
        self.name = "external"
        self.demand_share = demand_share["external"]
        bounds = slice(*zone_numbers.searchsorted(param.purpose_areas["all"]))
        self.bounds = bounds
        self.dest_interval = bounds
        self.sec_dest_rates = {}

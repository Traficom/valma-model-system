
import pandas as pd
import numpy as np
from collections import defaultdict
from tables.exceptions import NoSuchNodeError

from analytics.scenario_data import ScenarioData
from analytics.readers import read_zonedata
from parameters.assignment import volume_factors, car_occupancy, long_trip_distance

class ScenarioComparison(object):
    """Container for comparing two model scenarios.

    Provides methods and properties to compare results between a base (do-nothing) scenario
    and a project scenario, including absolute and percentage differences for various indicators.

    Args:
        scenario0 (ScenarioData): Scenario results of do-nothing scenario.
        scenario1 (ScenarioData): Scenario results of project scenario.

    Methods:
        travel_times(time_period, mtx_type, ass_class, origin_zone): Compare travel times between scenarios.

    Properties:
        cba_gains: Cost-benefit analysis gains.
        accessibility_abs: Absolute difference in accessibility.
        generation_by_mode_abs: Absolute difference in trip generation by mode.
        attraction_by_mode_abs: Absolute difference in trip attraction by mode.
        trips_by_mode_abs: Absolute difference in total trips by mode.
        generation_by_purpose_abs: Absolute difference in trip generation by purpose.
        attraction_by_purpose_abs: Absolute difference in trip attraction by purpose.
        trips_by_purpose_abs: Absolute difference in total trips by purpose.
        generation_by_mode_percentage: Percentage change in trip generation by mode.
        attraction_by_mode_percentage: Percentage change in trip attraction by mode.
        trips_by_mode_percentage: Percentage change in total trips by mode.
        generation_by_purpose_percentage: Percentage change in trip generation by purpose.
        attraction_by_purpose_percentage: Percentage change in trip attraction by purpose.
        trips_by_purpose_percentage: Percentage change in total trips by purpose.
    """
    def __init__(self, scenario0: ScenarioData, scenario1: ScenarioData):
        
        self.scenario0 = scenario0
        self.scenario1 = scenario1
        self.zones = scenario0.zones
        self.zone_ids = scenario0.zone_ids

    def _get_resultdata(self, file_name):
        """
        Load and process result data for zones from file.

        Args:
            file_name (str): Name of the result file to load.

        Returns:
            pd.DataFrame: Processed DataFrame with combined car mode.
        """
        data = read_zonedata(self.scenario1.result_data_path / file_name).set_index("analysis_zone_id")
        data = data.loc[data.index.isin(self.scenario1.zone_ids)]
        # Combine car mode
        car_columns = [col for col in data.columns if "icev" in col]
        data["icev"] = data[car_columns].sum(axis=1)
        data = data.drop(car_columns, axis=1)
        return data
    
    @property
    def accessibility_abs(self):
        """Absolute difference in accessibility between scenarios."""
        return self.scenario1.accessibility - self.scenario0.accessibility
    
    @property
    def generation_by_mode_abs(self):
        """Absolute difference in trip generation by mode."""
        return self.scenario1.generation_by_mode - self.scenario0.generation_by_mode
    
    @property
    def attraction_by_mode_abs(self):
        """Absolute difference in trip attraction by mode."""
        return self.scenario1.attraction_by_mode - self.scenario0.attraction_by_mode
    
    @property
    def link_volumes(self):
        data = self.scenario0.link_volumes.select_dtypes(include="geometry")
        data0 = self.scenario0.link_volumes.select_dtypes(include="number")
        data1 = self.scenario1.link_volumes.select_dtypes(include="number")
        return data.merge(data1 - data0, left_index=True, right_index=True)

    @property
    def trips_by_mode_abs(self):
        """Absolute difference in total trips by mode."""
        return self.scenario1.trips_by_mode - self.scenario0.trips_by_mode
    
    @property
    def generation_by_purpose_abs(self):
        """Absolute difference in trip generation by purpose."""
        return self.scenario1.generation_by_purpose - self.scenario0.generation_by_purpose
    
    @property
    def attraction_by_purpose_abs(self):
        """Absolute difference in trip attraction by purpose."""
        return self.scenario1.attraction_by_purpose - self.scenario0.attraction_by_purpose
    
    @property
    def trips_by_purpose_abs(self):
        """Absolute difference in total trips by purpose."""
        return self.scenario1.trips_by_purpose - self.scenario0.trips_by_purpose
    
    @property
    def generation_by_mode_percentage(self):
        """Percentage change in trip generation by mode."""
        return self.scenario1.generation_by_mode / self.scenario0.generation_by_mode - 1
    
    @property
    def attraction_by_mode_percentage(self):
        """Percentage change in trip attraction by mode."""
        return self.scenario1.attraction_by_mode / self.scenario0.attraction_by_mode - 1
    
    @property
    def trips_by_mode_percentage(self):
        """Percentage change in total trips by mode."""
        return self.scenario1.trips_by_mode / self.scenario0.trips_by_mode - 1
    
    @property
    def generation_by_purpose_percentage(self):
        """Percentage change in trip generation by purpose."""
        return self.scenario1.generation_by_purpose / self.scenario0.generation_by_purpose - 1
    
    @property
    def attraction_by_purpose_percentage(self):
        """Percentage change in trip attraction by purpose."""
        return self.scenario1.attraction_by_purpose / self.scenario0.attraction_by_purpose - 1
    
    @property
    def trips_by_purpose_percentage(self):
        """Percentage change in total trips by purpose."""
        return self.scenario1.trips_by_purpose / self.scenario0.trips_by_purpose - 1
    
    @property
    def municipality_matrix_abs(self):
        """Absolute difference in trip attraction by purpose."""
        return self.scenario1.municipality_matrix - self.scenario0.municipality_matrix
    
    def travel_times(self, time_period, mtx_type, ass_class, origin_zone):
        """
        Compare travel times between scenarios for a given origin zone.

        Args:
            time_period (str): Time period.
            mtx_type (str): Matrix type [cost/dist/time/inv_time].
            ass_class (str): Assignment class [bev/icev/phev/van/transit/bike/etc].
            origin_zone (int): Origin zone ID.

        Returns:
            pd.DataFrame: DataFrame with travel times and their difference.
        """
        data1 = self.scenario1.costs_from(time_period, mtx_type, ass_class, origin_zone)
        data0 = self.scenario0.costs_from(time_period, mtx_type, ass_class, origin_zone)
        data = data0.merge(data1, left_index=True, right_index=True, how="inner", suffixes=("0", "1"))
        data["difference"] = data["cost1"] - data["cost0"]
        return data
    
    def calc_gains(self, demand0, demand1, cost0, cost1, split=None):
        """Calculate difference in consumer surplus between scen_1 and scen_0.

        Matrices are modified in place where possible, so that only a few
        temporary zone-by-zone matrices exist at a time (koko_suomi).

        Parameters
        ----------
            demand0, demand1 : numpy.ndarray
                Demand matrices of base and project scenario
            cost0, cost1 : numpy.ndarray
                Cost matrices (time, cost, toll_cost, ...) of base and project scenario
            split : numpy.ndarray (optional)
                Boolean matrix, gains of the cells where it is True are also returned

        Returns
        -------
            numpy.ndarray
                Calculated gain for existing users per zone
            numpy.ndarray
                Calculated gain for new or evicted users per zone
            numpy.ndarray, numpy.ndarray (only if split is given)
                Existing and additional gains of the split cells per zone
        """
        gain = cost1 - cost0
        # Existing users are the demand of the scenario with less demand,
        # the change in demand is valued with the rule of half
        gains_existing = np.minimum(demand0, demand1)
        gains_existing *= gain
        gains_additional = demand1 - demand0
        np.abs(gains_additional, out=gains_additional)
        gains_additional *= gain
        gains_additional *= 0.5
        del gain
        gains = [gains_existing.sum(0), gains_additional.sum(0)]
        if split is not None:
            gains.append(np.where(split, gains_existing, 0).sum(0))
            gains.append(np.where(split, gains_additional, 0).sum(0))
        return tuple(gains)

    def calc_revenues(self, demand0, demand1, cost0, cost1):
        """Calculate difference in producer revenue between scen_1 and scen_0.

        Parameters
        ----------
            demand0, demand1 : numpy.ndarray
                Demand matrices of base and project scenario
            cost0, cost1 : numpy.ndarray
                Cost or toll_cost matrices of base and project scenario

        Returns
        -------
        numpy.ndarray
            Calculated revenue per zone
        """
        # Change in demand pays the price of the scenario with more demand,
        # demand of the scenario with less demand pays the price change
        demand_change = demand1 - demand0
        revenue = np.where(demand_change >= 0, cost1, cost0)
        revenue *= demand_change
        del demand_change
        cost_change = cost1 - cost0
        cost_change *= np.minimum(demand0, demand1)
        revenue += cost_change
        return revenue.sum(0)
    
    def cba_matrix_based(
        self, 
        assignment_modes=[
            "bev",
            "icev",
            "phev",
            "van",
            "transit",
            "bike",
            "walk",
            "airplane",
            "truck",
            "semi_trailer",
            "trailer_truck",
        ], 
        time_periods = ["aht", "pt", "iht", "it"]
    ):
        """Cost-benefit analysis gains as DataFrame.

        Car travel time gains are per person (car trips multiplied by
        car_occupancy), other gains and demand columns are per vehicle.
        Time gains are also split into short and long trips ({class}_time_short_*,
        {class}_time_long_*) by long_trip_distance of base scenario dist matrix,
        or beeline if the class has no dist matrix.

        Matrices are read one class at a time and released after use, so that
        memory use stays manageable with large zone systems (koko_suomi).
        """
        results = defaultdict(float)
        beeline, zone_numbers = self.scenario0.get_matrix("", "beeline", "all")
        # Car revenue column exists even without toll matrices, summed over time periods
        results["car_revenue"] = 0
        for time_period in time_periods:
            # For "it" time period, only process transit classes (evening assignment of valma)
            modes_to_process = ([mode for mode in assignment_modes if mode in ("transit", "airplane")]
                                if time_period == "it" else assignment_modes)
            for ass_class in modes_to_process:
                vol_fac = 1 / volume_factors[ass_class][time_period]
                # Get demand matrices
                demand0 = self.scenario0.get_matrix(time_period, "demand", ass_class)[0]
                results[f"{ass_class}_demand0"] += vol_fac * demand0.sum(0)
                demand1 = self.scenario1.get_matrix(time_period, "demand", ass_class)[0]
                results[f"{ass_class}_demand1"] += vol_fac * demand1.sum(0)
                # Long trips by base scenario distance, so both scenarios are split the same way
                try:
                    dist = self.scenario0.get_matrix(time_period, "dist", ass_class)[0]
                except NoSuchNodeError:
                    dist = beeline
                long_trips = np.asarray(dist) >= long_trip_distance
                del dist
                for mtx_type in ["dist", "time", "cost", "toll_cost"]:
                    try:
                        cost0 = self.scenario0.get_matrix(time_period, mtx_type, ass_class)[0]
                        cost1 = self.scenario1.get_matrix(time_period, mtx_type, ass_class)[0]
                    except NoSuchNodeError:
                        continue
                    # Gains are linear in demand, so long trip gains are split from the
                    # same calculation and car occupancy can be applied to the sums
                    split = long_trips if mtx_type == "time" else None
                    gains = self.calc_gains(demand0, demand1, cost0, cost1, split)
                    # Travel time is valued per person, so car passengers are included
                    occupancy = car_occupancy.get(ass_class, 1) if mtx_type == "time" else 1
                    gains_existing, gains_additional = (occupancy * g for g in gains[:2])
                    results[f"{ass_class}_{mtx_type}_existing"] += vol_fac * gains_existing
                    results[f"{ass_class}_{mtx_type}_additional"] += vol_fac * gains_additional
                    results[f"{ass_class}_{mtx_type}"] += vol_fac * (gains_existing + gains_additional)
                    if mtx_type == "time":
                        long_existing, long_additional = (occupancy * g for g in gains[2:])
                        results[f"{ass_class}_time_short_existing"] += vol_fac * (gains_existing - long_existing)
                        results[f"{ass_class}_time_short_additional"] += vol_fac * (gains_additional - long_additional)
                        results[f"{ass_class}_time_long_existing"] += vol_fac * long_existing
                        results[f"{ass_class}_time_long_additional"] += vol_fac * long_additional
                    # Revenues only for suitable classes and mtx types
                    if (ass_class in ["bev", "icev", "phev"] and mtx_type in ["toll_cost"]):
                        car_revenue = self.calc_revenues(demand0, demand1, cost0, cost1)
                        results["car_revenue"] += vol_fac * car_revenue
                    if (ass_class == "transit" and mtx_type == "cost"):
                        transit_revenue = self.calc_revenues(demand0, demand1, cost0, cost1)
                        results["transit_revenue"] += vol_fac * transit_revenue
                    del cost0, cost1, gains
                del demand0, demand1, long_trips
        return pd.DataFrame(results, zone_numbers).sort_index(axis=1)

    def cba_network_based(self):
        vehicle_km_diff = self.scenario1.vehicle_kms - self.scenario0.vehicle_kms
        transit_km_diff = self.scenario1.transit_kms - self.scenario0.transit_kms
        return vehicle_km_diff, transit_km_diff

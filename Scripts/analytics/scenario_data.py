
import pandas as pd
from pathlib import Path
from datahandling.matrixdata import MatrixData
from parameters.assignment import (
    roadclasses, custom_roadtypes, connector_link_types, transit_vehicles,
)
from analytics.readers import read_spatial, read_zonedata, read_other


def calculate_vehicle_kms(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate vehicle distance and hours by vehicle class and road type."""
    vehicle_classes = [
        "icev", "bev", "phev", "van", "bike", "truck", "semi_trailer", "trailer_truck"
    ]
    heavy_classes = {"truck", "semi_trailer", "trailer_truck"}
    custom_roadtype_numbers = {
        "motorway": 1,
        "highway": 2,
        "multi-lane": 3,
        "arterial": 4,
        "local": 5,
    }

    def road_type(link_type):
        link_class = int(link_type) % 100
        if link_class in connector_link_types:
            return 0
        if link_class in custom_roadtypes:
            return custom_roadtype_numbers[custom_roadtypes[link_class]]
        if link_class not in roadclasses:
            raise ValueError(f"vehicle kms: link type {link_type} has no road class")
        road_class = roadclasses[link_class]
        if road_class.type == "ferry":
            return 0
        return road_class.volume_delay_func

    class_results = []
    for vehicle_class in vehicle_classes:
        time_column = "truck_time_iht" if vehicle_class in heavy_classes else "car_time_iht"
        class_data = data[
            ["type", "length", time_column, f"{vehicle_class}_vrk_volume"]
        ].copy()
        class_data["class"] = vehicle_class
        class_data["road_type"] = class_data["type"].map(road_type)
        class_data["veh_km"] = class_data[f"{vehicle_class}_vrk_volume"] * class_data["length"]
        class_data["veh_hrs"] = (
            class_data[f"{vehicle_class}_vrk_volume"] * class_data[time_column] / 60
        )
        class_results.append(class_data[["class", "road_type", "veh_km", "veh_hrs"]])

    return (
        pd.concat(class_results)
        .groupby(["class", "road_type"])[["veh_km", "veh_hrs"]]
        .sum()
    )


def calculate_transit_kms(
    segments: pd.DataFrame,
    lines: pd.DataFrame,
    links: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate transit distance and time by transit vehicle type."""
    lines = lines[["id", "vehicle"]].rename(columns={"id": "line_id"})
    links = links[["id", "length"]].rename(
        columns={"id": "link_id", "length": "link_length"}
    )
    volume_columns = [f"transit_voltr_{period}" for period in ("aht", "iht", "it", "pt")]
    data = (
        segments[["line", "link", "transit_time", *volume_columns]]
        .merge(lines, left_on="line", right_on="line_id", how="left")
        .merge(links, left_on="link", right_on="link_id", how="left")
    )

    if data["vehicle"].isna().any():
        raise ValueError("Transit segments are missing a matching transit line vehicle.")

    vehicle_ids = set(data["vehicle"].astype(int))
    unknown_vehicles = sorted(vehicle_ids - transit_vehicles.keys())
    if unknown_vehicles:
        raise ValueError(
            f"Transit vehicles {unknown_vehicles} are missing from transit_vehicles.")
    data["vehicle_type"] = data["vehicle"].astype(int).map(
        lambda vehicle_id: transit_vehicles[vehicle_id]["description"])

    data["volume"] = data[volume_columns].sum(axis=1)
    if (data["link_length"].isna() & data["volume"].ne(0)).any():
        raise ValueError("Transit segments with vehicle volume are missing a matching link.")

    data["dist"] = data["volume"] * data["link_length"]
    data["time"] = data["volume"] * data["transit_time"]
    return data.groupby("vehicle_type")[["dist", "time"]].sum()


class ScenarioData(object):
    """Container for model scenario result data and utilities.

    Result properties read from disk on access and are not cached. This keeps
    results responsive to subregion changes and avoids retaining large frames.

    Args:
        scenario_name (str): Scenario name.
        submodel (str): Submodel name.
        input_data_path (str): Path to input zone data (geopackage).
        result_data_path (str): Path to scenario results.

    Methods:
        set_subregion(type, subregions): Subset zones by aggregation type and values.
        get_result_zonedata(file_name): Load result data for zones from file.
        add_shares(data, cols): Add share columns for given result columns.
        add_geometry(data): Merge geometry to a DataFrame by zone index.
        costs_from(time_period, mtx_type, ass_class, zone_id): Get cost vector from a zone.
        get_matrix(time_period, mtx_type, ass_class): Load a matrix and lookup for a scenario.

    Properties:
        accessibility: Accessibility results as DataFrame.
        car_ownership: Car ownership results as DataFrame.
        generation_by_mode: Trip generation by mode as DataFrame.
        attraction_by_mode: Trip attraction by mode as DataFrame.
        trips_by_mode: Combined generation and attraction by mode.
        generation_by_purpose: Trip generation by purpose as DataFrame.
        attraction_by_purpose: Trip attraction by purpose as DataFrame.
        trips_by_purpose: Combined generation and attraction by purpose.
        link_volumes: Network link assignment results as GeoDataFrame.
        node_volumes: Network node assignment results as GeoDataFrame.
    """
    def __init__(self, 
                 scenario_name: str, 
                 submodel: str,
                 input_data_path: str, 
                 result_data_path: str
                 ):
        self.name = scenario_name
        self.submodel = submodel
        self.input_data_path = Path(input_data_path)
        self.zonedata = read_spatial(self.input_data_path, None).set_index("zone_id")
        self.zones = self.zonedata.loc[:,["geometry"]]
        self.zone_ids = self.zonedata.index
        self.result_data_path = Path(result_data_path)
        if not self.result_data_path.is_dir():
            raise FileNotFoundError(f"Directory {self.result_data_path / self.name} does not exist.")

    def set_subregion(self, type: str, subregions: list):
        """
        Subset zones by aggregation type and values.

        Args:
            type (str): Column name in zonedata to use for subsetting (e.g., municipality, county).
            subregions (list): List of values to select in the specified column.

        Raises:
            KeyError: If the specified type is not found in zonedata columns.
        """
        try:
            column = self.zonedata[type]
        except:
            cols = list(self.zonedata.columns)
            raise KeyError(f"Subregion type not found. Available types: {cols}.")
        for subregion in subregions:
            if subregion not in column.to_list():
                print(f"Subregion {subregion} not in aggregations file.")
        self.zone_ids = self.zonedata.loc[column.isin(subregions)].index
        self.zonedata = self.zonedata.loc[self.zonedata.index.isin(self.zone_ids)]
        self.zones = self.zones.loc[self.zones.index.isin(self.zone_ids)]

    def add_shares(self, data, cols = []):
        """
        Add share columns for given result columns.

        Args:
            data (pd.DataFrame): DataFrame with result columns.
            cols (list): List of column names to calculate shares for.

        Returns:
            pd.DataFrame: DataFrame with added share columns (prefix 'sh_').
        """
        data["total"] = data[cols].sum(axis=1)
        for res in cols:
            data["sh_" + res] = (data[res] / data["total"]).fillna(0)
        return data

    def add_geometry(self, data):
        """
        Merge geometry to a DataFrame by zone index.

        Args:
            data (pd.DataFrame): DataFrame with zone index.

        Returns:
            GeoDataFrame: DataFrame merged with geometry.
        """
        return self.zones.merge(data, left_index=True, right_index=True, how="inner")

    @property
    def accessibility(self):
        """Accessibility results as DataFrame."""
        return self._get_result_zonedata("accessibility.txt")
    
    @property
    def car_ownership(self):
        """Car ownership results as DataFrame."""
        return self._get_result_zonedata("zone_car_ownership.txt")
    
    @property
    def generation_by_mode(self):
        """Trip generation by mode as DataFrame."""
        return self._get_result_zonedata("zone_generation_by_mode.txt")
    
    @property
    def attraction_by_mode(self):
        """Trip attraction by mode as DataFrame."""
        return self._get_result_zonedata("zone_attraction_by_mode.txt")
    
    @property
    def trips_by_mode(self):
        """Combined generation and attraction by mode as DataFrame."""
        return self.generation_by_mode + self.attraction_by_mode
    
    @property
    def generation_by_purpose(self):
        """Trip generation by purpose as DataFrame."""
        return self._get_result_zonedata("zone_generation_by_purpose.txt")
    
    @property
    def attraction_by_purpose(self):
        """Trip attraction by purpose as DataFrame."""
        return self._get_result_zonedata("zone_attraction_by_purpose.txt")
    
    @property
    def trips_by_purpose(self):
        """Combined generation and attraction by purpose as DataFrame."""
        return self.generation_by_purpose + self.attraction_by_purpose
    
    @property
    def aggregated_results_path(self):
        """Folder of aggregated text results of the submodel."""
        return self.result_data_path / self.name / "aggregated_results" / self.submodel

    @property
    def assignment_results_file(self):
        """GeoPackage of network assignment results of the submodel."""
        return self.result_data_path / self.name / "link_results" / f"assignment_results_{self.submodel}.gpkg"

    def _aggregated_result_file(self, file_name):
        return self.aggregated_results_path / file_name

    def _scenario_result_file(self, file_name):
        return self.result_data_path / self.name / file_name

    def _matrix_directory(self, matrix_type):
        folder = "demand_matrices" if matrix_type == "demand" else "los_matrices"
        return self.result_data_path / self.name / folder / self.submodel

    def _read_assignment_layer(self, layer_name):
        return read_spatial(self.assignment_results_file, layer_name)

    @property
    def link_volumes(self):
        """Network link assignment results as GeoDataFrame."""
        return self._read_assignment_layer("LINK")

    @property
    def node_volumes(self):
        """Network node assignment results as GeoDataFrame."""
        return self._read_assignment_layer("NODE")
    
    @property
    def municipality_matrix(self):
        data = read_other(self._aggregated_result_file("aggregated_demand_municipality.txt"))
        return data.set_index(["purpose", "mode", "orig", "dest"])
    
    def _get_result_zonedata(self, file_name):
        """
        Load result data for zones from file and subset to current zone_ids.

        Args:
            file_name (str): Name of the result file to load.

        Returns:
            pd.DataFrame: DataFrame with results for selected zones.
        """
        data = read_zonedata(self._aggregated_result_file(file_name)).set_index("analysis_zone_id")
        data = data.loc[data.index.isin(self.zone_ids)]
        return data
    
    @property
    def municipality_demand(self):
        """Municipality demand results stored in the scenario results folder."""
        return read_other(
            self._aggregated_result_file("aggregated_demand_municipality.txt")
        )

    @property
    def vehicle_kms(self):
        return calculate_vehicle_kms(self.link_volumes)

    #@property
    #def noises(self):
    #    return read_other(self.result_data_path / self.name / "aggregated_results" / self.submodel / "noise_areas.txt").set_index(["area"])

    @property
    def transit_kms(self):
        return calculate_transit_kms(
            self._read_assignment_layer("TRANSIT_SEGMENT"),
            self._read_assignment_layer("TRANSIT_LINE"),
            self._read_assignment_layer("LINK"),
        )

    def costs_from(self, time_period, mtx_type, ass_class, zone_id):
        """
        Get costs from a zone to all other zones.

        Args:
            time_period (str): Time period.
            mtx_type (str): Matrix type [cost/dist/time/inv_time].
            ass_class (str): Assignment class [bev/icev/phev/van/transit/bike/etc].
            zone_id (int): Zone id for origin zone.
        
        Returns:
            pd.DataFrame: Cost vector from zone to all other zones.
        """   
        matrix, lookup = self.get_matrix(time_period, mtx_type, ass_class)
        data = self.get_matrix(time_period, mtx_type, ass_class)
        data = pd.DataFrame({mtx_type:  matrix[lookup.index(zone_id),:]}, index=lookup)
        return data.loc[data.index.isin(self.zone_ids)]

    def get_matrix(self, time_period, mtx_type, ass_class):
        """
        Load a matrix and lookup for a scenario.

        Demand matrices are read from demand_matrices and other matrices from
        los_matrices.

        Args:
            time_period (str): Time period.
            mtx_type (str): Matrix type.
            ass_class (str): Assignment class of model.

        Returns:
            tuple: (matrix, lookup) where matrix is a numpy array and lookup is a list of zone numbers.

        Raises:
            FileNotFoundError: If the matrix file does not exist.
        """
        matrixdata = MatrixData(self._matrix_directory(mtx_type))
        with matrixdata.open(mtx_type, time_period) as matrix_file:
            matrix = matrix_file[ass_class]
            lookup = matrix_file.zone_numbers
        return matrix, lookup

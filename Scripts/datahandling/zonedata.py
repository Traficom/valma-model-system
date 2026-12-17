from __future__ import annotations
from typing import Any, List, Sequence, Union, Dict, Optional
from pathlib import Path
from collections import defaultdict
import numpy # type: ignore
import pandas
import fiona
import logging
import json

import parameters.zone as param
import utils.log as log
from datatypes.zone import Zone, ZoneAggregations, WeightedAverage
from models.logit import divide


class ZoneData:
    """Container for zone data read from input file.

    Parameters
    ----------
    data_path : Path
        File where scenario input data is found
    zone_numbers : list
        Zone numbers to compare with for validation
    zone_mapping : str
            Name of column where mapping between data zones (index)
            and assignment zones
    municipality_calibration : dict
        key : str
            Transport mode (car/bike/...)
        value : pandas.Series
            Municipality-pair calibration factors
    extra_dummies : dict
        key : str
            Name of aggregation level
        value : list
            Additional dummy variables to create
    car_dist_cost : float
        Car cost (eur) per km
    electric_car_share : dict
        key : str
            County name or "default"
        value : dict
            key : str
                Electric car type (bev/phev)
            value : float
                Share of electric cars of that type
    ----------
    """
    beeline_dist: numpy.ndarray

    def __init__(self, *args, **kwargs):
        self._init_data(*args, **kwargs)

    def _init_data(self, data_path: Path, zone_numbers: Sequence,
                 zone_mapping: str, data_type: str = "domestic_travel",
                 model_area: str = "domestic",
                 municipality_calibration: Dict[str, pandas.Series] = {},
                 extra_dummies: Dict[str, Sequence[str]] = {},
                 car_dist_cost: Optional[float] = None,
                 electric_car_share: Optional[Dict] = None,
                 result_aggs: Sequence[str] = ()):
        self._values = {}
        self.share = ShareChecker(self)
        all_zone_numbers = numpy.array(zone_numbers)
        self.all_zone_numbers = all_zone_numbers
        area = param.purpose_areas[model_area]
        self.zone_slice = slice(*all_zone_numbers.searchsorted(area))
        self.zone_numbers = pandas.Index(
            all_zone_numbers[self.zone_slice], name="analysis_zone_id")
        Zone.counter = 0
        data, mapping = read_zonedata(
            data_path, self.zone_numbers, zone_mapping, data_type, result_aggs)
        self.mapping = mapping
        demand_aggs = ["municipality", "county", "submodel", "calibration_area", "pt_authority"]
        result_aggs = [key for key in result_aggs if key in data]      
        self.demand_aggs = ZoneAggregations(data[demand_aggs])
        self.result_aggs = ZoneAggregations(data[result_aggs])
        for col in data:
            if col not in demand_aggs + result_aggs:
                if col.startswith("sh_"):
                    self.share[col] = data[col]
                else:
                    self[col] = data[col]
        self.zones = {number: Zone(number, self.demand_aggs)
            for number in self.zone_numbers}
        self.nr_zones = len(self.zone_numbers)
        self._municip_calib = municipality_calibration
        self._add_transformations(
            data, extra_dummies, car_dist_cost, electric_car_share)

    def _add_transformations(self,
                             data: pandas.DataFrame,
                             extra_dummies: Dict[str, Sequence[str]],
                             car_dist_cost: float,
                             electric_car_share: Dict):
        car_km_shares = pandas.DataFrame(electric_car_share).T.reindex(
            index=self.demand_aggs.mappings["county"].values).fillna(
                electric_car_share["default"])
        car_km_shares.index = self.zone_numbers
        self.share["sh_bev"] = car_km_shares["bev"]
        self.share["sh_phev"] = car_km_shares["phev"]
        self.share["sh_icev"] = 1 - car_km_shares.sum(axis=1)
        self.share["share_female"] = pandas.Series(
            0.5, self.zone_numbers, dtype=numpy.float32)
        self.share["share_male"] = pandas.Series(
            0.5, self.zone_numbers, dtype=numpy.float32)

        # Convert household shares to population shares
        avg_hh_size = {
            "hh1": 1,
            "hh2": 2,
            "hh3": 4.13,  # Average size of 3+ households
        }
        hh_pop = sum(avg_hh_size[hh] * self[f"sh_{hh}"] for hh in avg_hh_size)
        househoulds = 0
        for hh, avg_size in avg_hh_size.items():
            self.share[f"sh_pop_{hh}"] = divide(
                avg_size*self[f"sh_{hh}"], hh_pop)
            househoulds += self[f"sh_pop_{hh}"] * self["population"] / avg_size
        self["households"] = househoulds

        # Calculate household license shares
        self._calc_household_shares(share="sh")
        # Calculate population license shares
        self._calc_household_shares(share="sh_pop")

        self["pop_density"] = divide(data["population"], data["land_area"])
        self["log_pop_density"] = numpy.log(self["pop_density"]+1)
        self["sqrt_pop_density"] = numpy.sqrt(self["pop_density"])
        
        # Two-way intrazonal distances from building distances
        self["dist_walk"] = data["avg_intra_dist"] * 2
        self["dist_bike"] = data["avg_intra_dist"] * 2
        self["time_car"] = 2 * 60 * data["avg_intra_dist"] / 20
        self["cost_car"] = 2 * car_dist_cost * data["avg_intra_dist"]
        self["density_pop_wrk"] = divide((data["population"] + data["workplaces"]),
                                          data["land_area"])

        dummies = {
            "zone": {},
            "municipality": {},
            "county": {"Lappi"},
            "submodel": {},
            "calibration_area": {},
            "pt_authority": {"HSL", "Oulu", "Tampere", "Turku"}
        }
        for division_type in dummies:
            dummies[division_type].update(extra_dummies.get(division_type, []))
            for dummy in dummies[division_type]:
                self[dummy] = self.dummy(division_type, dummy)

    def _calc_household_shares(self, share: str = "sh"):
        """Calculate household adult, childen and license shares.

        Parameters
        ----------
        share : str
            Whether to calculate household ("sh") or population ("sh_pop")
            shares
        """
        # Calculate household adult number share (as shares of household population)
        avg_two_adult_share = {
            "hh2": 0.979,
            "hh3": 0.977,
        }
        self.share['singles_no_children'] = self[f"{share}_hh1"]
        self.share['singles_children'] = sum(
            (1-avg_two_adult_share[hh]) * self[f"{share}_{hh}"]
            for hh in avg_two_adult_share)
        self.share['couples_no_children'] = avg_two_adult_share["hh2"] * self[f"{share}_hh2"]
        self.share['couples_children'] = avg_two_adult_share["hh3"] * self[f"{share}_hh3"]
        self.share['couples'] = self['couples_no_children'] + self['couples_children']
        self.share['singles'] = self['singles_no_children'] + self['singles_children']

        # Simple combinatorial household license share calculations assuming
        # no correlation between license distribution in population and
        # household size.
        # They represent
        # - shares of households ("sh") or
        # - shares of population living in households ("sh_pop"),
        # with given number of *adults* and licenses.
        sh_lic = self["sh_adult_license"]
        self.share[f"{share}_adults1_lic1"] = sh_lic * self['singles']
        self.share[f"{share}_adults2_lic1"] = 2 * sh_lic * (1-sh_lic) * self['couples']
        self.share[f"{share}_adults2_lic2"] = sh_lic**2 * self['couples']

        if share == "sh_pop":
            # Share of population in 1-adult households that
            # have / do not have children
            self.share["sh_hh_1_adult_children"] = divide(
                self['singles_children'], self['singles'])
            self.share["sh_hh_1_adult_no_children"] = divide(
                self['singles_no_children'], self['singles'])
            # Share of population in 2-adult households that
            # have / do not have children
            self.share["sh_hh_2_adults_children"] = divide(
                self['couples_children'], self['couples'])
            self.share["sh_hh_2_adults_no_children"] = divide(
                self['couples_no_children'], self['couples'])

    def dummy(self, division_type, name, bounds=slice(None)):
        if division_type == "zone":
            dummy = pandas.Series(
                self.zone_numbers == int(name), self.zone_numbers)
        else:
            dummy = self.demand_aggs.mappings[division_type][bounds] == name
        if not dummy.any():
            log.warn(f"Dummy variable {name} not found in {division_type}")
        return dummy

    @property
    def zone_values(self):
        return {key: val for key, val in self._values.items()
            if isinstance(val, pandas.Series)}

    def __setitem__(self, key: str, data: pandas.Series):
        try:
            if not numpy.isfinite(data).all():
                for (i, val) in data.items():
                    if not numpy.isfinite(val):
                        msg = "{} for zone {} is not a finite number".format(
                            key, i).capitalize()
                        log.error(msg)
                        raise ValueError(msg)
        except TypeError:
            for (i, val) in data.items():
                try:
                    float(val)
                except ValueError:
                    msg = "{} for zone {} is not a number".format(
                        key, i).capitalize()
                    log.error(msg)
                    raise TypeError(msg)
            msg = "{} could not be read".format(key).capitalize()
            log.error(msg)
            raise TypeError(msg)
        if (data < 0).any():
            for (i, val) in data.items():
                if val < 0:
                    msg = "{} ({}) for zone {} is negative".format(
                        key, val, i).capitalize()
                    log.error(msg)
                    raise ValueError(msg)
        self._values[key] = data.astype(numpy.float32)

    def zone_index(self, 
                   zone_number: int) -> int:
        """Get index of given zone number.

        Parameters
        ----------
        zone_number : int
            The zone number to look up
        
        Returns
        -------
        int
            Index of zone number
        """
        return self.zones[zone_number].index
    
    def get_foreign_external_data(self) -> pandas.DataFrame:
        """Get zone data for foreign external passenger traffic calculation.
        Returns
        -------
        pandas DataFrame
            Zone data for foreign external passenger traffic calculation
        """
        variables = (
            "population",
        )
        data = {k: self._values[k] for k in variables}
        return pandas.DataFrame(data)

    def __getitem__(self, key: str) -> Union[pandas.Series, numpy.ndarray]:
        try:
            return self._values[key]
        except KeyError as err:
            keyl: List[str] = key.split('*')
            mun_idx = self.demand_aggs.mappings["municipality"].to_numpy()
            if (len(keyl) == 2):
                # If parameter is two-fold, they will be multiplied
                return numpy.asarray(self[keyl[0]]) * numpy.asarray(self[keyl[1]])
            elif "within_zone" in key:
                mtx = numpy.zeros(
                    (self.nr_zones, self.nr_zones), dtype=numpy.float32)
                numpy.fill_diagonal(mtx, numpy.inf if "inf" in key else 1.0)
                return mtx
            elif key == "within_municipality":
                # Create matrix with True if origin and destination
                # is in same municipality
                return mun_idx[:, numpy.newaxis] == mun_idx
            elif key == "outside_municipality":
                return mun_idx[:, numpy.newaxis] != mun_idx
            elif "beeline" in key:
                mtx = self.beeline_dist[self.zone_slice, self.zone_slice]
                try:  # If key contains km interval (e.g., "beeline_10_100_km")
                    _, lower, upper, _ = key.split('_')
                except ValueError:
                    return mtx
                else:
                    return (mtx > int(lower)) & (mtx <= int(upper))
            elif key.startswith("municipality_calibration_"):
                try:
                    # Try to find mode-specific calibration matrix
                    # (mode name may contain underscores, e.g. car_driver)
                    calib = self._municip_calib[
                        key.removeprefix("municipality_calibration_")]
                except KeyError:
                    return 0
                else:
                    return calib.unstack("attraction").reindex(
                        index=mun_idx, columns=mun_idx, fill_value=0.0
                    ).to_numpy(numpy.float32)
            else:
                raise KeyError(err)

    @property
    def is_in_submodel(self) -> pandas.Series:
        """Boolean mapping of zones, whether in proper sub-model area."""
        mapping = self.demand_aggs.mappings["submodel"]
        submodels = mapping.drop_duplicates()
        for submodel in submodels:
            if submodel is None:
                continue
            if self.mapping.name == submodel.lower().replace('-', '_'):
                return mapping == submodel
        else:
            return pandas.Series(True, self.zone_numbers)


class FreightZoneData(ZoneData):
    """Container for freight zone data read from input file.

    Parameters
    ----------
    data_path : Path
        File where scenario input data is found
    zone_numbers : list
        Zone numbers to compare with for validation
    zone_mapping : str
            Name of column where mapping between data zones (index)
            and assignment zones
    """
    def __init__(self, *args, **kwargs):
        ZoneData._init_data(self, *args, **kwargs, data_type="freight")

    def _add_transformations(self, *args, **kwargs):
        pass


class ShareChecker:
    def __init__(self, data):
        self.data = data

    def __setitem__(self, key, data):
        if (data > 1.02).any():
            for (i, val) in data.items():
                if val > 1.02:
                    msg = "{} ({}) for zone {} is larger than one".format(
                        key, val, i).capitalize()
                    log.error(msg)
                    raise ValueError(msg)
        self.data[key] = data


def read_zonedata(path: Path,
                  zone_numbers: numpy.ndarray,
                  zone_mapping_name: str,
                  data_type: str = "trips",
                  result_aggs: Sequence[str] = ()):
    """Read zone data from space-separated file.

    Parameters
    ----------
    path : Path
        Path to the .gpkg file
    zone_numbers : ndarray
        Zone numbers to compare with for validation
    zone_mapping_name : str
        Name of column where mapping between data zones (index)
        and assignment zones
    data_type : str (optional)
        Type of data to read (trips or freight)

    Returns
    -------
    pandas.DataFrame
        Zone data
    pandas.Series
        Mapping between zones in zone-data file and in network
    """
    if not path.exists():
        msg = f"Path {path} not found."
        raise NameError(msg)
    logging.getLogger("fiona").setLevel(logging.ERROR)
    if len(fiona.listlayers(path)) > 1:
        msg = f"Multiple layers found in file {path}"
        log.error(msg)
        raise TypeError(msg)
    with fiona.open(path, ignore_geometry=True) as colxn:
        data = pandas.DataFrame(
            [record["properties"] for record in colxn],
            columns=list(colxn.schema["properties"]))
    for key in result_aggs:
        if key not in data:
            log.warn(
                f"Requested aggregation {key} not found from zonedata")
            continue
        unique_values = data[key].nunique()
        if unique_values > 500:
            log.warn(f"Skip aggregation {key} with >500 unique values")
            data.drop(columns=key, inplace=True)
    data.set_index("zone_id", inplace=True)
    if data.index.hasnans:
        msg = "Row with only spaces or tabs in file {}".format(path)
        log.error(msg)
        raise IndexError(msg)
    if data.index.has_duplicates:
        raise IndexError("Index in file {} has duplicates".format(path))
    if not data.index.is_monotonic_increasing:
        data.sort_index(inplace=True)
        log.warn("File {} is not sorted in ascending order".format(path))
    zone_mapping = data[zone_mapping_name]
    zone_variables: dict = json.loads(
        (Path(__file__).parent / "zone_variables.json").read_text("utf-8")
    )[data_type]
    aggs = {}
    shares: Dict[str, Dict[str, List[str]]] = {}
    optional_agg = [key for key in result_aggs if key in data]
    zone_variables["first"].extend(optional_agg)
    for func, cols in zone_variables.items():
        for col in cols:
            try:
                total = col["total"]
            except TypeError:
                aggs[col] = func
            else:
                aggs[total] = func
                wa = WeightedAverage(data[total])
                shares[total] = defaultdict(list)
                for share in col["shares"]:
                    aggs[share] = wa.avg
                    shares[total][share.split('_')[1]].append(share)
    data = data.groupby(zone_mapping_name).agg(aggs)
    data.index = data.index.astype(int)
    data.index.name = "analysis_zone_id"
    data = data.loc[zone_numbers[0]:zone_numbers[-1]]
    if data.index.size != zone_numbers.size or (data.index != zone_numbers).any():
        for i in data.index:
            if int(i) not in zone_numbers:
                msg = (f"Zone number {i} from mapping {zone_mapping_name} "
                       + f"in file {path} not found in network")
                log.error(msg)
                raise IndexError(msg)
        for i in zone_numbers:
            if i not in data.index:
                msg = (f"Zone number {i} not found in mapping "
                       + f"{zone_mapping_name} in file {path}")
                log.error(msg)
                raise IndexError(msg)
        msg = "Zone numbers did not match for file {}".format(path)
        log.error(msg)
        raise IndexError(msg)
    for total in shares:
        for share_type, type_shares in shares[total].items():
            for share in type_shares:
                data[share.replace("sh_", "")] = data[share] * data[total]
            if len(type_shares[0].split('_')) == 4:
                # Example: Sum sh_age_7_17 .. sh_age_65_99 in sh_age_7_99
                total_interval = "sh_{}_{}_{}".format(
                    share_type, type_shares[0].split('_')[2],
                    type_shares[-1].split('_')[3])
            else:
                total_interval = f"sh_{share_type}_all"
            data[total_interval] = data[type_shares].sum(axis="columns")
    return data, zone_mapping

### ASSIGNMENT PARAMETERS ###

from collections import namedtuple
from typing import Dict, List, Union
RoadClass = namedtuple(
    "RoadClass",
    (
        "type", "num_lanes", "volume_delay_func", "lane_capacity",
        "free_flow_speed", "bus_delay",
    ))
# Code derived from three-digit link type xyz, where yz is the road class code
roadclasses = {
    1: RoadClass("motorway", "<3", 1, 2100, 113, 0.265),
    2: RoadClass("motorway", "<3", 1, 2100, 113, 0.265),
    3: RoadClass("motorway", ">=3", 1, 1900, 113, 0.265),
    4: RoadClass("motorway", "<3", 1, 2000, 97, 0.309),
    5: RoadClass("motorway", ">=3", 1, 1800, 97, 0.309),
    6: RoadClass("motorway", "<3", 1, 2000, 81, 0.370),
    7: RoadClass("motorway", ">=3", 1, 1800, 81, 0.370),
    8: RoadClass("highway", "any", 2, 1900, 97, 0.309),
    9: RoadClass("highway", "any", 2, 1700, 97, 0.309),
    10: RoadClass("highway", "any", 2, 1900, 90, 0.309),
    11: RoadClass("highway", "any", 2, 1700, 90, 0.309),
    12: RoadClass("highway", "any", 2, 1850, 81, 0.370),
    13: RoadClass("highway", "any", 2, 1650, 81, 0.370),
    14: RoadClass("highway", "any", 2, 1600, 73, 0.411),
    15: RoadClass("highway", "any", 2, 1500, 73, 0.411),
    16: RoadClass("highway", "any", 2, 1600, 63, 0.556),
    17: RoadClass("highway", "any", 2, 1400, 63, 0.556),
    18: RoadClass("multi-lane", "any", 3, 1400, 97, 0.309),
    19: RoadClass("multi-lane", "any", 3, 1400, 90, 0.309),
    20: RoadClass("multi-lane", "any", 3, 1350, 81, 0.370),
    21: RoadClass("multi-lane", "any", 3, 1200, 58, 0.492),
    22: RoadClass("multi-lane", "any", 3, 1100, 73, 0.492),
    23: RoadClass("multi-lane", "any", 3, 1250, 54, 0.556),
    24: RoadClass("multi-lane", "any", 3, 1100, 63, 0.492),
    25: RoadClass("arterial", "any", 4, 1150, 48, 0.625),
    26: RoadClass("arterial", "any", 4, 1050, 48, 0.625),
    27: RoadClass("arterial", "any", 4, 1000, 44, 0.682),
    28: RoadClass("arterial", "any", 4, 1000, 41, 0.732),
    29: RoadClass("arterial", "any", 4, 900, 41, 0.732),
    30: RoadClass("collector", "any", 5, 900, 48, 0.625),
    31: RoadClass("collector", "any", 5, 900, 41, 0.732),
    32: RoadClass("collector", "any", 5, 900, 36, 0.833),
    33: RoadClass("collector", "any", 5, 750, 36, 0.833),
    34: RoadClass("collector", "any", 5, 600, 36, 0.732),
    35: RoadClass("local", "any", 5, 700, 30, 1.000),
    36: RoadClass("local", "any", 5, 600, 25, 1.000),
    37: RoadClass("local", "any", 5, 550, 20, 1.000),
    38: RoadClass("local", "any", 5, 500, 18, 1.304),
    39: RoadClass("local", "any", 5, 700, 20, 1.304),
    40: RoadClass("local", "any", 5, 600, 15, 1.304),
    41: RoadClass("local", "any", 5, 500, 12, 1.304),
    44: RoadClass("ferry", "any", 11, 500, 20, 1.000),
}
traffic_light_capacity_factor = 0.9
traffic_light_speed_factor = 0.85
connector_link_types = (84, 85, 86, 87, 88, 98, 99)
connector = RoadClass("connector", "any", 99, 0, 50, 0)
roadclasses.update({linktype: connector for linktype in connector_link_types})
custom_roadtypes = {
    91: "motorway",
    92: "highway",
    93: "multi-lane",
    94: "arterial",
    95: "local",
}
railtypes = {
    2: "tram",
    3: "metro",
    4: "train",
    5: "tram",
    6: "tram",
}
# Transit delay function ids
transit_delay_funcs = {
    ("bus", "bge"): {
        "no_buslane": 1,
        "buslane": 2,
    },
    ("rail", "rjmwtpl"): {
        "aht": 6,
        "pt": 6,
        "iht": 6,
        "it": 6,
        "vrk": 6,
    },
    ("freight", "PDCGJROLW"): {
        "aht": 6,
        "pt": 6,
        "iht": 6,
        "it": 6,
        "vrk": 6,
    },
}
vdf_temp = ("(put(60/ul2)*(1+{}*put((volau+volad)/{})/"
            + "(ul1-get(2))))*(get(2).le.put(ul1*{}))*length+(get(2).gt."
            + "get(3))*({}*get(1)*length+{}*(get(2)-get(3))*length)")
buslane = "((lanes-1).max.0.8)"
volume_delay_funcs = {
    # Car functions
    "fd1": vdf_temp.format(0.02, "lanes", 0.975, 1.78, 0.0075),
    "fd2": vdf_temp.format(0.09, "lanes", 0.935, 2.29, 0.0085),
    "fd3": vdf_temp.format(0.10, "lanes", 0.915, 2.08, 0.0110),
    "fd4": vdf_temp.format(0.20, "lanes", 0.870, 2.34, 0.0140),
    "fd5": vdf_temp.format(0.30, "lanes", 0.810, 2.28, 0.0170),
    "fd6": vdf_temp.format(0.02, buslane, 0.975, 1.78, 0.0075),
    "fd7": vdf_temp.format(0.09, buslane, 0.935, 2.29, 0.0085),
    "fd8": vdf_temp.format(0.10, buslane, 0.915, 2.08, 0.0110),
    "fd9": vdf_temp.format(0.20, buslane, 0.870, 2.34, 0.0140),
    "fd10": vdf_temp.format(0.3, buslane, 0.810, 2.28, 0.0170),
    "fd11": "length*(60/ul2)+el1",
    "fd90": "length*(60/ul2)",
    "fd91": "length*(60/ul2)",
    "fd97": "length*(60/5)",
    "fd99": "length*(60/ul2)",
    # Bike functions
    "fd70": "length*(60/19)",
    "fd71": "length*(60/17)",
    "fd72": "length*(60/17)",
    "fd73": "length*(60/16)",
    "fd74": "length*(60/15)",
    "fd75": "length*(60/15)",
    "fd76": "length*(60/12)",
    "fd77": "length*(60/10)",
    "fd78": "length*(60/12)",
    "fd98": "length*(60/12)",
    # Transit functions
    ## Bus, no bus lane, max speed set to 100 km/h
    "ft01": "timau.max.(length*0.6)",
    ## Bus on bus lane
    "ft02": "length*(60/ul2)",
    ## Tram aht
    "ft03": "(length / (int(ul1 / 10000))) * 60",
    ## Tram pt
    "ft04": "(length / ((int(ul1 / 100)) .mod. 100)) * 60",
    ## Tram iht
    "ft05": "(length / (ul1 .mod. 100)) * 60",
    ## Train functions
    "ft6": "us1",
    ## Escape function, speed 40 km/h
    "ft7": "length/(40/60)",
}
walk_speed = 5
# Network fields defining whether transit mode stops at node
stop_codes = {
    't': "#transit_stop_t",
    'p': "#transit_stop_p",
    'b': "#transit_stop_b",
    'g': "#transit_stop_g",
    'e': "#transit_stop_e",
}
# Default bus stop dwell time in minutes
bus_dwell_time = {
    'b': 0.4,
    'g': 0.4,
    'e': 0.4,
}
# Performance settings
performance_settings = {
    "number_of_processors": "max",
    "network_acceleration": True,
    "u_turns_allowed": True,
}
bike_performance_settings = {
    "number_of_processors": "max",
    "network_acceleration": False,
    "u_turns_allowed": False,
}
congested_time_weight = 1.5
freight_terminal_cost = {
    "freight_train": 5000,
    "timber_train": 5000,
    "ship": 40000,
}
# Headway standard deviation function parameters for different transit modes
headway_sd_func = {
    'b': {
        "asc": 2.164,
        "ctime": 0.078,
        "cspeed": -0.028,
    },
    'g':  {
        "asc": 2.127,
        "ctime": 0.034,
        "cspeed": -0.021,
    },
    't':  {
        "asc": 1.442,
        "ctime": 0.060,
        "cspeed": -0.039,
    },
    'p':  {
        "asc": 1.442,
        "ctime": 0.034,
        "cspeed": -0.039,
    },
}
stopping_criteria = {
    "fine": {
        # Stopping criteria for last traffic assignment
        "max_iterations": 400,
        "relative_gap": 0.00001,
        "best_relative_gap": 0.001,
        "normalized_gap": 0.0005,
    },
    "coarse": {
        # Stopping criteria for traffic assignment in loop
        "max_iterations": 200,
        "relative_gap": 0.0001,
        "best_relative_gap": 0.01,
        "normalized_gap": 0.005,
    },
}
in_vehicle_weight = {
    '1': 1, # Bus
    '2': 0.8, # Tram
    '3': 0.8, # Long-distance train
    '4': 0.8, # Metro
    '5': 1, # Ferry
    '6': 1, # Airplane
    '7': 0.8, # Light rail
    '8': 1, # Long distance bus
    '9': 1, # Local train
    '10': 1, # Trunk bus
    '11': 1, # Regional train
    '12': 1, # Railbus
    '13': 1, # Long-distance day Ferry
    '14': 1, # Long-distance night Ferry
}
# Boarding penalties for different transit modes
boarding_penalty = {
    'b': 5, # Bus
    'e': 5, # Coach bus
    'g': 3, # Trunk bus
    't': 0, # Tram
    'p': 0, # Light rail
    'm': 0, # Metro
    'w': 0, # Ferry
    'd': 5, # Long-distance ferry
    'r': 0, # Commuter train
    'j': 0, # Long-distance train
    'l': 0, # Airplane
}
long_dist_boarding_penalty = {
    'b': 5, # Bus
    'e': 25, # Coach bus
    'g': 3, # Trunk bus
    't': 0, # Tram
    'p': 0, # Light rail
    'm': 0, # Metro
    'w': 0, # Ferry
    'd': 25, # Long-distance ferry
    'r': 0, # Commuter train
    'j': 25, # Long-distance train
    'l': 25, # Airplane
}
transfer_penalty = 10
extra_waiting_time = {
    "penalty": "@wait_time_dev",
    "perception_factor": 3.5
}
first_headway_fraction = 0.3
standard_headway_fraction = 0.5
waiting_time_perception_factor = 1.5
aux_time_perception_factor = 1.75
aux_time_perception_factor_long = 2.5
aux_time_perception_factor_car = 7.5
aux_time_perception_factor_truck = 30
# Factors for 24-h expansion of volumes
# TODO: Trucks and vans
volume_factors = {
    "icev": {
        "aht": 0.436,
        "pt": 0.098,
        "iht": 0.375,
        "it": 0.3,
        "vrk": 1.0,
    },
    "bev": {
        "aht": 0.436,
        "pt": 0.098,
        "iht": 0.375,
        "it": 0.3,
        "vrk": 1.0,
    },
    "phev": {
        "aht": 0.436,
        "pt": 0.098,
        "iht": 0.375,
        "it": 0.3,
        "vrk": 1.0,
    },
    "transit": {
        "aht": 0.519,
        "pt": 0.167,
        "iht": 0.406,
        "it": 0.237,
        "vrk": 1.0,
    },
    "airplane": {
        "aht": 0.519,
        "pt": 0.167,
        "iht": 0.406,
        "it": 0.237,
        "vrk": 1.0,
    },
    "bike": {
        "aht": 0.552,
        "pt": 0.110,
        "iht": 0.353,
        "it": 0.3,
        "vrk": 1.0,
    },
    "walk": {
        "aht": 0.535,
        "pt": 0.119,
        "iht": 0.328,
        "it": 0.3,
        "vrk": 1.0,
    },
    "trailer_truck": {
        "aht": 0.3,
        "pt": 0.1,
        "iht": 0.3,
        "it": 0.3,
        "vrk": 1.0,
    },
    "semi_trailer": {
        "aht": 0.3,
        "pt": 0.1,
        "iht": 0.3,
        "it": 0.3,
        "vrk": 1.0,
    },
    "truck": {
        "aht": 0.3,
        "pt": 0.1,
        "iht": 0.3,
        "it": 0.3,
        "vrk": 1.0,
    },
    "van": {
        "aht": 0.3,
        "pt": 0.1,
        "iht": 0.3,
        "it": 0.3,
        "vrk": 1.0,
    },
    "bus": {
        "aht": 0.546,
        "pt": 0.167,
        "iht": 0.404,
        "it": 0.238,
        "vrk": 1.0,
    },
    "airplane_car_access": {
        "vrk": 1.0,
    },
    "transit_car_access": {
        "vrk": 1.0,
    },
    "transit_taxi_access": {
        "vrk": 1.0,
    },
    "airplane_car_egress": {
        "vrk": 1.0,
    },
    "transit_car_egress": {
        "vrk": 1.0,
    },
    "transit_taxi_egress": {
        "vrk": 1.0,
    },
}
volume_factors["aux_transit"] = volume_factors["transit"]

# Average car occupancy (persons/car) for converting car trips into person trips
# in travel time gains. Costs stay per vehicle.
# Car classes are not split by purpose, so the average of all trips is used
# (VJ 81/2024 table 28, national travel survey HLT 2021). The CBA template divides
# the car value of time 11.97 EUR/h/car (VO 44/2024 table 10) by the same 1.62
# (Matka-aika column BG), so change both together.
car_occupancy = {
    "bev": 1.62,
    "icev": 1.62,
    "phev": 1.62,
}

# Trips at least this long (km) are valued with long-distance unit values in time gains.
# Distance is the base scenario dist matrix of the class, or beeline if there is none.
long_trip_distance = 100

transit_vehicles = {
    1: {"description": "Bus", "mode": "b"},
    2: {"description": "Tram", "mode": "t"},
    3: {"description": "Train", "mode": "j"},
    4: {"description": "Metro", "mode": "m"},
    5: {"description": "Ferry", "mode": "w"},
    6: {"description": "Plane", "mode": "l"},
    7: {"description": "Light_rail", "mode": "p"},
    8: {"description": "Long_d_bus", "mode": "e"},
    9: {"description": "Local_trai", "mode": "r"},
    10: {"description": "BRT", "mode": "g"},
    11: {"description": "VR_commute", "mode": "j"},
    12: {"description": "Railbus", "mode": "j"},
    13: {"description": "Long_d_nig", "mode": "d"},
    14: {"description": "Long_d_day", "mode": "d"},
    20: {"description": "Domestic_v", "mode": "W"},
    21: {"description": "Container_", "mode": "C"},
    22: {"description": "General_ca", "mode": "G"},
    23: {"description": "LNG_carrie", "mode": "L"},
    24: {"description": "Oil_tanker", "mode": "O"},
    25: {"description": "Product_ta", "mode": "P"},
    26: {"description": "Roro_vesse", "mode": "R"},
    30: {"description": "f_train_d", "mode": "D"},
    31: {"description": "f_train_e", "mode": "J"},
}

# Factor for converting weekday traffic into yearly day average
years_average_day_factor = 0.85
# Factor for converting day traffic into 7:00-22:00 traffic
share_7_22_of_day = 0.9
# Factors for expanding truck demand to account for missing transports
truck_expansion_factors = {
    "truck": 1.88,
    "semi_trailer": 1.1,
    "trailer_truck": 1.37,
}
# Effective headway as function of actual headway
effective_headway = {
    (0, 10): lambda x: 1.1*x,
    (10, 30): lambda x: 11 + 0.9*x,
    (30, 60): lambda x: 29 + 0.5*x,
    (60, 120): lambda x: 44 + 0.3*x,
    (120, float("inf")): lambda x: 62 + 0.2*x,
}
effective_headway_ld = {
    (0, 60): lambda x: 0.5*x,
    (60, float("inf")): lambda x: 30 + 0.3*x,
}

### ASSIGNMENT REFERENCES ###
time_periods = {
    "aht": "AssignmentPeriod",
    "pt": "OffPeakPeriod",
    "iht": "AssignmentPeriod",
    "it": "TransitAssignmentPeriod",
}
car_classes = (
    "icev",
    "bev",
    "phev",
)
car_and_van_classes = car_classes + ("van",)
private_classes = car_and_van_classes + ("bike",)
car_access_classes = (
    "transit_car_access",
    "transit_taxi_access",
    "airplane_car_access",
)
car_egress_classes = (
    "transit_car_egress",
    "transit_taxi_egress",
    "airplane_car_egress",
)
mixed_mode_classes = car_access_classes + car_egress_classes
long_dist_simple_classes = (
    "airplane",
)
long_distance_transit_classes = (mixed_mode_classes
                                 + long_dist_simple_classes)
local_transit_classes = (
    "transit",
)
simple_transit_classes = local_transit_classes + long_dist_simple_classes
transit_classes = simple_transit_classes + mixed_mode_classes
truck_classes = (
    "truck",
    "semi_trailer",
    "trailer_truck",
)
truck_fleet = {
    "truck": "truck",
    "truck_ev": "truck",
    "truck_2n": "truck",
    "truck_2n_ev": "truck",
    "semi_trailer": "semi_trailer",
    "semi_trailer_ev": "semi_trailer",
    "trailer_truck": "trailer_truck",
    "trailer_truck_ev": "trailer_truck",
    "trailer_truck_76t": "trailer_truck",
    "trailer_truck_76ev": "trailer_truck"
}
simple_transport_classes = (private_classes
                            + simple_transit_classes
                            + truck_classes)
transport_classes = simple_transport_classes + mixed_mode_classes
intermodals = {
    "transit": ["transit_car_access", "transit_taxi_access", "transit_taxi_egress"],
    "airplane": ["airplane_car_access", "airplane_car_egress"],
}
main_mode = 'h'
bike_mode = 'f'
assignment_modes = {
    "icev": 'c',
    "bev": 'c',
    "phev": 'c',
    "trailer_truck": 'y',
    "semi_trailer": 'y',
    "truck": 'k',
    "van": 'v',
    "truck_ev": "k",
    "truck_2n": "k",
    "truck_2n_ev": "k",
    "semi_trailer_ev": "y",
    "trailer_truck_ev": "y",
    "trailer_truck_76t": "y",
    "trailer_truck_76ev": "y"
}
local_transit_modes = [
    'b',
    'g',
    'm',
    'p',
    'r',
    't',
    'w',
    'e',
]
long_dist_transit_modes = {
    "transit": ['e', 'j', 'd'],
    "airplane": ['l'],
    "transit_car_access": ['j', 'd'],
    "transit_taxi_access": ['e', 'j', 'd'],
    "airplane_car_access": ['l'],
    "transit_car_egress": ['j', 'd'],
    "transit_taxi_egress": ['e', 'j', 'd'],
    "airplane_car_egress": ['l'],
}
long_dist_terminal_modes = {
    'l', 'j', 'd'
}
aux_modes = [
    'a'
]
park_and_ride_mode = 'u'
terminal_modes = {
    "freight_train": 'F',
    "timber_train": 'T',
    "ship": 'F',
}
freight_modes = {
    "freight_train": {
        'D': "diesel_train",
        'J': "electric_train",
    },
    "timber_train": {
        'D': "diesel_train",
        'J': "electric_train",
    },
    "ship": {
        'W': "domestic_vessel",
    },
}
terminal_change_attrs = {
    'D': "@d_train_term_cost",
    'J': "@e_train_term_cost",
    'W': "@ship_term_cost",
}
freight_marine_modes = {
    "container_ship": {
        "C": "@container_ship"
    },
    "general_cargo": {
        "G": "@general_cargo"
    },
    "lng_carrier": {
        "L": "@lng_carrier"
    },
    "oil_tanker": {
        "O": "@oil_tanker"
    },
    "product_tanker": {
        "P": "@product_tanker"
    },
    "roro_vessel": {
        "R": "@roro_vessel"
    }
}
external_modes = [
    "car_driver",
    "transit",
    "truck",
    "trailer_truck",
]
segment_results = {
    "transit_volumes": "@voltr",
    "total_boardings": "@total_board",
    "transfer_boardings": "@transfer_board",
}
uncongested_transit_time = "base_timtr"
basic_impedance_output = ["time", "cost", "dist", "toll_cost", "inv_time",
                          "train_users"]
mixed_mode_output = ["park_cost"]
impedance_output = basic_impedance_output + mixed_mode_output
transit_impedance_matrices = {
    "total": {
        "unweighted_time": "total_travel_time",
        "tw_time": "actual_total_waiting_times",
        "fw_time": "actual_first_waiting_times",
    },
    "by_mode_subset": {
        "inv_time": "actual_in_vehicle_times",
        "board_time": "actual_total_boarding_times",
        "perc_bcost": "perceived_total_boarding_costs",
    },
    "local": {},
    "park_and_ride": {},
    "park": {},
}
background_traffic_attr = "ul3"
transit_delay_attr = "us1"
line_penalty_attr = "us2"
line_operator_attr = "ut1"
effective_headway_attr = "ut2"
in_vehice_weight_attr = "ut3"
ship_attrs = {
    "dist": "ut1",
    "frequency": "ut2",
}
boarding_penalty_attr = "@board_penalty"
long_dist_boarding_penalty_attr = "@long_d_board_pen"
dist_fare_attr = "@dist_fare"
board_fare_attr = "@board_fare"
long_dist_boarding_cost_attr = "@board_long_dist"
is_in_transit_zone_attr = "ui1"
keep_stops_attr = "#keep_stops"
submodel_attr = "#subarea"
ykr_attr = "#ykr_urban_rural"
terminal_cost_attr = "@freight_term_cost"
freight_time_perception_attr = "@freight_time_perc"
aux_transit_time_attr = "@walk_time"
aux_car_time_attr = "@car_time"
park_cost_attr_n = "#park_cost_n"
park_cost_attr_l = "@park_cost_l"
freight_gate_attr = "@freight_gate"
ferry_wait_attr = "@ferry_wait_time"
free_flow_time_attr = "@free_flow_time"
extra_freight_cost_attr = "#extra_cost"
park_ride_vol_attr = "@park_and_ride_vol"
commodity_flow_attr = "@comm_flow"
aux_commodity_flow_attr = "@aux_comm_flow"
# modes in choice model : impedance
mode_impedance = {
    "car_driver": ["icev", "bev", "phev"],
    "car_passenger": ["icev", "bev", "phev"],
    "transit": ["transit"],
    "airplane": ["airplane"],
    "bike": ["bike"],
    "walk": ["walk"],
    "transit_car_access": ["transit_car_access"],
    "transit_taxi_access": ["transit_taxi_access"],
    "airplane_car_access": ["airplane_car_access"],
    "transit_car_egress": ["transit_car_egress"],
    "transit_taxi_egress": ["transit_taxi_egress"],
    "airplane_car_egress": ["airplane_car_egress"],
}
# Modes in choice model : [assignment classes]
# If the mode has two assignment classes, demand
# will be transposed for the second one.
mode_assignment_classes = {
    "car_driver": ["icev", "bev", "phev"],
    "icev": ["icev"],
    "bev": ["bev"],
    "phev": ["phev"],
    "car_passenger": [],
    "transit": ["transit"],
    "airplane": ["airplane"],
    "bike": ["bike"],
    "walk": ["walk"],
    "transit_car_access": ["transit_car_access", "transit_car_egress"],
    "transit_taxi_access": ["transit_taxi_access", "transit_taxi_egress"],
    "airplane_car_access": ["airplane_car_access", "airplane_car_egress"],
    "transit_car_egress": ["transit_car_egress", "transit_car_access"],
    "transit_taxi_egress": ["transit_taxi_egress", "transit_taxi_access"],
    "airplane_car_egress": ["airplane_car_egress", "airplane_car_access"],
    "truck": ["truck"],
    "semi_trailer": ["semi_trailer"],
    "trailer_truck": ["trailer_truck"],
}

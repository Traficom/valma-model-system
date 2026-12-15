### WALK AND BIKE PARAMETERS (valma_bike_and_walk) ###

# Used when the model is run with a network: --bike-and-walk-network, or
# BIKE_AND_WALK_NETWORK in dev-config.json, set to a GeoPackage holding the
# walk and bike networks as layers "walk" and "bike" (with island connectors
# in them if `valma connect` was run on it). Empty: not used.
# Routed between EMME's centroids, or between the zone polygons in
# --bike-and-walk-zones (BIKE_AND_WALK_ZONES) if given.
#
# Per mode, then per command of valma_bike_and_walk (see its README); keys are
# the command's options without their leading dashes. VALMA itself gives
# the network, its zones, the demand and where results go.
#   matrix:  routing the walk and bike LOS, once per model run
#   assign:  assigning VALMA's walk and bike demand at the end of the run
#   overlay: which routed cells replace EMME's LOS (default: every pair
#            routed within the matrix cutoff)

_routing = {
    # Longest trip routed, minutes. Pairs farther apart keep EMME's LOS.
    "max_minutes": 90.0,
    # Weighted points each zone's trips start and end at, inside its polygon
    # (with zone polygons only; between centroids it is one, the centroid)
    "points_per_zone": 1,
}

bike_and_walk = {
    mode: {
        "matrix": dict(_routing),
        "assign": dict(_routing),
        "overlay": {},
    }
    for mode in ("walk", "bike")
}

### WALK AND BIKE PARAMETERS (valma_bike_and_walk) ###

# Used when the model is run with --bike-and-walk-network: a GeoPackage
# holding the walk and bike networks as layers "walk" and "bike" (and
# "walk_connectors" / "bike_connectors" if `valma connect` was run on it).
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
    "points_per_zone": 8,
}

bike_and_walk = {
    mode: {
        "matrix": dict(_routing),
        "assign": dict(_routing),
        "overlay": {},
    }
    for mode in ("walk", "bike")
}

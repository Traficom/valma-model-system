# Test network for valma_bike_and_walk

`network.gpkg` is a network GeoPackage as `valma extract` writes one: the
`walk` and `bike` link layers, with the island connectors `valma connect` adds
in them. Like VALMA's own test network, it covers every test zone with a small
fraction of the streets: for each zone in
`../Scenario_input_data/zonedata_test.gpkg`, those within 100 m of its street
nearest its middle, and the whole of the neighbours 3000 and 3003. They were
cut from the national walk and bike layers, with elevation and car volumes
already on the links. Each zone is an island of streets, so the travel times
between zones are not plausible; the network is for testing that every zone
is routed, not what the routes are. Zones 60021 and 60031 lie abroad, beyond
the Finnish OSM data, and have no streets.

`tests/integration/test_bike_and_walk_routed.py` routes over it inside the
model system, between the zone polygons and between the centroids of the EMME
test network in `../Network`. Many of those centroids lie away from the
middles the streets were cut around; those of 3000 and 3003 are within 150 m
of a link, so the route between them is checked. Rebuild it from Scripts with:

    python valma_bike_and_walk/scripts/clip_network.py \
        --links <national network.gpkg> \
        --zones tests/test_data/Scenario_input_data/zonedata_test.gpkg \
        --id-column uusimaa --radius-m 100 \
        --whole-zone-ids 3000 3003 --buffer-m 0 \
        --out tests/test_data/bike_and_walk/network.gpkg

The link data is © OpenStreetMap contributors, available under the Open
Database Licence (ODbL): <https://www.openstreetmap.org/copyright>.

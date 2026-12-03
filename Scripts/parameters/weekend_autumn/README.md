# Parameters version: weekend_autumn

The parameters in this folder override the basic model parameters
when `PARAMETERS_VERSION` is set to `"weekend_autumn"` in `dev-config.json`
(or `--parameters-version weekend_autumn` is given to `valma_travel.py`).
Anything not given here is taken from the basic version.

- `<purpose>.json`: merged onto `../demand/<purpose>.json`.
  Allowed keys: `generation`, `tour_generation`, `sec_dest_rate`,
  `impedance_share`, `demand_share`.
- `time_periods.json` (optional): allowed keys `volume_factors`,
  `demand_share`, `backup_demand_share`.

Nested blocks are merged key by key, so give only the parts that change.
Numbers and lists replace the basic value as a whole.

Example `hb_leisure.json`:

```json
{
    "generation": {
        "has_car": {"age_30_49": 0.25}
    }
}
```

See `Scripts/README.md` (section `PARAMETERS_VERSION`) for details.

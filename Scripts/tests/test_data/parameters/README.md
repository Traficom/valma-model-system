# Test parameters

Fixture data for `tests/unit/test_parameters_version.py`.
It is never read by model runs.

- `demand/`: minimal basic version of purpose parameters
- `weekday_autumn/`: valid parameters version (purpose and time-period overrides)
- `invalid_purpose_key/`: purpose file with a key that cannot be overridden
- `unmatched_file/`: file name that matches no file in `demand/`
- `invalid_time_periods_key/`: `time_periods.json` with a key that cannot be overridden

The values are dummy values; the tests check them exactly,
so update the tests if you change them.

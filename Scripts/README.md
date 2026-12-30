# Running the model system

The main entry points are `valma_travel.py` and `valma_freight.py`.
Run `python valma_travel.py --help` to see parameter syntax.
You can also feed parameters from a json file
(`valma_travel.py --json your_file_path`).
The json variable names are the same as `valma_travel.py` parameters,
but with capital letters, and underscore instead of hyphen.
If you run `python valma_travel.py` without parameters,
all parameters will be taken from `dev-config.json`,
which can be used to setup the model run in advance.

## Archiving a scenario

`valma_archive_scenario.py` collects a finished scenario into
`RESULT_DATA_FOLDER\\SCENARIO_NAME.zip`.
Arguments `--scenario-name`, `--result-data-folder` and `--log-numbers` must be given when running.

`--log-numbers` chooses the model runs based on log files.

The archive contains:

- the chosen log files
- the zone data and cost data files of these model runs
- the EMME scenarios of these model runs, under
  `emme_scenarios\<run>\<scenario title>`

`<run>` is the submodel name, `business_and_overnight` (long-distance run),
`freight` or `cars`.
An EMME scenario used by several runs is exported only once,
under the run whose log number is given first.
`--emme-project-file` can be given if the EMME project has been moved.
Exporting the EMME scenarios requires running the script with EMME Python.

## Configuring the model run with json

### `LOG_LEVEL`

Model runs are logged to the command prompt and to a log file.
You can choose the level of detail of logging:
`DEBUG`, `INFO`, `WARNING`, `CRITICAL`, `ERROR`

### `LOG_FORMAT`

The default is `TEXT`, but this can be changed to `JSON`.

### `SCENARIO_NAME`

You need to set the name of your scenario.
Influences result folder name and log file name.

### `RESULT_DATA_FOLDER`

You need to set the path to your results folder where you wish your
result tables and matrices to be written to.
This data will be written over during the model run.

If you are trying the test network and data, try
`"C:\\FILL_YOUR_PATH\\model-system\\Scripts\\tests\\test_data\\Results"`.

When running the `SCENARIO_NAME` scenario, its results are written in `RESULT_PATH\\SCENARIO_NAME`.
If you are using mock assignment instead or proper Emme assignment,
you need to initialize temporary result matrices to `RESULT_PATH\\SCENARIO_NAME\\Matrices`.

### `SUBMODEL`

Name of submodel (e.g., "uusimaa", "koko_suomi"),
used for choosing appropriate zone mapping and base matrices.

### `EMME_PROJECT_FILE`

If you are using Emme assignment, you need to specify where your `.emp` file is located.

### `FIRST_SCENARIO_ID`

EMME scenario ID of the network.

### `FIRST_MATRIX_ID`

First matrix ID within EMME project (.emp).
Used only if `SAVE_MATRICES_IN_EMME` is set to `true`.

### `BASE_DATA_FOLDER`

This a directory path.
You need base matrices for the initialization phase.
This data will not be written over at any point.

If you are trying the test network and data, try
`"C:\\FILL_YOUR_PATH\\model-system\\Scripts\\tests\\test_data\\Scenario_input_data"`.

There should be one directory under the path: `Matrices`.
The name of this directory is hardcoded.

`Matrices` contains `.omx` files for base demand.
The matrices may have missing zones (compared to the network), but cannot have extra zones.

### `ZONE_DATA_FILE`

This is a .gpkg file, containing zone data.
This data will not be written over at any point.

If you are trying the test test network and data, try
`"C:\\FILL_YOUR_PATH\\model-system\\Scripts\\tests\\test_data\\Scenario_input_data\\zonedata_test.gpkg"`.

### `COST_DATA_FILE`

This is a .json file, containing transport cost data.

If you are trying the test test network and data, try
`"C:\\FILL_YOUR_PATH\\model-system\\Scripts\\tests\\test_data\\Scenario_input_data\\costdata.json"`.

### `MODE_DEST_CALIBRATION_FILE`

File path (.json) where mode and destination choice calibration coefficients
are found.

### `MUNICIPALITY_CALIBRATION_FILE`

File path (.txt) where municipality calibration coefficients are found.
The file is tab-separated. The first two columns are `generation` and
`attraction` (municipality names as in the zone data), and each following
column is named after a destination choice mode (e.g. `car_driver`, `bike`)
and contains the coefficients added to the destination choice utility of that
mode for the municipality pair. Columns that do not match any mode are
ignored with a warning.

### `LONG_DIST_DEMAND_FORECAST`

If 'calc', runs assigment with free-flow speed and calculates demand for long-distance trips.
If 'base', takes long-distance trips from [base matrices](#BASE_DATA_FOLDER).
If path, takes long-distance trips from that path.
The zone system of the long-distance trips in path must match the baseline data
in `2018_zonedata` directory.

### `FREIGHT_MATRIX_PATH`

If specified, take freight demand matrices from path.

### `ITERATIONS`

Maximum number of demand model iterations to run
(each using re-calculated impedance from traffic and transit assignment).

### `MAX_GAP`

Convergence criterion: Car work matrix maximum change between iterations.

### `REL_GAP`

Convergence criterion: Car work matrix relative change between iterations.

### `OPTIONAL_FLAGS`

These should not be used when running model system from command line!
Instead `lem.py` flag parameters should be used.
These can be set if model system is run from UI, to set parameters that cannot be set in UI.
A flag is activated by putting its name inside the brackets,
flags are separated by commas (e.g., `"OPTIONAL_FLAGS": ["RUN_AGENT_SIMULATION", "DO_NOT_USE_EMME"]`).

#### `END_ASSIGNMENT_ONLY`

Using this flag runs only end assignment of base demand matrices.

### `CAR_END_ASSIGNMENT_ONLY`

Using this flag runs only end assignment of *car* base demand matrices.

#### `STORED_SPEED_ASSIGNMENT`

Using this flag runs assigment with stored (fixed) speed.
Forces the number of iterations to one, as speeds will not change.

#### `RUN_AGENT_SIMULATION`

Using this flag runs agent simulations instead of aggregate model.

#### `DO_NOT_USE_EMME`

Add this flag if you do not have the Emme license or wish to use the mock assignment.

#### `SEPARATE_EMME_SCENARIOS`

Using this flag creates four new EMME scenarios and saves
network time-period specific results in them.

#### `SAVE_EMME_MATRICES`

If active, demand and skim matrices (including transit trip parts) for all time
periods will be saved to EMME project Database folder.

#### `DEL_STRAT_FILES`

Transit assignment in EMME stores large files which are used for assignment analyses.
If activated, these files will be deleted after the model run.

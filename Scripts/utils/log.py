import sys
from pathlib import Path
import json
import logging
import logging.handlers


# Wrapper on top of standard Python logging interface so we can easily configure
# output of the logs in one single place. 
# Possible output targets: 
#   - stdout
#   - Log file
#   - EMME 

filename = None
file_handler = None

# Marks the model run parameters in log file, read when archiving
RUN_PARAMS_MARKER = "RUNTIME_PARAMS="

# Scripts that start a new log file, other scripts append to the latest one.
ROTATING_SCRIPTS = ("valma_travel", "valma_cars", "valma_freight")
OLD_LOG_COUNT = 20

def initialize(args):
    # JSON logger for communicating with UI
    logger = logging.getLogger()
    numeric_level = getattr(logging, args.log_level, 20)
    if args.log_format == 'JSON':
        jsonFormat = logging.Formatter('%(json)s')
        streamHandler = logging.StreamHandler(sys.stderr)
        streamHandler.flush = sys.stderr.flush
        streamHandler.setFormatter(jsonFormat)
        streamHandler.setLevel(logging.DEBUG) # always debug to pass everything to UI
        logger.addHandler(streamHandler)
    else:
        logging.basicConfig(
            level=numeric_level, stream=sys.stdout, 
            format='%(asctime)s [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',)
    # File logger
    scenario_name = (args.scenario_name
        if isinstance(args.scenario_name, str) else args.scenario_name[0])
    result_dir = Path(args.result_data_folder, scenario_name)
    result_dir.mkdir(parents=True, exist_ok=True)
    global filename, file_handler
    filename = result_dir / f"{scenario_name}.log"
    fileFormat = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s', '%Y-%m-%d %H:%M:%S')
    fileHandler = logging.handlers.RotatingFileHandler(
        filename, backupCount=OLD_LOG_COUNT, encoding="utf-8", delay=True)
    script = Path(sys.argv[0]).stem
    rollover_error = None
    if script in ROTATING_SCRIPTS and filename.exists():
        try:
            fileHandler.doRollover()
        except OSError as err:
            fileHandler.close()
            raise
    fileHandler.setFormatter(fileFormat)
    fileHandler.setLevel(numeric_level)
    logger.addHandler(fileHandler)
    logger.setLevel(logging.DEBUG) # this has to match the lowest for different levels to work?
    file_handler = fileHandler
    if script in ROTATING_SCRIPTS:
        _write_to_file(script)
    if rollover_error is not None:
        warn(f"Could not rename old log, appending to it: {rollover_error}")

def write_run_params(params: str):
    """Write parameters of a model run to log file.

    Parameters
    ----------
    params : str
        JSON dump of parameters, see `utils.config.dump()`
    """
    _write_to_file(RUN_PARAMS_MARKER + params)

def _write_to_file(msg: str):
    """Write message to log file only, regardless of log level."""
    file_handler.handle(logging.makeLogRecord(
        {"msg": msg, "levelname": "INFO"}))

def debug(msg, *args, **kwargs):
    json = json_entry(msg, "DEBUG", *args, **kwargs)
    logging.getLogger().debug(msg, *args, extra=json)

def info(msg, *args, **kwargs):
    json = json_entry(msg, "INFO", *args, **kwargs)
    logging.getLogger().info(msg, *args, extra=json)
    
def warn(msg, *args, **kwargs):
    json = json_entry(msg, "WARN", *args, **kwargs)
    logging.getLogger().warn(msg, *args, extra=json)

def error(msg, exception=None, *args, **kwargs):
    print_stacktrace = exception is not None
    json = json_entry(msg, "ERROR", *args, **kwargs)
    logging.getLogger().error(msg, exc_info=print_stacktrace, *args, extra=json)

def json_entry(msg, level, *args, **kwargs):
    entry = { "message": msg, "level": level }
    if (kwargs.get("extra") is not None):
        entry.update(kwargs.get("extra"))
    return { "json": json.dumps(entry) }


import pandas as pd
import geopandas as gpd
from pathlib import Path

CRS = "EPSG:3067"
def read_spatial(file_path: Path, layer_name: str) -> gpd.GeoDataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")
    data = gpd.read_file(file_path, layer = layer_name, engine = "pyogrio")
    data = data.to_crs(CRS)
    return data

def read_zonedata(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")
    return pd.read_csv(file_path, delim_whitespace=True, comment='#',
                       decimal=".", skipinitialspace=True, dtype={"zone_id": int})

def read_other(file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"File {file_path} does not exist.")
    return pd.read_csv(file_path, delim_whitespace=True)

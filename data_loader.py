import os
import pickle
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

VARLIST_FILE = "Variable-List-2023.xlsx"
VARLIST_CACHE = CACHE_DIR / "variable_list.pkl"
CSV_CACHE_DIR = CACHE_DIR / "csv"


def _is_stale(cache_path: Path, source_path: Path) -> bool:
    return not cache_path.exists() or source_path.stat().st_mtime > cache_path.stat().st_mtime


def _load_variable_list() -> pd.DataFrame:
    source = DATA_DIR / VARLIST_FILE
    if _is_stale(VARLIST_CACHE, source):
        df = pd.read_excel(source, usecols=[1,2], header=0)
        df.columns = ["code", "description"]
        with open(VARLIST_CACHE, "wb") as f:
            pickle.dump(df, f)
    else:
        with open(VARLIST_CACHE, "rb") as f:
            df = pickle.load(f)
    return df


def _load_csv_files() -> dict[str, pd.DataFrame]:
    CSV_CACHE_DIR.mkdir(exist_ok=True)
    csv_files = list(DATA_DIR.glob("*.csv"))
    dataframes = {}
    for csv_path in csv_files:
        cache_path = CSV_CACHE_DIR / (csv_path.stem + ".parquet")
        if _is_stale(cache_path, csv_path):
            df = pd.read_csv(csv_path)
            df.to_parquet(cache_path, index=False)
        else:
            df = pd.read_parquet(cache_path)
        dataframes[csv_path.stem] = df
    return dataframes


def load_data() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    dataframes = _load_csv_files()
    variable_list = _load_variable_list()
    return dataframes, variable_list

MERGE_KEYS = ["nace_r2_code", "geo_code", "nace_r2_name", "geo_name", "year"]

def merge_accounts(dataframes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    national = dataframes["national accounts"]
    capital = dataframes["capital accounts"]
    intangibles = dataframes["intangibles analytical"]

    # find columns in intangibles that overlap with capital (excluding merge keys)
    capital_cols = set(capital.columns) - set(MERGE_KEYS)
    intangibles_cols = set(intangibles.columns) - set(MERGE_KEYS)
    overlapping = capital_cols & intangibles_cols

    df = national.merge(capital, on=MERGE_KEYS, how="inner")
    df = df.merge(intangibles, on=MERGE_KEYS, how="inner", suffixes=("", "_intang"))

    if overlapping:
        print(f"Overlapping columns resolved with '_intang' suffix: {sorted(overlapping)}\n")

    df.drop(columns=["Unnamed: 0_x", "Unnamed: 0"], inplace=True)
    return df


def sanity_check(dataframes: dict[str, pd.DataFrame], sample_size: int = 3):
    for name, df in dataframes.items():
        print(f"\n{'='*50}")
        print(f"File: {name}  |  Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        display(df.sample(min(sample_size, len(df))))


def show_variables(variable_list: pd.DataFrame):
    print(f"Total variables: {len(variable_list)}\n")
    display(variable_list)


def filter_by_column(df: pd.DataFrame, column: str, values) -> pd.DataFrame:
    if not isinstance(values, list):
        values = [values]
    return df[df[column].isin(values)]
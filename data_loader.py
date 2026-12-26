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


# ---------------------------------------------------------------------------
# Labour institutions, preprocessing and countries with enough data
# ---------------------------------------------------------------------------

INSTITUTIONS = ["employment_protection", "bargaining_coverage"]

# names in the OECD files that differ from EUKLEMS
OECD_NAMES = {"Czech Republic": "Czechia", "Slovak Republic": "Slovakia"}

# sheet, first data row and column of each summary indicator (counted from 0)
REGULAR, TEMP, TEMP_V4 = ("EPL dismissal regular workers", 6), ("EPL temporary workers V1-V3 ", 6), ("EPL temporary workers V4", 7)
EPL_COLUMNS = {"EPR_V1": (REGULAR, 2), "EPR_V3": (REGULAR, 3), "EPR_V4": (REGULAR, 4),
               "EPC_V2": (REGULAR, 5), "EPC_V4": (REGULAR, 6),
               "EPRC_V2": (REGULAR, 7), "EPRC_V3": (REGULAR, 8), "EPRC_V4": (REGULAR, 9),
               "EPT_V1": (TEMP, 2), "EPT_V3": (TEMP, 3), "EPT_V4": (TEMP_V4, 2)}


def country_year(country, year, value, name: str, countries: dict) -> pd.DataFrame:
    """One row per country and year, without missing values. countries: {EUKLEMS code: country name}."""
    codes = {country_name: code for code, country_name in countries.items()}
    geo = country.astype(str).str.strip().replace(OECD_NAMES).map(codes)
    out = pd.DataFrame({"geo_code": geo, "year": pd.to_numeric(year, errors="coerce"),
                        name: pd.to_numeric(value, errors="coerce")}).dropna()
    assert not out.duplicated(["geo_code", "year"]).any()
    return out


def load_epl(path: str, indicator: str, countries: dict) -> pd.DataFrame:
    """OECD employment protection. indicator is one name from EPL_COLUMNS."""
    (sheet, first_row), column = EPL_COLUMNS[indicator]
    t = pd.read_excel(path, sheet_name=sheet, header=None).iloc[first_row:]
    return country_year(t[0], t[1], t[column], "employment_protection", countries)


def load_coverage(path: str, indicator: str, countries: dict) -> pd.DataFrame:
    """OECD/AIAS ICTWSS v2.1 bargaining coverage. indicator is a column of the sheet."""
    t = pd.read_excel(path, sheet_name="G. Collective Bargaining", header=None)
    header = next(i for i in range(20) if "ISO" in t.iloc[i].astype(str).str.strip().values)
    t.columns = t.iloc[header].astype(str).str.strip()
    t = t.iloc[header + 1:]
    return country_year(t["Country"], t["Year"], t[indicator], "bargaining_coverage", countries)


def add_institutions(df: pd.DataFrame, epl: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    """Add both indicators by country and year. The number of rows does not change."""
    key = ["geo_code", "year"]
    out = df.merge(epl, on=key, how="left").merge(coverage, on=key, how="left")
    assert len(out) == len(df)
    return out


def correct_us(df: pd.DataFrame) -> pd.DataFrame:
    """US only: EMPE from persons to thousands, as in the other countries."""
    df = df.copy()
    us = df["geo_code"] == "US"
    df.loc[us, "EMPE"] = df.loc[us, "EMPE"] / 1000
    return df


def correct_france(df: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """
    France only: the R&D price index (Ip_RD) of finance (K) and real estate (L), 2020 = 100.
    In 2000-2019 part of the R&D of K in previous year's prices (Ipyp_RD) is published under L.
    Together the two sectors are right, so both get the yearly price change of K and L together:
    I_RD / Ipyp_RD. accounts: the merged EUKLEMS data with these two columns.
    """
    df = df.copy()
    pair = accounts[(accounts["geo_code"] == "FR") & accounts["nace_r2_code"].isin(["K", "L"])]
    total = pair.groupby("year")[["I_RD", "Ipyp_RD"]].sum().sort_index()
    index = (total["I_RD"] / total["Ipyp_RD"]).cumprod()
    index = index / index[2020] * 100
    rows = (df["geo_code"] == "FR") & df["nace_r2_code"].isin(["K", "L"])
    df.loc[rows, "Ip_RD"] = df.loc[rows, "year"].map(index)
    return df


def to_index(df: pd.DataFrame, column: str, by: list, base_year: int) -> pd.Series:
    """Scales each series to base_year = 100. Empty if the base year is missing or not positive."""
    base = df[column].where(df["year"] == base_year).groupby([df[c] for c in by]).transform("max")
    return df[column] / base.where(base > 0) * 100


def completeness(df: pd.DataFrame, columns: list, sectors: list) -> pd.Series:
    """Share of rows (sector and year) per country with a value in every column, in %."""
    d = df[df["nace_r2_code"].isin(sectors)]
    return d[columns].notna().all(axis=1).groupby(d["geo_code"]).mean().mul(100).round(1)


def preprocess(df: pd.DataFrame, columns: list, by: list):
    """
    Cleans every series (one column, one group of `by`, ordered by year) in three steps:
      1. all zero      a series with only zeros counts as empty
      2. edge zeros    zeros before the first or after the last non-zero value count as missing
      3. interpolated  missing values between two known years are filled linearly
    Infinite values count as missing. Returns the clean data and a table with every changed value.
    """
    df = df.sort_values(by + ["year"]).reset_index(drop=True)
    assert not df.duplicated(by + ["year"]).any()
    keys = [df[b] for b in by]
    changes = []

    def edges(s):
        known = (s.notna() & (s != 0)).to_numpy().nonzero()[0]
        inside = pd.Series(False, index=s.index)
        if len(known):
            inside.iloc[known[0]:known[-1] + 1] = True
        return s.where(inside | (s != 0))

    for c in columns:
        def record(step, new):
            old = df[c]
            changed = ~((old == new) | (old.isna() & new.isna()))
            changes.append(df.loc[changed, by + ["year"]].assign(variable=c, step=step, before=old[changed], after=new[changed]))
            df[c] = new

        df[c] = df[c].astype(float)
        record("infinite", df[c].where(df[c].abs() != float("inf")))
        only_zeros = df[c].fillna(0).eq(0).groupby(keys).transform("all")
        record("all zero", df[c].mask(only_zeros))
        record("edge zeros", df[c].groupby(keys).transform(edges))
        record("interpolated", df[c].groupby(keys).transform(lambda s: s.interpolate(limit_area="inside")))

    return df, pd.concat(changes, ignore_index=True)


def cut_extremes(df: pd.DataFrame, columns: list, countries: list, limit: float):
    """
    Cuts extreme values back to a limit, per sector and column, over all `countries` and years together:
      lower limit = 1st quartile - limit x IQR, upper limit = 3rd quartile + limit x IQR
    IQR = 3rd - 1st quartile. No row is removed. Returns the data and a table with every changed value.
    """
    df = df.copy()
    used = df[df["geo_code"].isin(countries)]
    changes = []
    for c in columns:
        values = used.groupby("nace_r2_code")[c]
        q1, q3 = values.transform("quantile", 0.25), values.transform("quantile", 0.75)
        new = used[c].clip(q1 - limit * (q3 - q1), q3 + limit * (q3 - q1))
        changed = used[c].notna() & (new != used[c])
        changes.append(used.loc[changed, ["geo_code", "nace_r2_code", "year"]].assign(
            variable=c, step="extreme cut", before=used.loc[changed, c], after=new[changed]))
        df.loc[used.index, c] = new
    return df, pd.concat(changes, ignore_index=True)


def summarise_cuts(cuts: pd.DataFrame) -> pd.DataFrame:
    """One row per series that was cut: number of values, years, range before and value after."""
    return cuts.groupby(["variable", "nace_r2_code", "geo_code"]).agg(
        values=("year", "size"), first_year=("year", "min"), last_year=("year", "max"),
        before_min=("before", "min"), before_max=("before", "max"), after=("after", "first")).round(1).reset_index()


def summarise_changes(changes: pd.DataFrame) -> pd.DataFrame:
    """Number of changed values and the country codes (with counts), per step and variable."""
    def codes(g):
        return ", ".join(f"{code} ({n})" for code, n in g.value_counts().sort_index().items())
    out = changes.groupby(["step", "variable"], sort=False)["geo_code"].agg(["size", codes])
    return out.set_axis(["values", "countries"], axis=1).reset_index()

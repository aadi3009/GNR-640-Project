"""
GNR 640 Mini Project
Station observations to 2-degree daily gridded products

This version is written specifically for the files in your folder:

- All_CONUS_Station_Information_V2.xlsx
- USCRN_AirTemperature_2006_2021.xlsx
- USCRN_Precipitation_2006_2021.xlsx
- USCRN_RelativeHumidity_2006_2021.xlsx
- USCRN_SoilMoisture10cm_2006_2021.xlsx
- USCRN_SoilTemperature_2006_2021.xlsx

Main fixes compared with v2:
1. Soil temperature is now explicitly included.
2. Station matching is strict. No digit-only fallback, so AK/HI stations should not get wrongly mapped to CONUS coordinates.
3. Uses the CONUS metadata file as the source of truth.
4. Generates IDW gridded products for all five variables.
5. Optional Ordinary Kriging is included but switched off by default because full daily kriging can be slow.

Author: keep this as your project working script.
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree
import xarray as xr

warnings.filterwarnings("ignore")


# -------------------------------------------------------------------
# 1. User settings
# -------------------------------------------------------------------

BASE_DIR = Path(".")
OUT_DIR = Path("outputs_station_grids_v3")

METADATA_FILE = BASE_DIR / "All_CONUS_Station_Information_V2.xlsx"

VARIABLE_FILES = {
    "air_temperature": BASE_DIR / "USCRN_AirTemperature_2006_2021.xlsx",
    "precipitation": BASE_DIR / "USCRN_Precipitation_2006_2021.xlsx",
    "relative_humidity": BASE_DIR / "USCRN_RelativeHumidity_2006_2021.xlsx",
    "soil_moisture": BASE_DIR / "USCRN_SoilMoisture10cm_2006_2021.xlsx",
    "soil_temperature": BASE_DIR / "USCRN_SoilTemperature_2006_2021.xlsx",
}

# CONUS bounding box
LAT_MIN, LAT_MAX = 24.0, 50.0
LON_MIN, LON_MAX = -125.0, -66.0

# Required project grid resolution
GRID_RES = 2.0

# Keep None for full 2006-2021 run.
# For quick testing, set TARGET_YEAR = 2020.
TARGET_YEAR = None

# IDW settings
IDW_POWER = 2
IDW_NEIGHBOURS = 12
MIN_STATIONS_PER_DAY = 8

# Saving long CSVs for all variables creates large files.
# NetCDF is enough for gridded climate products.
SAVE_LONG_CSV = False

# Optional kriging.
# Keep False for now. Turn True later when IDW outputs are verified.
RUN_KRIGING = False
KRIGING_MODELS = ["spherical", "exponential", "gaussian"]

# If kriging is enabled, do not run it for every day initially.
# 30 means roughly one day per month.
KRIGING_EVERY_N_DAYS = 30
MIN_STATIONS_KRIGING = 25

# Use this if you want a quick test run.
# Example: MAX_DAYS_PER_VARIABLE = 10
MAX_DAYS_PER_VARIABLE = None


# -------------------------------------------------------------------
# 2. Utility functions
# -------------------------------------------------------------------

def make_dirs():
    folders = [
        OUT_DIR,
        OUT_DIR / "cleaned",
        OUT_DIR / "figures",
        OUT_DIR / "grids_netcdf",
        OUT_DIR / "grids_csv",
        OUT_DIR / "logs",
    ]

    if RUN_KRIGING:
        folders.append(OUT_DIR / "kriging_netcdf")
        folders.append(OUT_DIR / "kriging_figures")

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


def clean_col(name):
    name = str(name).strip().lower()
    name = name.replace("%", "pct")
    name = re.sub(r"[^a-z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


def station_key(name):
    """
    Key used for matching station names between metadata and variable files.

    Example:
    AL_Gadsden_19_N -> algadsden19n
    al_gadsden_19_n -> algadsden19n
    """
    name = str(name).strip().lower()
    name = re.sub(r"\.0$", "", name)
    name = re.sub(r"[^a-z0-9]", "", name)
    return name


def parse_date_series(series):
    s = series.copy()

    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, errors="coerce").dt.normalize()

    s_str = s.astype(str).str.strip()
    s_str = s_str.str.replace(".0", "", regex=False)

    formats = [
        "%Y%m%d",
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%m-%d-%Y",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y/%m/%d",
    ]

    for fmt in formats:
        parsed = pd.to_datetime(s_str, format=fmt, errors="coerce")
        if parsed.notna().mean() > 0.5:
            return parsed.dt.normalize()

    parsed = pd.to_datetime(s, errors="coerce")
    if parsed.notna().mean() > 0.5:
        return parsed.dt.normalize()

    return pd.Series(pd.NaT, index=series.index)


def find_date_column(df):
    """
    Find the date column even if it is called Date, LST_DATE, unnamed_0, etc.
    """
    preferred = [
        "date",
        "lst_date",
        "local_date",
        "yyyymmdd",
        "datetime",
        "time",
        "unnamed_0",
        "unnamed_0_level_0",
    ]

    for col in preferred:
        if col in df.columns:
            parsed = parse_date_series(df[col])
            if parsed.notna().mean() > 0.5:
                return col, parsed

    # If the preferred names fail, test all columns.
    for col in df.columns:
        if col == "source_file":
            continue

        parsed = parse_date_series(df[col])
        if parsed.notna().mean() > 0.5:
            return col, parsed

    return None, None


def find_col(df, exact_options, contains_options=None, exclude_options=None):
    contains_options = contains_options or []
    exclude_options = exclude_options or []

    cols = list(df.columns)

    for option in exact_options:
        for col in cols:
            if col == option and not any(x in col for x in exclude_options):
                return col

    for option in exact_options:
        for col in cols:
            if option in col and not any(x in col for x in exclude_options):
                return col

    for option in contains_options:
        for col in cols:
            if option in col and not any(x in col for x in exclude_options):
                return col

    return None


def read_excel_sheets(path):
    """
    Read all sheets from an Excel file and clean column names.
    Usually each file has one useful sheet, but this keeps things robust.
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    sheets = pd.read_excel(path, sheet_name=None)

    cleaned = {}

    for sheet_name, df in sheets.items():
        if df is None or df.empty:
            continue

        df = df.copy()
        df.columns = [clean_col(c) for c in df.columns]
        cleaned[sheet_name] = df

    if not cleaned:
        raise ValueError(f"No usable sheets found in: {path}")

    return cleaned


# -------------------------------------------------------------------
# 3. Metadata
# -------------------------------------------------------------------

def load_metadata():
    print("\nReading station metadata...")

    sheets = read_excel_sheets(METADATA_FILE)

    best_meta = None
    best_score = -1
    best_sheet = None

    for sheet_name, df in sheets.items():
        lat_col = find_col(
            df,
            exact_options=["lat", "latitude"],
            contains_options=["lat"],
        )

        lon_col = find_col(
            df,
            exact_options=["lon", "long", "longitude"],
            contains_options=["lon", "long"],
        )

        station_col = find_col(
            df,
            exact_options=[
                "station_id",
                "station",
                "station_name",
                "site_id",
                "site",
                "name",
                "wban",
                "wbanno",
                "id",
            ],
            contains_options=["station", "site", "name", "wban"],
            exclude_options=["lat", "lon", "long", "date"],
        )

        if lat_col is None or lon_col is None or station_col is None:
            continue

        temp = df[[station_col, lat_col, lon_col]].copy()
        temp.columns = ["station_id", "lat", "lon"]

        temp["station_id"] = temp["station_id"].astype(str).str.strip()
        temp["station_key"] = temp["station_id"].apply(station_key)

        temp["lat"] = pd.to_numeric(temp["lat"], errors="coerce")
        temp["lon"] = pd.to_numeric(temp["lon"], errors="coerce")

        temp = temp.dropna(subset=["station_id", "station_key", "lat", "lon"])

        temp = temp[
            temp["lat"].between(LAT_MIN, LAT_MAX)
            & temp["lon"].between(LON_MIN, LON_MAX)
        ].copy()

        score = len(temp)

        if score > best_score:
            best_score = score
            best_meta = temp
            best_sheet = sheet_name

    if best_meta is None or best_meta.empty:
        raise ValueError("Could not detect station metadata with station, lat, lon columns.")

    best_meta = best_meta.drop_duplicates(subset=["station_key"], keep="first")
    best_meta = best_meta.reset_index(drop=True)

    best_meta["metadata_sheet"] = best_sheet

    print(f"Metadata sheet used: {best_sheet}")
    print(f"CONUS metadata stations: {len(best_meta)}")

    best_meta.to_csv(OUT_DIR / "cleaned" / "station_metadata_conus.csv", index=False)

    return best_meta


# -------------------------------------------------------------------
# 4. Variable data reading and cleaning
# -------------------------------------------------------------------

def clean_values(series, variable):
    x = pd.to_numeric(series, errors="coerce")

    # Common missing-value flags
    x = x.replace(
        [-9999, -9999.0, -99999, -99999.0, 9999, 9999.0, 99999, 99999.0],
        np.nan,
    )

    if variable == "precipitation":
        x[x < 0] = np.nan

    elif variable == "relative_humidity":
        x[(x < 0) | (x > 100)] = np.nan

    elif variable == "soil_moisture":
        # Convert percent to fraction if it appears to be stored as percent.
        valid = x.dropna()
        if len(valid) > 0:
            if valid.median() > 2 and valid.max() <= 100:
                x = x / 100.0

        x[(x < 0) | (x > 1.2)] = np.nan

    elif variable in ["air_temperature", "soil_temperature"]:
        # Convert Kelvin to Celsius if required.
        valid = x.dropna()
        if len(valid) > 0:
            if valid.median() > 100:
                x = x - 273.15

        x[(x < -80) | (x > 80)] = np.nan

    return x


def choose_best_variable_sheet(path, metadata):
    """
    Pick the sheet that has a date column and the most station columns matching metadata.
    """
    sheets = read_excel_sheets(path)

    meta_keys = set(metadata["station_key"])

    best = None
    best_score = -1

    for sheet_name, df in sheets.items():
        date_col, parsed_date = find_date_column(df)

        if date_col is None:
            continue

        matched_station_cols = []

        for col in df.columns:
            if col == date_col:
                continue

            key = station_key(col)

            if key not in meta_keys:
                continue

            numeric_ratio = pd.to_numeric(df[col], errors="coerce").notna().mean()

            if numeric_ratio >= 0.05:
                matched_station_cols.append(col)

        score = len(matched_station_cols)

        if score > best_score:
            best_score = score
            best = {
                "sheet_name": sheet_name,
                "df": df,
                "date_col": date_col,
                "date": parsed_date,
                "station_cols": matched_station_cols,
            }

    if best is None or best_score == 0:
        raise ValueError(
            f"No usable sheet found in {path.name}. "
            f"Could not match date + station columns with metadata."
        )

    return best


def read_variable_file(variable, path, metadata):
    print(f"\nReading {variable}: {path.name}")

    chosen = choose_best_variable_sheet(path, metadata)

    df = chosen["df"].copy()
    df["date"] = chosen["date"]

    station_cols = chosen["station_cols"]

    print(f"  Sheet used: {chosen['sheet_name']}")
    print(f"  Matched station columns: {len(station_cols)}")

    # Map station column name to station metadata.
    meta_small = metadata[["station_id", "station_key", "lat", "lon"]].copy()

    col_map = pd.DataFrame({
        "station_col": station_cols,
        "station_key": [station_key(c) for c in station_cols],
    })

    col_map = col_map.merge(meta_small, on="station_key", how="left")

    missing_meta = col_map[col_map["lat"].isna() | col_map["lon"].isna()].copy()

    if not missing_meta.empty:
        missing_meta.to_csv(
            OUT_DIR / "logs" / f"{variable}_unmatched_station_columns.csv",
            index=False,
        )

    col_map = col_map.dropna(subset=["lat", "lon"]).copy()

    # Only keep columns that matched CONUS metadata.
    final_cols = list(col_map["station_col"])

    if len(final_cols) == 0:
        raise ValueError(f"No station columns matched CONUS metadata for {variable}")

    long_df = df[["date"] + final_cols].melt(
        id_vars="date",
        var_name="station_col",
        value_name="value",
    )

    long_df["station_key"] = long_df["station_col"].apply(station_key)

    long_df = long_df.merge(
        col_map[["station_col", "station_key", "station_id", "lat", "lon"]],
        on=["station_col", "station_key"],
        how="left",
    )

    long_df["variable"] = variable
    long_df["source_file"] = path.name
    long_df["value"] = clean_values(long_df["value"], variable)

    long_df = long_df.dropna(subset=["date", "station_id", "lat", "lon", "value"])

    if TARGET_YEAR is not None:
        long_df = long_df[long_df["date"].dt.year == TARGET_YEAR].copy()

    # In case there are duplicate date-station rows, average them.
    long_df = (
        long_df.groupby(
            ["date", "station_id", "lat", "lon", "variable", "source_file"],
            as_index=False,
        )
        .agg(value=("value", "mean"))
    )

    print(f"  Clean rows: {len(long_df):,}")
    print(f"  Stations used: {long_df['station_id'].nunique()}")

    if len(long_df) > 0:
        print(f"  Date range: {long_df['date'].min().date()} to {long_df['date'].max().date()}")

    return long_df


def build_clean_station_dataset(metadata):
    all_parts = []
    audit_rows = []

    for variable, path in VARIABLE_FILES.items():
        if not path.exists():
            audit_rows.append({
                "variable": variable,
                "file": str(path),
                "status": "missing",
                "rows": 0,
                "stations": 0,
            })
            print(f"\nWARNING: Missing file for {variable}: {path}")
            continue

        try:
            temp = read_variable_file(variable, path, metadata)

            if len(temp) > 0:
                all_parts.append(temp)

            audit_rows.append({
                "variable": variable,
                "file": path.name,
                "status": "success",
                "rows": len(temp),
                "stations": temp["station_id"].nunique(),
                "first_date": temp["date"].min(),
                "last_date": temp["date"].max(),
            })

        except Exception as e:
            audit_rows.append({
                "variable": variable,
                "file": path.name,
                "status": f"failed: {e}",
                "rows": 0,
                "stations": 0,
            })
            print(f"  FAILED for {variable}: {e}")

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUT_DIR / "logs" / "variable_file_audit.csv", index=False)

    if not all_parts:
        raise ValueError("No variable files could be read successfully.")

    clean = pd.concat(all_parts, ignore_index=True)

    clean = clean[
        clean["lat"].between(LAT_MIN, LAT_MAX)
        & clean["lon"].between(LON_MIN, LON_MAX)
    ].copy()

    clean = clean.sort_values(["variable", "date", "station_id"]).reset_index(drop=True)

    return clean


# -------------------------------------------------------------------
# 5. Grid and IDW interpolation
# -------------------------------------------------------------------

def make_grid():
    grid_lats = np.arange(LAT_MIN, LAT_MAX + 0.001, GRID_RES)
    grid_lons = np.arange(LON_MIN, LON_MAX + 0.001, GRID_RES)

    lon2d, lat2d = np.meshgrid(grid_lons, grid_lats)

    return grid_lats, grid_lons, lat2d, lon2d


def lonlat_to_km(lon, lat, ref_lat=37.0):
    """
    Approximate lon/lat degrees to kilometres for CONUS-scale IDW.
    This is fine for a baseline interpolation product.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    x = lon * np.cos(np.deg2rad(ref_lat)) * 111.32
    y = lat * 110.57

    return np.column_stack([x, y])


def idw_interpolation(station_lons, station_lats, station_values, grid_lon2d, grid_lat2d):
    station_values = np.asarray(station_values, dtype=float)

    points_xy = lonlat_to_km(station_lons, station_lats)
    grid_xy = lonlat_to_km(grid_lon2d.ravel(), grid_lat2d.ravel())

    tree = cKDTree(points_xy)

    k = min(IDW_NEIGHBOURS, len(station_values))

    distances, idx = tree.query(grid_xy, k=k)

    if k == 1:
        distances = distances[:, None]
        idx = idx[:, None]

    values = station_values[idx]

    exact_match = distances == 0

    weights = 1.0 / np.maximum(distances, 1e-12) ** IDW_POWER

    predicted = np.sum(weights * values, axis=1) / np.sum(weights, axis=1)

    if exact_match.any():
        rows = np.where(exact_match.any(axis=1))[0]

        for row in rows:
            col = np.where(exact_match[row])[0][0]
            predicted[row] = values[row, col]

    return predicted.reshape(grid_lat2d.shape)


def run_idw_for_variable(variable, clean, grid_lats, grid_lons, lat2d, lon2d):
    vdf = clean[clean["variable"] == variable].copy()

    dates = sorted(vdf["date"].dropna().unique())

    if MAX_DAYS_PER_VARIABLE is not None:
        dates = dates[:MAX_DAYS_PER_VARIABLE]

    stack = []
    used_dates = []
    log_rows = []
    example_saved = False

    print(f"\nIDW interpolation: {variable}")

    for date in dates:
        day = vdf[vdf["date"] == date].copy()

        day = (
            day.groupby(["lat", "lon"], as_index=False)
            .agg(value=("value", "mean"))
            .dropna(subset=["lat", "lon", "value"])
        )

        n_stations = len(day)

        if n_stations < MIN_STATIONS_PER_DAY:
            log_rows.append({
                "variable": variable,
                "date": date,
                "method": "idw",
                "status": "skipped_too_few_stations",
                "stations": n_stations,
            })
            continue

        try:
            grid = idw_interpolation(
                day["lon"].values,
                day["lat"].values,
                day["value"].values,
                lon2d,
                lat2d,
            )

            stack.append(grid)
            used_dates.append(date)

            log_rows.append({
                "variable": variable,
                "date": date,
                "method": "idw",
                "status": "success",
                "stations": n_stations,
            })

            if not example_saved:
                plot_example_map(
                    variable=variable,
                    method="idw",
                    date=date,
                    grid=grid,
                    day=day,
                    grid_lats=grid_lats,
                    grid_lons=grid_lons,
                    output_folder=OUT_DIR / "figures",
                )
                example_saved = True

        except Exception as e:
            log_rows.append({
                "variable": variable,
                "date": date,
                "method": "idw",
                "status": f"failed: {e}",
                "stations": n_stations,
            })

    if stack:
        save_netcdf(
            variable=variable,
            method="idw",
            dates=used_dates,
            grid_lats=grid_lats,
            grid_lons=grid_lons,
            stack=stack,
            folder=OUT_DIR / "grids_netcdf",
        )

        if SAVE_LONG_CSV:
            save_long_csv(
                variable=variable,
                method="idw",
                dates=used_dates,
                grid_lats=grid_lats,
                grid_lons=grid_lons,
                stack=stack,
                folder=OUT_DIR / "grids_csv",
            )

    print(f"  Successful IDW grids: {len(stack)}")

    return pd.DataFrame(log_rows)


def run_all_idw(clean):
    grid_lats, grid_lons, lat2d, lon2d = make_grid()

    all_logs = []

    variables = sorted(clean["variable"].unique())

    for variable in variables:
        log = run_idw_for_variable(
            variable=variable,
            clean=clean,
            grid_lats=grid_lats,
            grid_lons=grid_lons,
            lat2d=lat2d,
            lon2d=lon2d,
        )

        all_logs.append(log)

    if all_logs:
        idw_log = pd.concat(all_logs, ignore_index=True)
    else:
        idw_log = pd.DataFrame()

    idw_log.to_csv(OUT_DIR / "logs" / "idw_run_log.csv", index=False)

    return idw_log


# -------------------------------------------------------------------
# 6. Optional Ordinary Kriging
# -------------------------------------------------------------------

def ordinary_kriging_grid(day, grid_lats, grid_lons, variogram_model):
    try:
        from pykrige.ok import OrdinaryKriging
    except Exception as e:
        raise ImportError("PyKrige is not installed. Run: pip install pykrige") from e

    ok = OrdinaryKriging(
        day["lon"].values,
        day["lat"].values,
        day["value"].values,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
    )

    z, ss = ok.execute("grid", grid_lons, grid_lats)

    return np.asarray(z, dtype=float)


def run_kriging_for_variable(variable, clean, grid_lats, grid_lons):
    vdf = clean[clean["variable"] == variable].copy()

    dates = sorted(vdf["date"].dropna().unique())

    if MAX_DAYS_PER_VARIABLE is not None:
        dates = dates[:MAX_DAYS_PER_VARIABLE]

    logs = []

    print(f"\nOrdinary Kriging: {variable}")

    for model in KRIGING_MODELS:
        stack = []
        used_dates = []
        example_saved = False

        print(f"  Variogram model: {model}")

        for idx, date in enumerate(dates):
            if KRIGING_EVERY_N_DAYS is not None:
                if idx % KRIGING_EVERY_N_DAYS != 0:
                    continue

            day = vdf[vdf["date"] == date].copy()

            day = (
                day.groupby(["lat", "lon"], as_index=False)
                .agg(value=("value", "mean"))
                .dropna(subset=["lat", "lon", "value"])
            )

            n_stations = len(day)

            if n_stations < MIN_STATIONS_KRIGING:
                logs.append({
                    "variable": variable,
                    "date": date,
                    "method": f"ordinary_kriging_{model}",
                    "status": "skipped_too_few_stations",
                    "stations": n_stations,
                })
                continue

            try:
                grid = ordinary_kriging_grid(day, grid_lats, grid_lons, model)

                stack.append(grid)
                used_dates.append(date)

                logs.append({
                    "variable": variable,
                    "date": date,
                    "method": f"ordinary_kriging_{model}",
                    "status": "success",
                    "stations": n_stations,
                })

                if not example_saved:
                    plot_example_map(
                        variable=variable,
                        method=f"ordinary_kriging_{model}",
                        date=date,
                        grid=grid,
                        day=day,
                        grid_lats=grid_lats,
                        grid_lons=grid_lons,
                        output_folder=OUT_DIR / "kriging_figures",
                    )
                    example_saved = True

            except Exception as e:
                logs.append({
                    "variable": variable,
                    "date": date,
                    "method": f"ordinary_kriging_{model}",
                    "status": f"failed: {e}",
                    "stations": n_stations,
                })

        if stack:
            save_netcdf(
                variable=variable,
                method=f"ordinary_kriging_{model}",
                dates=used_dates,
                grid_lats=grid_lats,
                grid_lons=grid_lons,
                stack=stack,
                folder=OUT_DIR / "kriging_netcdf",
            )

    return pd.DataFrame(logs)


def run_all_kriging(clean):
    if not RUN_KRIGING:
        return pd.DataFrame()

    grid_lats, grid_lons, lat2d, lon2d = make_grid()

    all_logs = []

    for variable in sorted(clean["variable"].unique()):
        log = run_kriging_for_variable(variable, clean, grid_lats, grid_lons)
        all_logs.append(log)

    if all_logs:
        kriging_log = pd.concat(all_logs, ignore_index=True)
    else:
        kriging_log = pd.DataFrame()

    kriging_log.to_csv(OUT_DIR / "logs" / "kriging_run_log.csv", index=False)

    return kriging_log


# -------------------------------------------------------------------
# 7. Saving outputs
# -------------------------------------------------------------------

def save_netcdf(variable, method, dates, grid_lats, grid_lons, stack, folder):
    folder.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(stack, dtype=float)

    ds = xr.Dataset(
        data_vars={
            variable: (("time", "lat", "lon"), arr)
        },
        coords={
            "time": pd.to_datetime(dates),
            "lat": grid_lats,
            "lon": grid_lons,
        },
        attrs={
            "title": f"{variable} station-derived gridded product",
            "method": method,
            "spatial_resolution": f"{GRID_RES} degree",
            "domain": "CONUS",
            "source": "USCRN station observations",
        },
    )

    ds[variable].attrs["long_name"] = variable
    ds[variable].attrs["interpolation_method"] = method

    if variable in ["air_temperature", "soil_temperature"]:
        ds[variable].attrs["units"] = "degree_Celsius"
    elif variable == "precipitation":
        ds[variable].attrs["units"] = "mm/day"
    elif variable == "relative_humidity":
        ds[variable].attrs["units"] = "percent"
    elif variable == "soil_moisture":
        ds[variable].attrs["units"] = "m3/m3"

    out_path = folder / f"{variable}_{method}.nc"
    ds.to_netcdf(out_path)

    print(f"  Saved NetCDF: {out_path}")


def save_long_csv(variable, method, dates, grid_lats, grid_lons, stack, folder):
    folder.mkdir(parents=True, exist_ok=True)

    rows = []

    for t, date in enumerate(dates):
        grid = stack[t]

        for i, lat in enumerate(grid_lats):
            for j, lon in enumerate(grid_lons):
                rows.append({
                    "date": pd.to_datetime(date).date(),
                    "lat": lat,
                    "lon": lon,
                    "variable": variable,
                    "method": method,
                    "value": grid[i, j],
                })

    out = pd.DataFrame(rows)

    out_path = folder / f"{variable}_{method}_long.csv"
    out.to_csv(out_path, index=False)

    print(f"  Saved CSV: {out_path}")


# -------------------------------------------------------------------
# 8. Plotting
# -------------------------------------------------------------------

def plot_station_locations(clean):
    stations = clean[["station_id", "lat", "lon"]].drop_duplicates()

    plt.figure(figsize=(10, 6))
    plt.scatter(stations["lon"], stations["lat"], s=16)

    plt.xlim(LON_MIN - 2, LON_MAX + 2)
    plt.ylim(LAT_MIN - 2, LAT_MAX + 2)

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("CONUS station locations used for gridding")
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "figures" / "station_locations_used.png", dpi=220)
    plt.close()


def plot_daily_station_counts(clean):
    counts = (
        clean.groupby(["variable", "date"])
        .agg(stations=("station_id", "nunique"))
        .reset_index()
    )

    for variable in sorted(counts["variable"].unique()):
        temp = counts[counts["variable"] == variable]

        plt.figure(figsize=(11, 4))
        plt.plot(temp["date"], temp["stations"], linewidth=1)

        plt.xlabel("Date")
        plt.ylabel("Number of stations")
        plt.title(f"Daily station count: {variable}")
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUT_DIR / "figures" / f"daily_station_count_{variable}.png", dpi=200)
        plt.close()


def plot_example_map(variable, method, date, grid, day, grid_lats, grid_lons, output_folder):
    output_folder.mkdir(parents=True, exist_ok=True)

    lon2d, lat2d = np.meshgrid(grid_lons, grid_lats)

    plt.figure(figsize=(11, 6))

    mesh = plt.pcolormesh(lon2d, lat2d, grid, shading="auto")
    plt.scatter(
        day["lon"],
        day["lat"],
        c=day["value"],
        s=20,
        edgecolors="black",
        linewidths=0.2,
    )

    plt.colorbar(mesh, label=variable)

    plt.xlim(LON_MIN, LON_MAX)
    plt.ylim(LAT_MIN, LAT_MAX)

    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"{variable} | {method} | {pd.to_datetime(date).date()}")
    plt.grid(alpha=0.25)

    plt.tight_layout()

    safe_date = pd.to_datetime(date).strftime("%Y%m%d")
    safe_method = method.replace(" ", "_")

    plt.savefig(
        output_folder / f"example_{variable}_{safe_method}_{safe_date}.png",
        dpi=220,
    )
    plt.close()


def plot_variable_boxplots(clean):
    for variable in sorted(clean["variable"].unique()):
        temp = clean[clean["variable"] == variable].copy()

        plt.figure(figsize=(7, 5))
        plt.boxplot(temp["value"].dropna(), vert=True)

        plt.ylabel(variable)
        plt.title(f"Distribution of station observations: {variable}")
        plt.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(OUT_DIR / "figures" / f"boxplot_{variable}.png", dpi=200)
        plt.close()


# -------------------------------------------------------------------
# 9. Summary tables
# -------------------------------------------------------------------

def save_summary_tables(clean):
    clean.to_csv(OUT_DIR / "cleaned" / "cleaned_station_data_long.csv", index=False)

    station_locations = clean[["station_id", "lat", "lon"]].drop_duplicates()
    station_locations = station_locations.sort_values("station_id")
    station_locations.to_csv(OUT_DIR / "cleaned" / "station_locations_used.csv", index=False)

    variable_summary = (
        clean.groupby("variable")
        .agg(
            rows=("value", "size"),
            stations=("station_id", "nunique"),
            first_date=("date", "min"),
            last_date=("date", "max"),
            mean=("value", "mean"),
            median=("value", "median"),
            std=("value", "std"),
            min=("value", "min"),
            max=("value", "max"),
        )
        .reset_index()
    )

    variable_summary.to_csv(OUT_DIR / "cleaned" / "variable_source_summary.csv", index=False)

    daily_counts = (
        clean.groupby(["variable", "date"])
        .agg(stations=("station_id", "nunique"))
        .reset_index()
    )

    daily_counts.to_csv(OUT_DIR / "cleaned" / "daily_station_counts.csv", index=False)

    seasonal = clean.copy()
    seasonal["month"] = seasonal["date"].dt.month

    def season_from_month(m):
        if m in [12, 1, 2]:
            return "DJF"
        if m in [3, 4, 5]:
            return "MAM"
        if m in [6, 7, 8]:
            return "JJA"
        return "SON"

    seasonal["season"] = seasonal["month"].apply(season_from_month)

    seasonal_summary = (
        seasonal.groupby(["variable", "season"])
        .agg(
            rows=("value", "size"),
            stations=("station_id", "nunique"),
            mean=("value", "mean"),
            median=("value", "median"),
            std=("value", "std"),
            min=("value", "min"),
            max=("value", "max"),
        )
        .reset_index()
    )

    seasonal_summary.to_csv(OUT_DIR / "cleaned" / "station_seasonal_summary.csv", index=False)


# -------------------------------------------------------------------
# 10. Final sanity checks
# -------------------------------------------------------------------

def run_sanity_checks(clean, metadata):
    problems = []

    station_locations = clean[["station_id", "lat", "lon"]].drop_duplicates()

    bad_locations = station_locations[
        ~station_locations["lat"].between(LAT_MIN, LAT_MAX)
        | ~station_locations["lon"].between(LON_MIN, LON_MAX)
    ]

    if len(bad_locations) > 0:
        problems.append("Some stations are outside the CONUS bounding box.")

    # Check if suspicious AK/HI station names are present after strict CONUS matching.
    suspicious = station_locations[
        station_locations["station_id"].str.lower().str.startswith(("ak_", "hi_"), na=False)
    ]

    if len(suspicious) > 0:
        suspicious.to_csv(OUT_DIR / "logs" / "suspicious_ak_hi_stations.csv", index=False)
        problems.append("Some AK/HI station names are still present. Check suspicious_ak_hi_stations.csv.")

    expected_vars = set(VARIABLE_FILES.keys())
    actual_vars = set(clean["variable"].unique())

    missing_vars = expected_vars - actual_vars

    if missing_vars:
        problems.append(f"Missing variables: {sorted(missing_vars)}")

    check_rows = []

    for variable in sorted(actual_vars):
        temp = clean[clean["variable"] == variable]

        check_rows.append({
            "variable": variable,
            "rows": len(temp),
            "stations": temp["station_id"].nunique(),
            "first_date": temp["date"].min(),
            "last_date": temp["date"].max(),
            "min": temp["value"].min(),
            "max": temp["value"].max(),
            "mean": temp["value"].mean(),
        })

    checks = pd.DataFrame(check_rows)
    checks.to_csv(OUT_DIR / "logs" / "sanity_check_summary.csv", index=False)

    with open(OUT_DIR / "logs" / "sanity_check_notes.txt", "w") as f:
        if problems:
            f.write("Sanity check warnings:\n")
            for p in problems:
                f.write(f"- {p}\n")
        else:
            f.write("No major sanity check issues found.\n")

    return problems


# -------------------------------------------------------------------
# 11. Main
# -------------------------------------------------------------------

def main():
    make_dirs()

    print("\n====================================================")
    print("GNR 640 station-to-grid script v3")
    print("====================================================")

    print("\nChecking expected files...")

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Metadata file missing: {METADATA_FILE}")

    for variable, path in VARIABLE_FILES.items():
        if not path.exists():
            print(f"WARNING: Missing file for {variable}: {path.name}")
        else:
            print(f"Found: {path.name}")

    metadata = load_metadata()

    print("\nBuilding clean long-format station dataset...")
    clean = build_clean_station_dataset(metadata)

    print("\nClean dataset summary:")
    print(f"  Rows: {len(clean):,}")
    print(f"  Variables: {sorted(clean['variable'].unique())}")
    print(f"  Stations: {clean['station_id'].nunique()}")
    print(f"  Date range: {clean['date'].min().date()} to {clean['date'].max().date()}")

    print("\nSaving summary tables and figures...")
    save_summary_tables(clean)
    plot_station_locations(clean)
    plot_daily_station_counts(clean)
    plot_variable_boxplots(clean)

    print("\nRunning sanity checks...")
    problems = run_sanity_checks(clean, metadata)

    if problems:
        print("\nSanity check warnings:")
        for p in problems:
            print(f"  - {p}")
    else:
        print("  No major sanity check issues found.")

    print("\nRunning IDW gridding...")
    idw_log = run_all_idw(clean)

    if not idw_log.empty:
        print("\nIDW status summary:")
        print(idw_log.groupby(["variable", "status"]).size())

    if RUN_KRIGING:
        print("\nRunning optional Ordinary Kriging...")
        kriging_log = run_all_kriging(clean)

        if not kriging_log.empty:
            print("\nKriging status summary:")
            print(kriging_log.groupby(["variable", "method", "status"]).size())

    print("\n====================================================")
    print("Done.")
    print("====================================================")

    print(f"\nOutputs saved in: {OUT_DIR.resolve()}")

    print("\nCheck these files first:")
    print(f"1. {OUT_DIR / 'logs' / 'variable_file_audit.csv'}")
    print(f"2. {OUT_DIR / 'logs' / 'sanity_check_summary.csv'}")
    print(f"3. {OUT_DIR / 'cleaned' / 'variable_source_summary.csv'}")
    print(f"4. {OUT_DIR / 'cleaned' / 'station_locations_used.csv'}")
    print(f"5. {OUT_DIR / 'figures' / 'station_locations_used.png'}")
    print(f"6. {OUT_DIR / 'grids_netcdf'}")

    print("\nExpected result:")
    print("  You should now see all five variables, including soil_temperature.")
    print("  Station count should be close to the CONUS metadata count, not inflated by AK/HI mismatches.")


if __name__ == "__main__":
    main()
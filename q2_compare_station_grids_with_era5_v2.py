from pathlib import Path
import zipfile
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")


BASE_DIR = Path(".")
STATION_GRID_DIR = BASE_DIR / "outputs_station_grids_v3" / "grids_netcdf"
ERA5_DIR = BASE_DIR / "era5_downloads_2020"
OUT_DIR = BASE_DIR / "q2_era5_comparison_2020_v2"

YEAR = 2020

VARIABLES = [
    "air_temperature",
    "precipitation",
    "relative_humidity",
    "soil_temperature",
    "soil_moisture",
]


def make_dirs():
    for folder in [
        OUT_DIR,
        OUT_DIR / "aligned_netcdf",
        OUT_DIR / "figures",
        OUT_DIR / "logs",
        OUT_DIR / "logs" / "extracted_payloads",
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def is_zip_file(path):
    path = Path(path)

    try:
        with open(path, "rb") as f:
            first = f.read(4)
        return first[:2] == b"PK"
    except Exception:
        return False


def payload_files(raw_file):
    raw_file = Path(raw_file)

    if not is_zip_file(raw_file):
        return [raw_file]

    extract_dir = OUT_DIR / "logs" / "extracted_payloads" / raw_file.stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    existing = list(extract_dir.rglob("*.nc"))

    if existing:
        return sorted(existing)

    with zipfile.ZipFile(raw_file, "r") as z:
        z.extractall(extract_dir)

    extracted = list(extract_dir.rglob("*.nc"))

    if not extracted:
        raise ValueError(f"No NetCDF files found inside ZIP payload: {raw_file}")

    return sorted(extracted)


def open_dataset_robust(path):
    path = Path(path)

    for engine in [None, "netcdf4", "h5netcdf"]:
        try:
            if engine is None:
                return xr.open_dataset(path)
            return xr.open_dataset(path, engine=engine)
        except Exception:
            pass

    raise ValueError(f"Could not open NetCDF file: {path}")


def find_variable_name(ds, candidates):
    data_vars = list(ds.data_vars)
    lower_map = {v.lower(): v for v in data_vars}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    for var in data_vars:
        var_low = var.lower()

        for candidate in candidates:
            if candidate.lower() in var_low:
                return var

    for var in data_vars:
        attrs_text = " ".join(str(v).lower() for v in ds[var].attrs.values())

        for candidate in candidates:
            c = candidate.lower().replace("_", " ")

            if c in attrs_text:
                return var

    return None


def standardize_dataarray(da):
    rename_map = {}

    for old in ["valid_time", "date", "time"]:
        if old in da.coords or old in da.dims:
            if old != "time":
                rename_map[old] = "time"
            break

    for old in ["latitude", "lat"]:
        if old in da.coords or old in da.dims:
            if old != "lat":
                rename_map[old] = "lat"
            break

    for old in ["longitude", "lon"]:
        if old in da.coords or old in da.dims:
            if old != "lon":
                rename_map[old] = "lon"
            break

    if rename_map:
        da = da.rename(rename_map)

    allowed_dims = {"time", "lat", "lon"}

    for dim in list(da.dims):
        if dim not in allowed_dims:
            da = da.isel({dim: 0}, drop=True)

    if "lon" in da.coords:
        if float(da["lon"].max()) > 180:
            da = da.assign_coords(lon=((da["lon"] + 180) % 360) - 180)

    if "time" in da.coords:
        time_values = pd.to_datetime(da["time"].values)
        time_values = pd.to_datetime(time_values).normalize()
        da = da.assign_coords(time=time_values)

    if "lat" in da.coords:
        da = da.sortby("lat")

    if "lon" in da.coords:
        da = da.sortby("lon")

    if "time" in da.coords:
        da = da.sortby("time")
        da = da.sel(time=slice(f"{YEAR}-01-01", f"{YEAR}-12-31"))

        time_index = pd.Index(da["time"].values)
        if time_index.has_duplicates:
            da = da.isel(time=~time_index.duplicated())

    return da


def kelvin_to_celsius_if_needed(da):
    values = da.values
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return da

    if np.nanmedian(finite) > 100:
        return da - 273.15

    return da


def precipitation_to_mm_if_needed(da):
    values = da.values
    finite = values[np.isfinite(values)]

    if finite.size == 0:
        return da

    if np.nanmax(finite) < 10:
        return da * 1000.0

    return da


def relative_humidity_from_temp_and_dewpoint(t_c, td_c):
    es_td = np.exp((17.625 * td_c) / (243.04 + td_c))
    es_t = np.exp((17.625 * t_c) / (243.04 + t_c))

    rh = 100.0 * (es_td / es_t)
    rh = rh.clip(min=0, max=100)

    return rh.rename("relative_humidity")


def load_station_grid(variable):
    path = STATION_GRID_DIR / f"{variable}_idw.nc"

    if not path.exists():
        raise FileNotFoundError(f"Missing station grid: {path}")

    ds = open_dataset_robust(path)

    if variable in ds.data_vars:
        da = ds[variable]
    else:
        first_var = list(ds.data_vars)[0]
        da = ds[first_var].rename(variable)

    da = standardize_dataarray(da)
    da = da.sel(time=slice(f"{YEAR}-01-01", f"{YEAR}-12-31"))

    return da


def load_interpolated_from_raw_files(raw_files, candidates, station_template, label, transform=None):
    pieces = []

    for raw_file in raw_files:
        raw_file = Path(raw_file)
        found = False

        for nc_file in payload_files(raw_file):
            ds = open_dataset_robust(nc_file)
            var_name = find_variable_name(ds, candidates)

            if var_name is None:
                ds.close()
                continue

            print(f"  Reading {label} from {nc_file.name}")

            da = ds[var_name]
            da = standardize_dataarray(da)

            if transform is not None:
                da = transform(da)

            da_small = da.interp(
                lat=station_template["lat"],
                lon=station_template["lon"],
                method="linear",
            )

            da_small = da_small.load()
            da_small = da_small.rename(label)

            ds.close()

            pieces.append(da_small)
            found = True
            break

        if not found:
            raise ValueError(
                f"Could not find variable {label} in {raw_file.name}. "
                f"Candidates tried: {candidates}"
            )

    if not pieces:
        raise ValueError(f"No pieces loaded for {label}")

    out = xr.concat(
        pieces,
        dim="time",
        coords="minimal",
        compat="override",
        join="outer",
    )

    out = standardize_dataarray(out)

    return out


def get_era5_reference_for_variable(variable, station_template):
    if variable == "air_temperature":
        raw_files = sorted(ERA5_DIR.glob("era5_daily_mean_t2m_d2m_2020_Q*_conus.nc"))

        return load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["t2m", "2m_temperature", "2m temperature"],
            station_template=station_template,
            label="air_temperature",
            transform=kelvin_to_celsius_if_needed,
        )

    if variable == "relative_humidity":
        raw_files = sorted(ERA5_DIR.glob("era5_daily_mean_t2m_d2m_2020_Q*_conus.nc"))

        t_c = load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["t2m", "2m_temperature", "2m temperature"],
            station_template=station_template,
            label="air_temperature",
            transform=kelvin_to_celsius_if_needed,
        )

        td_c = load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["d2m", "2m_dewpoint_temperature", "2m dewpoint temperature"],
            station_template=station_template,
            label="dewpoint_temperature",
            transform=kelvin_to_celsius_if_needed,
        )

        t_c, td_c = xr.align(t_c, td_c, join="inner")

        return relative_humidity_from_temp_and_dewpoint(t_c, td_c)

    if variable == "precipitation":
        raw_files = sorted(ERA5_DIR.glob("era5_daily_sum_precipitation_2020_Q*_conus.nc"))

        return load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["tp", "total_precipitation", "total precipitation"],
            station_template=station_template,
            label="precipitation",
            transform=precipitation_to_mm_if_needed,
        )

    if variable == "soil_temperature":
        raw_files = sorted(ERA5_DIR.glob("era5land_daily_mean_soil_2020_*_conus.nc"))

        return load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["stl1", "soil_temperature_level_1", "soil temperature level 1"],
            station_template=station_template,
            label="soil_temperature",
            transform=kelvin_to_celsius_if_needed,
        )

    if variable == "soil_moisture":
        raw_files = sorted(ERA5_DIR.glob("era5land_daily_mean_soil_2020_*_conus.nc"))

        return load_interpolated_from_raw_files(
            raw_files=raw_files,
            candidates=["swvl1", "volumetric_soil_water_layer_1", "volumetric soil water layer 1"],
            station_template=station_template,
            label="soil_moisture",
            transform=None,
        )

    raise ValueError(f"Unknown variable: {variable}")


def clean_pair(station_da, era5_da):
    s = np.asarray(station_da.values).ravel()
    e = np.asarray(era5_da.values).ravel()

    mask = np.isfinite(s) & np.isfinite(e)

    return s[mask], e[mask]


def compute_metrics(station_da, era5_da, variable, group):
    s, e = clean_pair(station_da, era5_da)

    if len(s) == 0:
        return {
            "variable": variable,
            "group": group,
            "n": 0,
            "station_mean": np.nan,
            "era5_mean": np.nan,
            "bias_station_minus_era5": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "correlation": np.nan,
            "station_median": np.nan,
            "era5_median": np.nan,
            "station_std": np.nan,
            "era5_std": np.nan,
            "ks_statistic": np.nan,
            "ks_pvalue": np.nan,
        }

    diff = s - e

    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    bias = np.mean(diff)

    if np.std(s) == 0 or np.std(e) == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(s, e)[0, 1]

    if len(s) > 10:
        ks = ks_2samp(s, e, method="asymp")
        ks_stat = ks.statistic
        ks_pvalue = ks.pvalue
    else:
        ks_stat = np.nan
        ks_pvalue = np.nan

    return {
        "variable": variable,
        "group": group,
        "n": len(s),
        "station_mean": np.mean(s),
        "era5_mean": np.mean(e),
        "bias_station_minus_era5": bias,
        "mae": mae,
        "rmse": rmse,
        "correlation": corr,
        "station_median": np.median(s),
        "era5_median": np.median(e),
        "station_std": np.std(s),
        "era5_std": np.std(e),
        "ks_statistic": ks_stat,
        "ks_pvalue": ks_pvalue,
    }


def month_to_season(month):
    if month in [12, 1, 2]:
        return "DJF"
    if month in [3, 4, 5]:
        return "MAM"
    if month in [6, 7, 8]:
        return "JJA"
    return "SON"


def plot_scatter(variable, station_da, era5_da):
    s, e = clean_pair(station_da, era5_da)

    if len(s) == 0:
        return

    max_points = 50000

    if len(s) > max_points:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(s), max_points, replace=False)
        s_plot = s[idx]
        e_plot = e[idx]
    else:
        s_plot = s
        e_plot = e

    plt.figure(figsize=(6, 6))
    plt.scatter(e_plot, s_plot, s=4, alpha=0.25)

    low = min(np.nanmin(e_plot), np.nanmin(s_plot))
    high = max(np.nanmax(e_plot), np.nanmax(s_plot))

    plt.plot([low, high], [low, high], linestyle="--")

    plt.xlabel("ERA5 / ERA5-Land")
    plt.ylabel("Station-derived IDW grid")
    plt.title(f"Station grid vs ERA5: {variable}")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / f"scatter_{variable}.png", dpi=220)
    plt.close()


def plot_daily_spatial_mean(variable, station_da, era5_da):
    station_mean = station_da.mean(dim=["lat", "lon"], skipna=True)
    era5_mean = era5_da.mean(dim=["lat", "lon"], skipna=True)

    plt.figure(figsize=(11, 4))
    plt.plot(station_mean["time"], station_mean, label="Station IDW")
    plt.plot(era5_mean["time"], era5_mean, label="ERA5 / ERA5-Land")

    plt.xlabel("Date")
    plt.ylabel(variable)
    plt.title(f"Daily spatial mean: {variable}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / f"daily_spatial_mean_{variable}.png", dpi=220)
    plt.close()


def plot_mean_error_map(variable, diff_da):
    mean_diff = diff_da.mean(dim="time", skipna=True)

    plt.figure(figsize=(10, 6))
    mean_diff.plot()
    plt.title(f"Mean error map, Station - ERA5: {variable}")
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / f"mean_error_map_{variable}.png", dpi=220)
    plt.close()


def plot_seasonal_rmse(seasonal_df):
    seasons = ["DJF", "MAM", "JJA", "SON"]
    variables = list(seasonal_df["variable"].unique())

    x = np.arange(len(seasons))
    width = 0.14

    plt.figure(figsize=(10, 5))

    for i, variable in enumerate(variables):
        vals = []

        for season in seasons:
            row = seasonal_df[
                (seasonal_df["variable"] == variable)
                & (seasonal_df["group"] == season)
            ]

            if row.empty:
                vals.append(np.nan)
            else:
                vals.append(float(row["rmse"].iloc[0]))

        plt.bar(x + i * width, vals, width=width, label=variable)

    plt.xticks(x + width * (len(variables) - 1) / 2, seasons)
    plt.ylabel("RMSE")
    plt.title("Seasonal RMSE by variable")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / "seasonal_rmse_all_variables.png", dpi=220)
    plt.close()


def compare_one_variable(variable):
    print("\n" + "=" * 70)
    print(f"Comparing: {variable}")
    print("=" * 70)

    station_da = load_station_grid(variable)

    print(f"Station grid shape: {station_da.shape}")
    print(f"Station dates: {str(station_da.time.values[0])[:10]} to {str(station_da.time.values[-1])[:10]}")

    era5_da = get_era5_reference_for_variable(variable, station_da)

    station_da, era5_da = xr.align(station_da, era5_da, join="inner")

    diff_da = station_da - era5_da

    aligned = xr.Dataset(
        {
            f"station_{variable}": station_da,
            f"era5_{variable}": era5_da,
            f"difference_station_minus_era5_{variable}": diff_da,
        }
    )

    aligned_path = OUT_DIR / "aligned_netcdf" / f"aligned_station_era5_{variable}_2020.nc"
    aligned.to_netcdf(aligned_path)

    print(f"Aligned dates: {len(station_da.time)}")
    print(f"Saved aligned file: {aligned_path}")

    overall_row = compute_metrics(
        station_da=station_da,
        era5_da=era5_da,
        variable=variable,
        group="overall_2020",
    )

    seasonal_rows = []

    for season in ["DJF", "MAM", "JJA", "SON"]:
        months = [m for m in range(1, 13) if month_to_season(m) == season]

        st_season = station_da.sel(time=station_da["time"].dt.month.isin(months))
        er_season = era5_da.sel(time=era5_da["time"].dt.month.isin(months))

        seasonal_rows.append(
            compute_metrics(
                station_da=st_season,
                era5_da=er_season,
                variable=variable,
                group=season,
            )
        )

    monthly_rows = []

    for month in range(1, 13):
        st_month = station_da.sel(time=station_da["time"].dt.month == month)
        er_month = era5_da.sel(time=era5_da["time"].dt.month == month)

        monthly_rows.append(
            compute_metrics(
                station_da=st_month,
                era5_da=er_month,
                variable=variable,
                group=f"{YEAR}-{month:02d}",
            )
        )

    plot_scatter(variable, station_da, era5_da)
    plot_daily_spatial_mean(variable, station_da, era5_da)
    plot_mean_error_map(variable, diff_da)

    return overall_row, seasonal_rows, monthly_rows


def check_inputs():
    missing = []

    for variable in VARIABLES:
        station_path = STATION_GRID_DIR / f"{variable}_idw.nc"

        if not station_path.exists():
            missing.append(str(station_path))

    era5_files = list(ERA5_DIR.glob("*.nc"))

    if len(era5_files) == 0:
        missing.append(str(ERA5_DIR / "*.nc"))

    if missing:
        print("\nMissing files:")
        for item in missing:
            print(f"  - {item}")
        raise FileNotFoundError("Required input files are missing.")

    print("\nInput check passed.")
    print(f"Station grid folder: {STATION_GRID_DIR}")
    print(f"ERA5 folder: {ERA5_DIR}")
    print(f"ERA5 files found: {len(era5_files)}")


def main():
    make_dirs()

    print("\n======================================================")
    print("Q2 v2: Station-derived grids vs ERA5 / ERA5-Land")
    print("Memory-safe version")
    print("======================================================")

    check_inputs()

    overall_rows = []
    seasonal_rows_all = []
    monthly_rows_all = []

    for variable in VARIABLES:
        overall_row, seasonal_rows, monthly_rows = compare_one_variable(variable)

        overall_rows.append(overall_row)
        seasonal_rows_all.extend(seasonal_rows)
        monthly_rows_all.extend(monthly_rows)

    overall_df = pd.DataFrame(overall_rows)
    seasonal_df = pd.DataFrame(seasonal_rows_all)
    monthly_df = pd.DataFrame(monthly_rows_all)

    overall_df.to_csv(OUT_DIR / "metrics_overall.csv", index=False)
    seasonal_df.to_csv(OUT_DIR / "metrics_seasonal.csv", index=False)
    monthly_df.to_csv(OUT_DIR / "metrics_monthly.csv", index=False)

    plot_seasonal_rmse(seasonal_df)

    print("\nDone.")
    print(f"Outputs saved in: {OUT_DIR.resolve()}")

    print("\nMain output files:")
    print(f"1. {OUT_DIR / 'metrics_overall.csv'}")
    print(f"2. {OUT_DIR / 'metrics_seasonal.csv'}")
    print(f"3. {OUT_DIR / 'metrics_monthly.csv'}")
    print(f"4. {OUT_DIR / 'aligned_netcdf'}")
    print(f"5. {OUT_DIR / 'figures'}")

    print("\nOverall metrics preview:")
    cols = [
        "variable",
        "n",
        "bias_station_minus_era5",
        "mae",
        "rmse",
        "correlation",
        "ks_statistic",
        "ks_pvalue",
    ]

    print(overall_df[cols])


if __name__ == "__main__":
    main()
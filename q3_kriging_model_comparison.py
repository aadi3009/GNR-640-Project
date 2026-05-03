"""
Q3 - Interpolation model comparison

This script compares:
1. IDW baseline already generated in Q1/Q2
2. Ordinary Kriging with spherical variogram
3. Ordinary Kriging with exponential variogram
4. Ordinary Kriging with gaussian variogram

It uses selected 2020 dates only, because daily kriging for all 366 days
and all variables can be slow.

Inputs:
- outputs_station_grids_v3/cleaned/cleaned_station_data_long.csv
- q2_era5_comparison_2020_v2/aligned_netcdf/aligned_station_era5_*_2020.nc

Outputs:
- q3_kriging_model_comparison_2020/kriging_netcdf/
- q3_kriging_model_comparison_2020/model_metrics_overall.csv
- q3_kriging_model_comparison_2020/model_metrics_seasonal.csv
- q3_kriging_model_comparison_2020/model_winners.csv
- q3_kriging_model_comparison_2020/figures/
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp

warnings.filterwarnings("ignore")


# -------------------------------------------------------------------
# 1. Settings
# -------------------------------------------------------------------

BASE_DIR = Path(".")

STATION_DATA_PATH = (
    BASE_DIR
    / "outputs_station_grids_v3"
    / "cleaned"
    / "cleaned_station_data_long.csv"
)

Q2_ALIGNED_DIR = (
    BASE_DIR
    / "q2_era5_comparison_2020_v2"
    / "aligned_netcdf"
)

OUT_DIR = BASE_DIR / "q3_kriging_model_comparison_2020"

YEAR = 2020

VARIABLES = [
    "air_temperature",
    "precipitation",
    "relative_humidity",
    "soil_temperature",
    "soil_moisture",
]

VARIOGRAM_MODELS = [
    "spherical",
    "exponential",
    "gaussian",
]

# Important:
# Kriging for all 366 days can take time.
# This mode uses one representative date per month.
DATE_SELECTION_MODE = "monthly_15th"

# Minimum number of stations required to run kriging for a day.
MIN_STATIONS_FOR_KRIGING = 25

# If a kriging model predicts physically impossible values, clip them.
CLIP_OUTPUTS = True


# -------------------------------------------------------------------
# 2. Output folders
# -------------------------------------------------------------------

def make_dirs():
    folders = [
        OUT_DIR,
        OUT_DIR / "kriging_netcdf",
        OUT_DIR / "figures",
        OUT_DIR / "logs",
    ]

    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------------------------
# 3. Data loading
# -------------------------------------------------------------------

def load_station_observations():
    if not STATION_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing station data: {STATION_DATA_PATH}")

    df = pd.read_csv(STATION_DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].dt.year == YEAR].copy()

    expected_cols = {"date", "station_id", "lat", "lon", "variable", "value"}

    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in cleaned station data: {missing}")

    return df


def open_aligned_q2_file(variable):
    path = Q2_ALIGNED_DIR / f"aligned_station_era5_{variable}_2020.nc"

    if not path.exists():
        raise FileNotFoundError(f"Missing Q2 aligned file: {path}")

    ds = xr.open_dataset(path)

    station_var = f"station_{variable}"
    era5_var = f"era5_{variable}"

    if station_var not in ds.data_vars:
        raise ValueError(f"Missing {station_var} inside {path}")

    if era5_var not in ds.data_vars:
        raise ValueError(f"Missing {era5_var} inside {path}")

    return ds


def get_target_grid(variable):
    """
    Use the same 2-degree grid from Q2 aligned files.
    """
    ds = open_aligned_q2_file(variable)

    grid_lats = ds["lat"].values
    grid_lons = ds["lon"].values

    ds.close()

    return grid_lats, grid_lons


# -------------------------------------------------------------------
# 4. Date selection
# -------------------------------------------------------------------

def selected_dates_for_2020():
    if DATE_SELECTION_MODE == "monthly_15th":
        dates = pd.date_range(f"{YEAR}-01-15", f"{YEAR}-12-15", freq="MS")

        # pd.date_range with MS gives month-start; easier to manually create 15th.
        dates = [pd.Timestamp(YEAR, month, 15) for month in range(1, 13)]

        return dates

    if DATE_SELECTION_MODE == "monthly_start":
        return list(pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-01", freq="MS"))

    if DATE_SELECTION_MODE == "every_30_days":
        return list(pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31", freq="30D"))

    raise ValueError(f"Unknown DATE_SELECTION_MODE: {DATE_SELECTION_MODE}")


# -------------------------------------------------------------------
# 5. Ordinary Kriging
# -------------------------------------------------------------------

def ordinary_kriging_grid(day_df, grid_lats, grid_lons, variogram_model):
    """
    Run Ordinary Kriging using PyKrige.

    Coordinates are longitude/latitude in degrees.
    For this mini-project and a coarse 2-degree grid, this is acceptable.
    """

    try:
        from pykrige.ok import OrdinaryKriging
    except Exception as e:
        raise ImportError(
            "PyKrige is not installed. Run: pip install pykrige"
        ) from e

    ok = OrdinaryKriging(
        day_df["lon"].values,
        day_df["lat"].values,
        day_df["value"].values,
        variogram_model=variogram_model,
        verbose=False,
        enable_plotting=False,
        pseudo_inv=True,
    )

    z, ss = ok.execute(
        "grid",
        grid_lons,
        grid_lats,
    )

    return np.asarray(z, dtype=float)


def clip_variable_values(grid, variable):
    if not CLIP_OUTPUTS:
        return grid

    out = np.array(grid, dtype=float)

    if variable == "precipitation":
        out[out < 0] = 0

    elif variable == "relative_humidity":
        out[out < 0] = 0
        out[out > 100] = 100

    elif variable == "soil_moisture":
        out[out < 0] = 0
        out[out > 1.2] = 1.2

    elif variable in ["air_temperature", "soil_temperature"]:
        out[out < -80] = np.nan
        out[out > 80] = np.nan

    return out


def run_kriging_for_variable(variable, station_df):
    grid_lats, grid_lons = get_target_grid(variable)
    dates = selected_dates_for_2020()

    var_df = station_df[station_df["variable"] == variable].copy()

    logs = []
    output_datasets = {}

    for model in VARIOGRAM_MODELS:
        print(f"\nRunning Ordinary Kriging | {variable} | {model}")

        grids = []
        used_dates = []

        for date in dates:
            day = var_df[var_df["date"].dt.normalize() == date.normalize()].copy()

            day = (
                day.groupby(["lat", "lon"], as_index=False)
                .agg(value=("value", "mean"))
                .dropna(subset=["lat", "lon", "value"])
            )

            n_stations = len(day)

            if n_stations < MIN_STATIONS_FOR_KRIGING:
                logs.append(
                    {
                        "variable": variable,
                        "model": f"ok_{model}",
                        "date": date,
                        "status": "skipped_too_few_stations",
                        "stations": n_stations,
                    }
                )
                continue

            try:
                grid = ordinary_kriging_grid(
                    day_df=day,
                    grid_lats=grid_lats,
                    grid_lons=grid_lons,
                    variogram_model=model,
                )

                grid = clip_variable_values(grid, variable)

                grids.append(grid)
                used_dates.append(date)

                logs.append(
                    {
                        "variable": variable,
                        "model": f"ok_{model}",
                        "date": date,
                        "status": "success",
                        "stations": n_stations,
                    }
                )

                print(f"  {date.date()} success | stations: {n_stations}")

            except Exception as e:
                logs.append(
                    {
                        "variable": variable,
                        "model": f"ok_{model}",
                        "date": date,
                        "status": f"failed: {e}",
                        "stations": n_stations,
                    }
                )

                print(f"  {date.date()} failed: {e}")

        if grids:
            da = xr.DataArray(
                np.asarray(grids, dtype=float),
                dims=("time", "lat", "lon"),
                coords={
                    "time": pd.to_datetime(used_dates),
                    "lat": grid_lats,
                    "lon": grid_lons,
                },
                name=f"{variable}_ok_{model}",
                attrs={
                    "variable": variable,
                    "method": "ordinary_kriging",
                    "variogram_model": model,
                    "year": YEAR,
                },
            )

            ds = da.to_dataset()

            out_path = (
                OUT_DIR
                / "kriging_netcdf"
                / f"{variable}_ok_{model}_sampled_2020.nc"
            )

            ds.to_netcdf(out_path)

            output_datasets[f"ok_{model}"] = da

            print(f"  Saved: {out_path}")

    log_df = pd.DataFrame(logs)

    return output_datasets, log_df


# -------------------------------------------------------------------
# 6. Metrics
# -------------------------------------------------------------------

def clean_pair(a, b):
    x = np.asarray(a).ravel()
    y = np.asarray(b).ravel()

    mask = np.isfinite(x) & np.isfinite(y)

    return x[mask], y[mask]


def compute_metrics(candidate_da, era5_da, variable, method, group):
    x, y = clean_pair(candidate_da.values, era5_da.values)

    if len(x) == 0:
        return {
            "variable": variable,
            "method": method,
            "group": group,
            "n": 0,
            "bias_candidate_minus_era5": np.nan,
            "mae": np.nan,
            "rmse": np.nan,
            "correlation": np.nan,
            "candidate_mean": np.nan,
            "era5_mean": np.nan,
            "candidate_std": np.nan,
            "era5_std": np.nan,
            "ks_statistic": np.nan,
            "ks_pvalue": np.nan,
        }

    diff = x - y

    if np.std(x) == 0 or np.std(y) == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(x, y)[0, 1]

    if len(x) > 10:
        ks = ks_2samp(x, y, method="asymp")
        ks_stat = ks.statistic
        ks_pvalue = ks.pvalue
    else:
        ks_stat = np.nan
        ks_pvalue = np.nan

    return {
        "variable": variable,
        "method": method,
        "group": group,
        "n": len(x),
        "bias_candidate_minus_era5": np.mean(diff),
        "mae": np.mean(np.abs(diff)),
        "rmse": np.sqrt(np.mean(diff ** 2)),
        "correlation": corr,
        "candidate_mean": np.mean(x),
        "era5_mean": np.mean(y),
        "candidate_std": np.std(x),
        "era5_std": np.std(y),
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


def compare_methods_for_variable(variable, kriging_outputs):
    """
    Compare IDW and kriging outputs against ERA5 for only the sampled dates.
    """
    aligned_q2 = open_aligned_q2_file(variable)

    idw_da = aligned_q2[f"station_{variable}"]
    era5_da = aligned_q2[f"era5_{variable}"]

    overall_rows = []
    seasonal_rows = []

    # Use kriging dates as the common comparison dates.
    all_sample_dates = set()

    for da in kriging_outputs.values():
        for t in pd.to_datetime(da["time"].values):
            all_sample_dates.add(pd.Timestamp(t).normalize())

    sample_dates = sorted(all_sample_dates)

    if not sample_dates:
        aligned_q2.close()
        return pd.DataFrame(), pd.DataFrame()

    # IDW baseline on the same dates
    idw_sample = idw_da.sel(time=sample_dates)
    era5_sample = era5_da.sel(time=sample_dates)

    overall_rows.append(
        compute_metrics(
            candidate_da=idw_sample,
            era5_da=era5_sample,
            variable=variable,
            method="idw",
            group="overall_sampled_2020",
        )
    )

    for season in ["DJF", "MAM", "JJA", "SON"]:
        season_dates = [
            d for d in sample_dates
            if month_to_season(pd.Timestamp(d).month) == season
        ]

        if season_dates:
            seasonal_rows.append(
                compute_metrics(
                    candidate_da=idw_da.sel(time=season_dates),
                    era5_da=era5_da.sel(time=season_dates),
                    variable=variable,
                    method="idw",
                    group=season,
                )
            )

    # Kriging models
    for method, krig_da in kriging_outputs.items():
        common_times = pd.to_datetime(krig_da["time"].values)

        era5_common = era5_da.sel(time=common_times)

        krig_da, era5_common = xr.align(krig_da, era5_common, join="inner")

        overall_rows.append(
            compute_metrics(
                candidate_da=krig_da,
                era5_da=era5_common,
                variable=variable,
                method=method,
                group="overall_sampled_2020",
            )
        )

        for season in ["DJF", "MAM", "JJA", "SON"]:
            season_times = [
                t for t in pd.to_datetime(krig_da["time"].values)
                if month_to_season(pd.Timestamp(t).month) == season
            ]

            if season_times:
                seasonal_rows.append(
                    compute_metrics(
                        candidate_da=krig_da.sel(time=season_times),
                        era5_da=era5_da.sel(time=season_times),
                        variable=variable,
                        method=method,
                        group=season,
                    )
                )

    aligned_q2.close()

    return pd.DataFrame(overall_rows), pd.DataFrame(seasonal_rows)


# -------------------------------------------------------------------
# 7. Winner table and plots
# -------------------------------------------------------------------

def make_winner_table(metrics_df):
    rows = []

    for variable in sorted(metrics_df["variable"].unique()):
        temp = metrics_df[
            (metrics_df["variable"] == variable)
            & (metrics_df["group"] == "overall_sampled_2020")
        ].copy()

        temp = temp.dropna(subset=["rmse"])

        if temp.empty:
            continue

        best_rmse = temp.sort_values("rmse").iloc[0]
        best_corr = temp.sort_values("correlation", ascending=False).iloc[0]
        best_mae = temp.sort_values("mae").iloc[0]

        rows.append(
            {
                "variable": variable,
                "best_by_rmse": best_rmse["method"],
                "best_rmse": best_rmse["rmse"],
                "best_by_correlation": best_corr["method"],
                "best_correlation": best_corr["correlation"],
                "best_by_mae": best_mae["method"],
                "best_mae": best_mae["mae"],
            }
        )

    return pd.DataFrame(rows)


def plot_rmse_comparison(metrics_df):
    temp = metrics_df[metrics_df["group"] == "overall_sampled_2020"].copy()

    variables = sorted(temp["variable"].unique())
    methods = sorted(temp["method"].unique())

    x = np.arange(len(variables))
    width = 0.8 / max(len(methods), 1)

    plt.figure(figsize=(11, 5))

    for i, method in enumerate(methods):
        vals = []

        for variable in variables:
            row = temp[
                (temp["variable"] == variable)
                & (temp["method"] == method)
            ]

            if row.empty:
                vals.append(np.nan)
            else:
                vals.append(float(row["rmse"].iloc[0]))

        plt.bar(
            x + i * width,
            vals,
            width=width,
            label=method,
        )

    plt.xticks(
        x + width * (len(methods) - 1) / 2,
        variables,
        rotation=25,
        ha="right",
    )

    plt.ylabel("RMSE")
    plt.title("Q3 Model comparison: RMSE by variable")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / "model_comparison_rmse.png", dpi=220)
    plt.close()


def plot_correlation_comparison(metrics_df):
    temp = metrics_df[metrics_df["group"] == "overall_sampled_2020"].copy()

    variables = sorted(temp["variable"].unique())
    methods = sorted(temp["method"].unique())

    x = np.arange(len(variables))
    width = 0.8 / max(len(methods), 1)

    plt.figure(figsize=(11, 5))

    for i, method in enumerate(methods):
        vals = []

        for variable in variables:
            row = temp[
                (temp["variable"] == variable)
                & (temp["method"] == method)
            ]

            if row.empty:
                vals.append(np.nan)
            else:
                vals.append(float(row["correlation"].iloc[0]))

        plt.bar(
            x + i * width,
            vals,
            width=width,
            label=method,
        )

    plt.xticks(
        x + width * (len(methods) - 1) / 2,
        variables,
        rotation=25,
        ha="right",
    )

    plt.ylabel("Correlation")
    plt.title("Q3 Model comparison: correlation by variable")
    plt.legend(fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(OUT_DIR / "figures" / "model_comparison_correlation.png", dpi=220)
    plt.close()


def plot_method_by_variable(metrics_df):
    temp = metrics_df[metrics_df["group"] == "overall_sampled_2020"].copy()

    for variable in sorted(temp["variable"].unique()):
        sub = temp[temp["variable"] == variable].copy()
        sub = sub.sort_values("rmse")

        plt.figure(figsize=(8, 4))
        plt.bar(sub["method"], sub["rmse"])
        plt.ylabel("RMSE")
        plt.title(f"RMSE comparison for {variable}")
        plt.xticks(rotation=25, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            OUT_DIR / "figures" / f"rmse_methods_{variable}.png",
            dpi=220,
        )
        plt.close()


# -------------------------------------------------------------------
# 8. Input checks
# -------------------------------------------------------------------

def check_inputs():
    missing = []

    if not STATION_DATA_PATH.exists():
        missing.append(str(STATION_DATA_PATH))

    for variable in VARIABLES:
        q2_file = Q2_ALIGNED_DIR / f"aligned_station_era5_{variable}_2020.nc"
        if not q2_file.exists():
            missing.append(str(q2_file))

    if missing:
        print("\nMissing files:")
        for m in missing:
            print(f"  - {m}")

        raise FileNotFoundError("Required files are missing.")

    print("\nInput check passed.")
    print(f"Station observations: {STATION_DATA_PATH}")
    print(f"Q2 aligned folder: {Q2_ALIGNED_DIR}")


# -------------------------------------------------------------------
# 9. Main
# -------------------------------------------------------------------

def main():
    make_dirs()

    print("\n======================================================")
    print("Q3: IDW vs Ordinary Kriging model comparison")
    print("======================================================")

    check_inputs()

    station_df = load_station_observations()

    print(f"\nLoaded station observations: {len(station_df):,} rows")
    print(f"Date range: {station_df['date'].min().date()} to {station_df['date'].max().date()}")

    all_logs = []
    all_overall = []
    all_seasonal = []

    for variable in VARIABLES:
        kriging_outputs, log_df = run_kriging_for_variable(variable, station_df)

        if not log_df.empty:
            all_logs.append(log_df)

        overall_df, seasonal_df = compare_methods_for_variable(
            variable=variable,
            kriging_outputs=kriging_outputs,
        )

        if not overall_df.empty:
            all_overall.append(overall_df)

        if not seasonal_df.empty:
            all_seasonal.append(seasonal_df)

    if all_logs:
        logs = pd.concat(all_logs, ignore_index=True)
    else:
        logs = pd.DataFrame()

    if all_overall:
        overall_metrics = pd.concat(all_overall, ignore_index=True)
    else:
        overall_metrics = pd.DataFrame()

    if all_seasonal:
        seasonal_metrics = pd.concat(all_seasonal, ignore_index=True)
    else:
        seasonal_metrics = pd.DataFrame()

    logs.to_csv(OUT_DIR / "logs" / "kriging_run_log.csv", index=False)
    overall_metrics.to_csv(OUT_DIR / "model_metrics_overall.csv", index=False)
    seasonal_metrics.to_csv(OUT_DIR / "model_metrics_seasonal.csv", index=False)

    winner_df = make_winner_table(overall_metrics)
    winner_df.to_csv(OUT_DIR / "model_winners.csv", index=False)

    if not overall_metrics.empty:
        plot_rmse_comparison(overall_metrics)
        plot_correlation_comparison(overall_metrics)
        plot_method_by_variable(overall_metrics)

    print("\nDone.")
    print(f"Outputs saved in: {OUT_DIR.resolve()}")

    print("\nMain output files:")
    print(f"1. {OUT_DIR / 'model_metrics_overall.csv'}")
    print(f"2. {OUT_DIR / 'model_metrics_seasonal.csv'}")
    print(f"3. {OUT_DIR / 'model_winners.csv'}")
    print(f"4. {OUT_DIR / 'logs' / 'kriging_run_log.csv'}")
    print(f"5. {OUT_DIR / 'figures'}")
    print(f"6. {OUT_DIR / 'kriging_netcdf'}")

    if not winner_df.empty:
        print("\nWinner summary:")
        print(winner_df)

    if not overall_metrics.empty:
        print("\nOverall metrics preview:")
        show_cols = [
            "variable",
            "method",
            "n",
            "bias_candidate_minus_era5",
            "mae",
            "rmse",
            "correlation",
            "ks_statistic",
            "ks_pvalue",
        ]
        print(overall_metrics[show_cols])


if __name__ == "__main__":
    main()
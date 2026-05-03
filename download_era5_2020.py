"""
Download ERA5 / ERA5-Land daily reference data for GNR640 project.

This script downloads smaller chunks concurrently so that CDS request-size limits
are not exceeded.

Downloads:
1. ERA5 daily mean 2m temperature + 2m dewpoint temperature
2. ERA5 daily sum total precipitation
3. ERA5-Land daily mean soil temperature level 1 + volumetric soil water layer 1

For now, this downloads 2020 only.
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import traceback

import cdsapi


# -------------------------------------------------------------------
# Settings
# -------------------------------------------------------------------

OUT_DIR = Path("era5_downloads_2020")
OUT_DIR.mkdir(exist_ok=True)

YEAR = "2020"

# CONUS bounding box: [North, West, South, East]
AREA = [50, -125, 24, -66]

# Keep this low. Do not use 10+ workers.
MAX_WORKERS = 2

MONTHS_ALL = [
    "01", "02", "03", "04", "05", "06",
    "07", "08", "09", "10", "11", "12"
]

DAYS_ALL = [
    "01", "02", "03", "04", "05", "06", "07", "08", "09",
    "10", "11", "12", "13", "14", "15", "16", "17", "18",
    "19", "20", "21", "22", "23", "24", "25", "26", "27",
    "28", "29", "30", "31"
]

QUARTERS = {
    "Q1": ["01", "02", "03"],
    "Q2": ["04", "05", "06"],
    "Q3": ["07", "08", "09"],
    "Q4": ["10", "11", "12"],
}


# -------------------------------------------------------------------
# Request builders
# -------------------------------------------------------------------

def era5_atmos_request(months):
    """
    ERA5 single-levels daily mean:
    2m temperature + 2m dewpoint temperature.
    """
    return {
        "product_type": "reanalysis",
        "variable": [
            "2m_dewpoint_temperature",
            "2m_temperature",
        ],
        "year": YEAR,
        "month": months,
        "day": DAYS_ALL,
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }


def era5_precip_request(months):
    """
    ERA5 single-levels daily sum:
    Total precipitation.
    """
    return {
        "product_type": "reanalysis",
        "variable": [
            "total_precipitation",
        ],
        "year": YEAR,
        "month": months,
        "day": DAYS_ALL,
        "daily_statistic": "daily_sum",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }


def era5land_soil_request(months):
    """
    ERA5-Land daily mean:
    Soil temperature level 1 + volumetric soil water layer 1.
    """
    return {
        "product_type": "reanalysis",
        "variable": [
            "soil_temperature_level_1",
            "volumetric_soil_water_layer_1",
        ],
        "year": YEAR,
        "month": months,
        "day": DAYS_ALL,
        "daily_statistic": "daily_mean",
        "time_zone": "utc+00:00",
        "frequency": "1_hourly",
        "area": AREA,
    }


# -------------------------------------------------------------------
# Download function
# -------------------------------------------------------------------

def download_one(task):
    """
    One CDS download task.
    """
    dataset = task["dataset"]
    request = task["request"]
    target = task["target"]

    target_path = OUT_DIR / target

    if target_path.exists() and target_path.stat().st_size > 0:
        return f"SKIPPED existing file: {target_path}"

    client = cdsapi.Client()

    print(f"\nSubmitting: {target}")
    print(f"Dataset: {dataset}")
    print(f"Months: {request['month']}")

    try:
        client.retrieve(dataset, request, str(target_path))
        return f"SUCCESS: {target_path}"

    except Exception as e:
        error_file = OUT_DIR / f"{target}.error.txt"

        with open(error_file, "w", encoding="utf-8") as f:
            f.write(str(e))
            f.write("\n\n")
            f.write(traceback.format_exc())

        return f"FAILED: {target}. Error saved to {error_file}"


# -------------------------------------------------------------------
# Create tasks
# -------------------------------------------------------------------

def build_tasks():
    tasks = []

    era5_dataset = "derived-era5-single-levels-daily-statistics"
    era5land_dataset = "derived-era5-land-daily-statistics"

    # 1. ERA5 t2m + d2m by quarter
    for q, months in QUARTERS.items():
        tasks.append({
            "dataset": era5_dataset,
            "request": era5_atmos_request(months),
            "target": f"era5_daily_mean_t2m_d2m_{YEAR}_{q}_conus.nc",
        })

    # 2. ERA5 precipitation by quarter
    # Even if full-year may work, quarters are safer.
    for q, months in QUARTERS.items():
        tasks.append({
            "dataset": era5_dataset,
            "request": era5_precip_request(months),
            "target": f"era5_daily_sum_precipitation_{YEAR}_{q}_conus.nc",
        })

    # 3. ERA5-Land soil variables by month
    # ERA5-Land is higher resolution, so monthly chunks are safer.
    for month in MONTHS_ALL:
        tasks.append({
            "dataset": era5land_dataset,
            "request": era5land_soil_request([month]),
            "target": f"era5land_daily_mean_soil_{YEAR}_{month}_conus.nc",
        })

    return tasks


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main():
    print("Starting ERA5 / ERA5-Land downloads for 2020")
    print(f"Output folder: {OUT_DIR.resolve()}")
    print(f"Concurrent workers: {MAX_WORKERS}")

    tasks = build_tasks()

    print(f"\nTotal tasks: {len(tasks)}")
    print("Tasks:")
    for t in tasks:
        print(f"  - {t['target']}")

    print("\nSubmitting tasks...")
    start = time.time()

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(download_one, task): task
            for task in tasks
        }

        for future in as_completed(future_to_task):
            result = future.result()
            results.append(result)
            print(result)

    elapsed = (time.time() - start) / 60

    print("\nDownload run finished.")
    print(f"Elapsed time: {elapsed:.1f} minutes")

    print("\nSummary:")
    for r in results:
        print(r)

    print("\nNext step:")
    print("Once files are downloaded, we will merge the chunks and compare ERA5 with your station-derived grids.")


if __name__ == "__main__":
    main()
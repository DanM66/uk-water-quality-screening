"""
EA WATER QUALITY ARCHIVE -- TURBIDITY COVERAGE ASSESSMENT

Purpose: determine how much turbidity monitoring data actually
exists per England catchment, to assess whether there's enough
calibration data to fit a catchment-pressure -> water-quality
model (per-catchment record counts, date ranges, station density).

This is a standalone Python script, NOT part of the Google Earth
Engine pipeline -- it's tabular/API work, run in a normal Python
environment with internet access.

BEFORE RUNNING THE FULL PULL: run just the verify_api_access()
step first. The exact query parameter names below are confirmed
for EA's bathing-water and hydrology APIs (same underlying LDA
platform), but have NOT been independently verified against the
main Water Quality Archive endpoint specifically -- environment.
data.gov.uk isn't reachable from the sandbox this was written in,
so this has not been execution-tested. If the verify step returns
an unexpected shape, adjust the endpoint/parameters against the
live API documentation at:
  https://environment.data.gov.uk/water-quality/view/doc/reference

Requirements: pip install requests pandas geopandas shapely
"""

import requests
import pandas as pd
import time
import sys

BASE_URL = "https://environment.data.gov.uk/water-quality/data"
PAGE_SIZE = 2000  # EA APIs typically cap page size somewhere in this range;
                   # verify_api_access() will surface the real limit if this is wrong.

# Turbidity determinand code (0.4-digit determinand codes are how the
# Water Quality Explorer's own UI filters -- e.g. 0061 = pH, 0076 =
# temperature, per its documented FAQ). This specific code for
# turbidity has NOT been independently confirmed against the live
# API -- confirm via the Water Quality Explorer UI
# (https://environment.data.gov.uk/water-quality/) by filtering to
# "Turbidity" and reading its determinand code before trusting this.
TURBIDITY_DETERMINAND_LABEL = "Turbidity"


def verify_api_access():
    """
    Minimal, single-page request to confirm the endpoint and
    parameter names actually work before committing to a bulk pull.
    Run this FIRST. Print the raw response and inspect it by hand.
    """
    url = f"{BASE_URL}/measurement.json"
    params = {
        "determinand.label": TURBIDITY_DETERMINAND_LABEL,
        "_limit": 5,
    }

    print(f"Requesting: {url} with params {params}")
    response = requests.get(url, params=params, timeout=30)

    print(f"Status code: {response.status_code}")
    print(f"Response URL actually called: {response.url}")

    if response.status_code != 200:
        print("FAILED -- do not proceed to the bulk pull. Inspect the")
        print("response body below and check the live API reference docs.")
        print(response.text[:2000])
        return None

    data = response.json()
    print("Top-level keys:", list(data.keys()))

    items = data.get("items") or data.get("result", {}).get("items")
    if not items:
        print("No 'items' found in expected shape -- inspect full response:")
        print(data)
        return None

    print(f"Got {len(items)} sample records. First record:")
    print(items[0])
    return data


def pull_all_turbidity_measurements(max_pages=None):
    """
    Paginated pull of all turbidity measurements. Only run this
    after verify_api_access() succeeds and you've confirmed the
    response shape matches what this function expects.

    max_pages: cap for a partial/test run before committing to a
    full national pull (the full pull could be large -- the archive
    has been documented at ~58k sampling points / ~58M measurements
    total across ALL determinands combined, so turbidity alone is a
    much smaller subset, but still worth capping while testing).
    """
    all_records = []
    offset = 0
    page = 0

    while True:
        params = {
            "determinand.label": TURBIDITY_DETERMINAND_LABEL,
            "_limit": PAGE_SIZE,
            "_offset": offset,
        }
        response = requests.get(f"{BASE_URL}/measurement.json", params=params, timeout=60)

        if response.status_code != 200:
            print(f"Request failed at offset {offset}: {response.status_code}")
            break

        data = response.json()
        items = data.get("items", [])

        if not items:
            print(f"No more items at offset {offset} -- pull complete.")
            break

        all_records.extend(items)
        page += 1
        print(f"Page {page}: {len(items)} records (running total: {len(all_records)})")

        offset += PAGE_SIZE

        if max_pages is not None and page >= max_pages:
            print(f"Stopping early: reached max_pages={max_pages} (test run).")
            break

        time.sleep(0.2)  # polite delay between requests

    return pd.DataFrame(all_records)


def summarise_by_catchment(measurements_df, catchments_gdf, catchment_id_col, catchment_name_col):
    """
    Spatially join measurement sampling points to catchment polygons
    and summarise coverage per catchment.

    catchments_gdf: a GeoDataFrame of England catchment boundaries
    (e.g. Defra WFD Operational or Management Catchments, downloaded
    from the Catchment Data Explorer / data.gov.uk as shapefile or
    GeoJSON, loaded via geopandas.read_file()).

    Expects measurements_df to contain sampling point easting/northing
    or lat/lon columns -- the exact column names depend on what the
    API actually returns; inspect verify_api_access()'s output first
    and adjust the column names below to match.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    # ADJUST these column names once you've seen the real API response
    # shape from verify_api_access().
    easting_col = "samplingPoint.easting"
    northing_col = "samplingPoint.northing"

    if easting_col not in measurements_df.columns:
        print(f"Expected column '{easting_col}' not found. Actual columns:")
        print(measurements_df.columns.tolist())
        sys.exit(1)

    geometry = [
        Point(xy) for xy in zip(measurements_df[easting_col], measurements_df[northing_col])
    ]
    points_gdf = gpd.GeoDataFrame(measurements_df, geometry=geometry, crs="EPSG:27700")

    joined = gpd.sjoin(points_gdf, catchments_gdf, how="left", predicate="within")

    summary = (
        joined.groupby(catchment_name_col)
        .agg(
            n_measurements=("dateTime", "count") if "dateTime" in joined.columns else ("geometry", "count"),
            n_sampling_points=(easting_col, "nunique"),
        )
        .reset_index()
        .sort_values("n_measurements", ascending=False)
    )

    total_catchments = len(catchments_gdf)
    covered_catchments = summary[catchment_name_col].nunique()

    print(f"\nCatchments with ANY turbidity data: {covered_catchments} / {total_catchments}")
    print(f"Catchments with NO turbidity data: {total_catchments - covered_catchments}")
    print("\nTop 10 best-covered catchments:")
    print(summary.head(10).to_string(index=False))
    print("\nBottom 10 covered catchments (excluding zero-coverage):")
    print(summary.tail(10).to_string(index=False))

    return summary


if __name__ == "__main__":
    print("=== Step 1: verify API access ===")
    result = verify_api_access()

    if result is None:
        print("\nStop here. Fix the endpoint/parameters before proceeding.")
        sys.exit(1)

    print("\n=== Step 2: test pull (5 pages) ===")
    print("Once this looks right, remove max_pages=5 for a full national pull.")
    df = pull_all_turbidity_measurements(max_pages=5)
    df.to_csv("turbidity_measurements_test.csv", index=False)
    print(f"\nSaved {len(df)} records to turbidity_measurements_test.csv")
    print("Inspect this file, confirm column names, THEN wire in catchment")
    print("boundaries and call summarise_by_catchment().")

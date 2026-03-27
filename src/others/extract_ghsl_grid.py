"""
Extract built-up area and population from GHSL for each grid cell and year.
Output: data/processed/ghsl_grid.csv
"""
import geopandas as gpd
import pandas as pd
import rasterio
import rasterio.mask
import numpy as np
import os

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
GRID_PATH = os.path.join(BASE_DIR, "data", "admin", "Grid_10km_Clipped.shp")
# Example GHSL built-up rasters (change as needed)
GHSL_BUILT_PATHS = {
    1975: os.path.join(BASE_DIR, "data", "raster", "GHS_BUILT_S_E1975_GLOBE_R2023A_54009_100_V1_0.tif"),
    1990: os.path.join(BASE_DIR, "data", "raster", "GHS_BUILT_S_E1990_GLOBE_R2023A_54009_100_V1_0.tif"),
    2000: os.path.join(BASE_DIR, "data", "raster", "GHS_BUILT_S_E2000_GLOBE_R2023A_54009_100_V1_0.tif"),
    2014: os.path.join(BASE_DIR, "data", "raster", "GHS_BUILT_S_E2014_GLOBE_R2023A_54009_100_V1_0.tif")
}
# Example GHSL population rasters (optional)
GHSL_POP_PATHS = {
    1975: os.path.join(BASE_DIR, "data", "raster", "GHS_POP_E1975_GLOBE_R2023A_54009_100_V1_0.tif"),
    1990: os.path.join(BASE_DIR, "data", "raster", "GHS_POP_E1990_GLOBE_R2023A_54009_100_V1_0.tif"),
    2000: os.path.join(BASE_DIR, "data", "raster", "GHS_POP_E2000_GLOBE_R2023A_54009_100_V1_0.tif"),
    2015: os.path.join(BASE_DIR, "data", "raster", "GHS_POP_E2015_GLOBE_R2023A_54009_100_V1_0.tif")
}
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "ghsl_grid.csv")

GHSL_YEARS = [1975, 1990, 2000, 2014]  # Built-up; pop: 1975, 1990, 2000, 2015


def extract_ghsl():
    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    results = []
    for year in GHSL_YEARS:
        built_path = GHSL_BUILT_PATHS.get(year)
        pop_path = GHSL_POP_PATHS.get(year)
        if not os.path.exists(built_path):
            print(f"Missing built-up raster for {year}: {built_path}")
            continue
        with rasterio.open(built_path) as src_built:
            pop_data = None
            if pop_path and os.path.exists(pop_path):
                with rasterio.open(pop_path) as src_pop:
                    pop_data = src_pop.read(1)
            for idx, row in grid.iterrows():
                geom = [row.geometry]
                grid_id = row['Grid_ID'] if 'Grid_ID' in row else row.get('Id', idx)
                # Built-up area extraction
                built_mask, _ = rasterio.mask.mask(src_built, geom, crop=True, filled=True, nodata=0)
                built_area_px = np.sum(built_mask[0] > 0)  # GHSL built-up: >0 means built-up
                # Population extraction (if available)
                pop_sum = None
                if pop_path and os.path.exists(pop_path):
                    pop_mask, _ = rasterio.mask.mask(src_pop, geom, crop=True, filled=True, nodata=0)
                    pop_sum = float(np.nansum(pop_mask[0]))
                results.append({
                    "Grid_ID": grid_id,
                    "year": year,
                    "builtup_px": int(built_area_px),
                    "pop_sum": pop_sum if pop_sum is not None else np.nan
                })
    df = pd.DataFrame(results)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved GHSL data to {OUT_PATH}")

if __name__ == "__main__":
    extract_ghsl()


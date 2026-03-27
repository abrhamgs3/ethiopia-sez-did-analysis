"""
Extract annual forest loss/gain from Hansen Global Forest Change for each grid cell.
Output: data/processed/hansen_forest_change_grid.csv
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
HANSEN_LOSS_PATH = os.path.join(BASE_DIR, "data", "raster", "Hansen_GFC_lossyear.tif")  # 1 band, year of loss (0 = no loss)
HANSEN_GAIN_PATH = os.path.join(BASE_DIR, "data", "raster", "Hansen_GFC_gain.tif")      # 1 band, 1 = gain, 0 = no gain
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "hansen_forest_change_grid.csv")

# Years available in Hansen (loss: 2001-2022)
YEARS = list(range(2001, 2023))

def extract_forest_change():
    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    results = []
    with rasterio.open(HANSEN_LOSS_PATH) as src_loss, rasterio.open(HANSEN_GAIN_PATH) as src_gain:
        for idx, row in grid.iterrows():
            geom = [row.geometry]
            grid_id = row['Grid_ID'] if 'Grid_ID' in row else row.get('Id', idx)
            # Mask loss raster
            loss_data, _ = rasterio.mask.mask(src_loss, geom, crop=True, filled=True, nodata=0)
            gain_data, _ = rasterio.mask.mask(src_gain, geom, crop=True, filled=True, nodata=0)
            loss_years = loss_data[0]
            gain = gain_data[0]
            for year in YEARS:
                loss_count = np.sum(loss_years == (year - 2000))  # Hansen encodes 2001 as 1, 2002 as 2, ...
                gain_count = np.sum(gain == 1) if year == 2012 else 0  # Gain is not annual, assign to 2012 (midpoint)
                results.append({
                    "Grid_ID": grid_id,
                    "year": year,
                    "forest_loss_px": int(loss_count),
                    "forest_gain_px": int(gain_count) if gain_count else 0
                })
    df = pd.DataFrame(results)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved forest change data to {OUT_PATH}")

if __name__ == "__main__":
    extract_forest_change()

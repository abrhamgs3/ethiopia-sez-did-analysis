# ============================================================
# SEZ GRID-YEAR EXTRACTION FOR RING-BASED ANALYSIS
# ============================================================
# Purpose:
#   Build a clean grid-year panel for SEZ analysis with:
#   1) unique grid cells (no duplicate grid assignment across parks)
#   2) nearest-park distance assignment
#   3) true controls outside 20 km of all parks
#   4) annual NDVI/EVI, climate, NTL, population
#   5) annual landcover shares from MODIS MCD12Q1
#
# Output:
#   data/processed/sez_grid_assignment.geojson
#   data/processed/sez_ring_grid_year_panel.csv
#
# Main analysis logic this supports:
#   - treated ring: 0_3km or 0_5km
#   - comparison rings: 3_5km, 5_10km, 10_20km
#   - never-exposed controls: control_outside_20km
# ============================================================

import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------
# Optional Earth Engine import
# -----------------------------
USE_GEE = True
try:
    import ee
except Exception:
    USE_GEE = False

# ============================================================
# CONFIG
# ============================================================

GRID_PATH = "data/admin/Grid_10km_Clipped.shp"
ADMIN_PATH = "data/admin/eth_admbnda_adm3_csa_bofedb_2021.shp"

ASSIGNMENT_OUT = "data/processed/sez_grid_assignment.geojson"
PANEL_OUT = "data/processed/sez_ring_grid_year_panel.csv"

EE_PROJECT = "ee-abrhamgs33"
START_YEAR = 2013
END_YEAR = 2024
CHUNK_SIZE = 3000

os.makedirs("data/processed", exist_ok=True)

# Park metadata
parks_data = [
    {"Park": "Bole Lemi", "Region": "Addis Ababa", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2015, "lon": 38.85, "lat": 8.91},
    {"Park": "Hawassa", "Region": "Sidama", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2015, "lon": 38.48, "lat": 7.06},
    {"Park": "Kombolcha", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2016, "lon": 39.74, "lat": 11.08},
    {"Park": "Mekelle", "Region": "Tigray", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2016, "lon": 39.49, "lat": 13.48},
    {"Park": "Adama", "Region": "Oromia", "Owner": "Public", "Sector": "Textile/Machinery", "year_oper": 2018, "lon": 39.27, "lat": 8.53},
    {"Park": "Jimma", "Region": "Oromia", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 36.83, "lat": 7.67},
    {"Park": "Bahir Dar", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 37.39, "lat": 11.60},
    {"Park": "Debre Berhan", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 39.52, "lat": 9.68},
    {"Park": "Dire Dawa", "Region": "Dire Dawa", "Owner": "Public", "Sector": "Mixed", "year_oper": 2017, "lon": 41.86, "lat": 9.59},
    {"Park": "Kilinto", "Region": "Addis Ababa", "Owner": "Public", "Sector": "Pharmaceutical", "year_oper": 2015, "lon": 38.77, "lat": 8.88},
    {"Park": "Eastern", "Region": "Oromia", "Owner": "Private", "Sector": "Mixed/Building", "year_oper": 2014, "lon": 38.90, "lat": 8.78},
    {"Park": "DBL", "Region": "Oromia", "Owner": "Private", "Sector": "Apparel", "year_oper": 2015, "lon": 38.92, "lat": 8.77},
    {"Park": "Huajian", "Region": "Oromia", "Owner": "Private", "Sector": "Footwear", "year_oper": 2014, "lon": 38.88, "lat": 8.80},
    {"Park": "George Shoe", "Region": "Addis Ababa", "Owner": "Private", "Sector": "Leather", "year_oper": 2016, "lon": 38.82, "lat": 8.90},
]

# Ring assignment uses nearest park only
def classify_ring(distance_km: float) -> str:
    if distance_km <= 3:
        return "0_3km"
    elif distance_km <= 5:
        return "3_5km"
    elif distance_km <= 10:
        return "5_10km"
    elif distance_km <= 20:
        return "10_20km"
    else:
        return "control_outside_20km"


# ============================================================
# EARTH ENGINE HELPERS
# ============================================================

def initialize_ee():
    if not USE_GEE:
        raise ImportError("earthengine-api is not installed.")
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)


def get_vegetation(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    return (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(start, end)
        .median()
        .multiply(0.0001)
        .select(["NDVI", "EVI"])
    )


def get_ntl_robust(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"

    viirs = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").filterDate(start, end)
    if viirs.size().getInfo() > 0:
        return viirs.median().select("avg_rad").rename("NTL")

    dmsp = ee.ImageCollection("NOAA/DMSP-OLS/NIGHTTIME_LIGHTS").filterDate(start, end)
    if dmsp.size().getInfo() > 0:
        img = dmsp.median()
        bands = img.bandNames().getInfo()
        if "stable_lights" in bands:
            return img.select("stable_lights").rename("NTL")
        if "avg_vis" in bands:
            return img.select("avg_vis").rename("NTL")

    return ee.Image.constant(0).rename("NTL")


def get_population(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    pop = ee.ImageCollection("WorldPop/GP/100m/pop").filterDate(start, end)
    if pop.size().getInfo() > 0:
        return pop.mosaic().rename("population")
    return ee.Image.constant(0).rename("population")


def get_climate(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    climate = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(start, end).median()
    temp = climate.select("temperature_2m").subtract(273.15).rename("temp_c")
    precip = climate.select("total_precipitation_sum").multiply(1000).rename("precip_mm")
    return temp.addBands(precip)


def get_landcover_shares(year: int):
    """
    MODIS annual landcover shares using MCD12Q1 LC_Type1.
    The reducer is mean over 0/1 masks, so output is area share.
    """
    lc = (
        ee.ImageCollection("MODIS/061/MCD12Q1")
        .filter(ee.Filter.calendarRange(year, year, "year"))
        .first()
        .select("LC_Type1")
    )

    forest = lc.remap([1, 2, 3, 4, 5], [1, 1, 1, 1, 1], 0).rename("forest_share")
    shrub = lc.remap([6, 7], [1, 1], 0).rename("shrub_share")
    grass = lc.remap([8, 9, 10], [1, 1, 1], 0).rename("grass_share")
    cropland = lc.eq(12).rename("cropland_share")
    urban = lc.eq(13).rename("urban_share")
    water = lc.eq(0).rename("water_share")
    barren = lc.eq(16).rename("barren_share")

    return forest.addBands([shrub, grass, cropland, urban, water, barren])


# ============================================================
# 1. BUILD UNIQUE GRID ASSIGNMENT
# ============================================================

def build_grid_assignment() -> gpd.GeoDataFrame:
    print("Step 1: Loading shapefiles and computing nearest-park assignment...")

    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    admin = gpd.read_file(ADMIN_PATH).to_crs("EPSG:4326")

    if "Grid_ID" not in grid.columns:
        if "Id" in grid.columns:
            grid["Grid_ID"] = grid["Id"]
        else:
            grid["Grid_ID"] = np.arange(1, len(grid) + 1)

    # Work in meters
    grid_proj = grid.to_crs("EPSG:3857").copy()
    grid_proj["centroid"] = grid_proj.geometry.centroid

    parks_gdf = gpd.GeoDataFrame(
        parks_data,
        geometry=[Point(p["lon"], p["lat"]) for p in parks_data],
        crs="EPSG:4326"
    ).to_crs("EPSG:3857")

    # Distance matrix: rows = grids, cols = parks
    dist_cols = []
    for idx, park in parks_gdf.iterrows():
        col = f"dist_{idx}"
        grid_proj[col] = grid_proj["centroid"].distance(park.geometry) / 1000.0
        dist_cols.append(col)

    dist_matrix = grid_proj[dist_cols].to_numpy()
    nearest_idx = dist_matrix.argmin(axis=1)
    nearest_dist = dist_matrix.min(axis=1)

    # Attach nearest-park metadata
    nearest_parks = parks_gdf.iloc[nearest_idx].reset_index(drop=True)

    out = grid.copy()
    out["distance_to_park_km"] = nearest_dist
    out["ring"] = [classify_ring(d) for d in nearest_dist]

    # Unique nearest park assignment
    out["Park"] = nearest_parks["Park"].values
    out["Region"] = nearest_parks["Region"].values
    out["Owner"] = nearest_parks["Owner"].values
    out["Sector"] = nearest_parks["Sector"].values
    out["year_oper"] = nearest_parks["year_oper"].values
    out["park_lon"] = nearest_parks["lon"].values
    out["park_lat"] = nearest_parks["lat"].values

    # Controls are outside 20km of all parks
    control_mask = out["ring"] == "control_outside_20km"
    out.loc[control_mask, "Park"] = "None"
    out.loc[control_mask, "Region"] = "None"
    out.loc[control_mask, "Owner"] = "None"
    out.loc[control_mask, "Sector"] = "None"
    out.loc[control_mask, "year_oper"] = 0
    out.loc[control_mask, "park_lon"] = np.nan
    out.loc[control_mask, "park_lat"] = np.nan

    # Analysis-ready fields
    out["cohort"] = out["year_oper"].fillna(0).astype(int)
    out["ever_exposed"] = (out["ring"] != "control_outside_20km").astype(int)
    out["control_flag"] = (out["ring"] == "control_outside_20km").astype(int)
    out["unit_id"] = out["Grid_ID"].astype(str)

    # Attach admin name if available
    if "ADM3_EN" in admin.columns:
        admin_small = admin[["ADM3_EN", "geometry"]].copy()
        out = gpd.sjoin(out, admin_small, how="left", predicate="within")
        if "index_right" in out.columns:
            out = out.drop(columns=["index_right"])
        out["ADM3_EN"] = out["ADM3_EN"].fillna("Unknown")
    else:
        out["ADM3_EN"] = "Unknown"

    out.to_file(ASSIGNMENT_OUT, driver="GeoJSON")
    print(f"Saved assignment file to {ASSIGNMENT_OUT}")
    print(out["ring"].value_counts(dropna=False))
    return out


# ============================================================
# 2. EXTRACT ANNUAL GRID-YEAR PANEL
# ============================================================

def extract_grid_year_panel(assign_gdf: gpd.GeoDataFrame):
    print("\nStep 2: Starting Earth Engine extraction...")
    initialize_ee()

    elevation = ee.Image("USGS/SRTMGL1_003").select("elevation").rename("elevation_m")
    all_years = []

    assign_gdf = assign_gdf.copy()
    assign_gdf["ADM3_EN"] = assign_gdf["ADM3_EN"].fillna("Unknown")

    keep_cols = [
        "Grid_ID", "unit_id", "ADM3_EN",
        "Park", "Region", "Owner", "Sector",
        "year_oper", "cohort",
        "ring", "distance_to_park_km", "ever_exposed", "control_flag",
        "NDVI", "EVI", "NTL", "population", "temp_c", "precip_mm", "elevation_m",
        "forest_share", "shrub_share", "grass_share",
        "cropland_share", "urban_share", "water_share", "barren_share",
        "year"
    ]

    for year in range(START_YEAR, END_YEAR + 1):
        print(f"Processing year {year}...")

        veg = get_vegetation(year)
        ntl = get_ntl_robust(year)
        pop = get_population(year)
        climate = get_climate(year)
        lc = get_landcover_shares(year)

        combined = veg.addBands([ntl, pop, climate, elevation, lc])

        year_chunks = []

        for i in range(0, len(assign_gdf), CHUNK_SIZE):
            j = min(i + CHUNK_SIZE, len(assign_gdf))
            print(f"  Batch {i} to {j}...")

            chunk = assign_gdf.iloc[i:j].copy()

            try:
                fc = ee.FeatureCollection(chunk.__geo_interface__["features"])
                reduced = combined.reduceRegions(
                    collection=fc,
                    reducer=ee.Reducer.mean(),
                    scale=500
                ).getInfo()

                batch_df = pd.DataFrame([f["properties"] for f in reduced["features"]])
                batch_df["year"] = year
                cols = [c for c in keep_cols if c in batch_df.columns]
                batch_df = batch_df[cols].copy()
                year_chunks.append(batch_df)

            except Exception as e:
                print(f"FAILED batch {i}-{j}: {e}")

        if year_chunks:
            year_df = pd.concat(year_chunks, ignore_index=True)
            all_years.append(year_df)

            temp = pd.concat(all_years, ignore_index=True)
            temp.to_csv(PANEL_OUT, index=False)
            print(f"Checkpoint saved to {PANEL_OUT}")

    if not all_years:
        raise RuntimeError("No yearly data extracted.")

    out = pd.concat(all_years, ignore_index=True)

    # Final analysis-ready columns
    out["treated_0_3km"] = (out["ring"] == "0_3km").astype(int)
    out["treated_3_5km"] = (out["ring"] == "3_5km").astype(int)
    out["treated_5_10km"] = (out["ring"] == "5_10km").astype(int)
    out["treated_10_20km"] = (out["ring"] == "10_20km").astype(int)
    out["post"] = (out["year"] >= out["cohort"]).astype(int)
    out.loc[out["cohort"] == 0, "post"] = 0
    out["event_time"] = out["year"] - out["cohort"]
    out.loc[out["cohort"] == 0, "event_time"] = np.nan

    out.to_csv(PANEL_OUT, index=False)
    print(f"\nSaved final grid-year panel to {PANEL_OUT}")
    print(f"Shape: {out.shape}")


# ============================================================
# MAIN
# ============================================================

def main():
    assign_gdf = build_grid_assignment()
    extract_grid_year_panel(assign_gdf)


if __name__ == "__main__":
    main()
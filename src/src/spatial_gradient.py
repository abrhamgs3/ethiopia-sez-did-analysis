import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely import wkt
import numpy as np
import os

# DEFINITIVE RESEARCH ARTIFACT
PROCESSED_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\processed\eep_processed.csv"
GRADIENT_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\processed\gradient_final_assessment.csv"

# Metadata for 14 parks (Centroids)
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

def calculate_spatial_bins():
    print("[spatial_gradient] Loading processed panel...")
    df = pd.read_csv(PROCESSED_PATH)
    df["Grid_ID"] = df["Grid_ID"].astype(int)
    
    # 1. Map each grid to its nearest park DISTANCE
    grid_geom = df.drop_duplicates("Grid_ID")[["Grid_ID", "geometry"]].copy()
    grid_geom["geometry"] = grid_geom["geometry"].apply(wkt.loads)
    gdf = gpd.GeoDataFrame(grid_geom, geometry="geometry", crs="EPSG:4326")
    
    # Project to metric CRS for accurate distance (UTM 37N)
    gdf_metric = gdf.to_crs("EPSG:32637")
    
    # Parks centroids
    parks_gdf = gpd.GeoDataFrame(
        parks_data,
        geometry=[Point(p["lon"], p["lat"]) for p in parks_data],
        crs="EPSG:4326"
    ).to_crs("EPSG:32637")
    
    print("[spatial_gradient] Calculating distances...")
    # Calculate distance for each grid to nearest park
    all_parks_union = parks_gdf.geometry.union_all()
    gdf_metric["dist_km"] = gdf_metric.geometry.centroid.distance(all_parks_union) / 1000.0
    
    # Binning
    bins = [0, 2.5, 5.5, 10.5, 20.5, 1000000] 
    labels = ["Core", "Inner", "Outer", "Regional", "Distant"]
    gdf_metric["spatial_bin"] = pd.cut(gdf_metric["dist_km"], bins=bins, labels=labels, include_lowest=True)
    
    print(gdf_metric["spatial_bin"].value_counts())

    print("[spatial_gradient] Merging...")
    # Ensuring Grid_ID matches in type for the merge
    gdf_metric["Grid_ID"] = gdf_metric["Grid_ID"].astype(int)
    
    # Merge using index if possible or just explicit join
    df_merged = df.merge(gdf_metric[["Grid_ID", "dist_km", "spatial_bin"]], on="Grid_ID", how="left")
    
    # Check Mekelle specifically in internal memory before saving
    mekelle_test = df_merged[df_merged["ADM3_EN"] == "Mekelle"]
    print(f"Mekelle test result (dist_km): {mekelle_test['dist_km'].iloc[0] if not mekelle_test.empty else 'N/A'}")
    print(f"Mekelle bin: {mekelle_test['spatial_bin'].iloc[0] if not mekelle_test.empty else 'N/A'}")

    df_merged.to_csv(GRADIENT_PATH, index=False)
    print(f"[spatial_gradient] Final Saved Counts:\n{df_merged['spatial_bin'].value_counts()}")

if __name__ == "__main__":
    calculate_spatial_bins()

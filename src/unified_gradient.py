"""
Unified Spatial Gradient Pipeline - Final Stabilization.
Combines pre-processing, land-cover analysis, and ATT modeling into one atomic process.
"""
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely import wkt
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import WLS
import os

# DEFINITIVE ABSOLUTE PATHS
PROCESSED_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\processed\eep_processed.csv"
SHAPE_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\admin\Grid_10km_Clipped.shp"
OUT_ATTS = r"c:\Users\Lenovo\Desktop\AGU\SEZ\results\gradient_atts.csv"
OUT_TRANS = r"c:\Users\Lenovo\Desktop\AGU\SEZ\results\landcover_transitions.csv"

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

def run_unified_pipeline():
    print("[unified_gradient] Loading longitudinal panel...")
    df = pd.read_csv(PROCESSED_PATH)
    # FORCING CONSERVATIVE TYPE CONSISTENCY
    df["Grid_ID"] = pd.to_numeric(df["Grid_ID"], errors='coerce').fillna(0).astype(int)
    print(f"  Panel Loaded: {len(df)} records across {df['Grid_ID'].nunique()} grids.")
    
    # 1. SPATIAL BUFFERING
    print("[unified_gradient] Buffering (loading grid geometry from shapefile)...")
    grid_shapes = gpd.read_file(SHAPE_PATH)
    grid_shapes["Grid_ID"] = pd.to_numeric(grid_shapes["Grid_ID"], errors='coerce').fillna(0).astype(int)
    
    # Calculate Distances to nearest SEZ
    parks_gdf = gpd.GeoDataFrame(
        parks_data, geometry=[Point(p["lon"], p["lat"]) for p in parks_data], crs="EPSG:4326"
    ).to_crs("EPSG:32637")
    grid_metric = grid_shapes.to_crs("EPSG:32637")
    
    all_parks_union = parks_gdf.geometry.union_all()
    grid_shapes["dist_km"] = grid_metric.geometry.centroid.distance(all_parks_union) / 1000.0
    
    bins = [0, 2.5, 5.5, 10.5, 20.5, 1000000] 
    labels = ["Core", "Inner", "Outer", "Regional", "Distant"]
    grid_shapes["spatial_bin"] = pd.cut(grid_shapes["dist_km"], bins=bins, labels=labels, include_lowest=True)
    
    print(f"  Grid Buffer Counts:\n{grid_shapes['spatial_bin'].value_counts()}")
    
    # Merge Buffer Labels into Panel
    print("[unified_gradient] Merging buffer labels into panel...")
    df = df.merge(grid_shapes[["Grid_ID", "dist_km", "spatial_bin"]], on="Grid_ID", how="inner")
    df["spatial_bin"] = df["spatial_bin"].astype(str)
    print(f"  Panel with buffers: {len(df)} records.")
    print(f"  Panel Buffer Tally:\n{df['spatial_bin'].value_counts()}")
    
    # 2. LAND-COVER TRANSITIONS
    print("[unified_gradient] Analyzing land-cover transitions...")
    baseline = df[df["year"] == 2013][["Grid_ID", "landcover", "spatial_bin"]].rename(columns={"landcover": "lc_base"})
    terminal = df[df["year"] == 2024][["Grid_ID", "landcover"]].rename(columns={"landcover": "lc_term"})
    lc_merged = baseline.merge(terminal, on="Grid_ID", how="inner")
    
    LC_MAP = {10: "Trees", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Barren", 80: "Water"}
    
    if not lc_merged.empty:
        lc_merged["lc_base_name"] = lc_merged["lc_base"].map(LC_MAP).fillna("Other")
        lc_merged["lc_term_name"] = lc_merged["lc_term"].map(LC_MAP).fillna("Other")
        lc_merged["transition"] = lc_merged["lc_base_name"] + " -> " + lc_merged["lc_term_name"]
        
        trans_results = []
        for b in ["Core", "Inner", "Outer", "Regional"]:
            sub_lc = lc_merged[lc_merged["spatial_bin"] == b]
            if sub_lc.empty: continue
            counts = sub_lc["transition"].value_counts()
            for trans, count in counts.items():
                trans_results.append({"Bin": b, "Transition": trans, "Count": count, "Pct": count / len(sub_lc)})
        
        trans_df = pd.DataFrame(trans_results)
        trans_df.to_csv(OUT_TRANS, index=False)
        print(f"  Saved {len(trans_df)} transitions to {OUT_TRANS}")
    
    # 3. ATT ESTIMATION (Distance Decay)
    print("[unified_gradient] Modeling distance-decay ATTs...")
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    att_results = []
    
    for b in ["Core", "Inner", "Outer", "Regional"]:
        print(f"  Buffer: {b}...")
        sub = df[(df["spatial_bin"] == b) | (df["spatial_bin"] == "Distant")].copy()
        
        n_treated = len(sub[sub["spatial_bin"] == b])
        if n_treated < 1: 
            print(f"    Skipping {b}: 0 observations.")
            continue
        
        sub["treated_local"] = (sub["spatial_bin"] == b).astype(float)
        sub["post"] = sub["post"].fillna(0).astype(float)
        sub["did_local"] = sub["treated_local"] * sub["post"]
        
        for dv in ["NDVI", "EVI"]:
            y = sub[dv].fillna(sub[dv].mean())
            X_cols = ["treated_local", "post", "did_local"] + covariates
            X = sm.add_constant(sub[X_cols].astype(float))
            X = X.loc[:, X.nunique() > 1]
            
            try:
                # Robust weight handling
                w = sub["weight"] if "weight" in sub.columns else np.ones(len(sub))
                model = sm.WLS(y, X, weights=w)
                
                # Use cluster robust if enough grids, otherwise HC1
                if sub["Grid_ID"].nunique() > 50:
                    res = model.fit(cov_type="cluster", cov_kwds={"groups": sub["Grid_ID"]})
                else:
                    res = model.fit(cov_type="HC1")
                    
                att_results.append({
                    "Bin": b, "Outcome": dv, "ATT": res.params["did_local"],
                    "SE": res.bse["did_local"], "pvalue": res.pvalues["did_local"]
                })
                print(f"    SUCCESS: {dv} ATT={res.params['did_local']:.4f} (p={res.pvalues['did_local']:.3f})")
            except Exception as e:
                print(f"    FAILURE: {dv} : {e}")
                
    final_atts = pd.DataFrame(att_results)
    final_atts.to_csv(OUT_ATTS, index=False)
    print(f"[unified_gradient] Saved {len(final_atts)} results to {OUT_ATTS}")
    print(final_atts.to_string(index=False))

if __name__ == "__main__":
    run_unified_pipeline()

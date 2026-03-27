"""
Extended Analysis Module for SEZ Environmental Impact.

Implements:
1. Distance-Decay Analysis (Second-Level Spillover).
2. Mechanism Search (NTL vs NDVI interaction).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.regression.linear_model import WLS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# ---------------------------------------------------------------------------
# 1. Distance-Decay Analysis
# ---------------------------------------------------------------------------

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points in km."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def run_distance_decay():
    print("[extended_analysis] Running Distance-Decay Analysis...")
    df = pd.read_csv(PROCESSED_PATH)
    
    # Identify SEZ Centers (mean of centroids for each park)
    sez_centers = df[df["SEZ"] == 1].groupby("industrial_park_name")[["centroid_lat", "centroid_lon"]].mean()
    
    # For each grid, find distance to nearest SEZ center
    def get_min_dist(row):
        dists = haversine_distance(row["centroid_lat"], row["centroid_lon"], 
                                   sez_centers["centroid_lat"], sez_centers["centroid_lon"])
        return dists.min()
    
    # We only need to calculate for unique Grid_IDs to save time
    unique_grids = df[["Grid_ID", "centroid_lat", "centroid_lon"]].drop_duplicates()
    print(f"  Calculating distances for {len(unique_grids)} unique grids...")
    unique_grids["dist_to_sez"] = unique_grids.apply(get_min_dist, axis=1)
    
    df = df.merge(unique_grids[["Grid_ID", "dist_to_sez"]], on="Grid_ID", how="left")
    
    # Define Distance Bins (Third-Level effect)
    # Host is SEZ=1. 
    # Adjacent is SEZ=2.
    # Second-Level: Control (SEZ=0) grids that are between 15km and 40km
    df["second_level"] = 0
    # Use 15km as threshold for 'Adjacent' usually, so 15-40km is 'Second-Level'
    df.loc[(df["SEZ"] == 0) & (df["dist_to_sez"] > 15) & (df["dist_to_sez"] <= 40), "second_level"] = 1
    
    # Filter for Control vs Second Level
    sub = df[df["SEZ"].isin([0])].copy()
    # Post is already defined in dataset
    sub["sl_post"] = sub["second_level"] * sub["post"]
    
    # Run WLS
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    # Add Fixed Effects
    year_dums = pd.get_dummies(sub["year"], prefix="yr", drop_first=True, dtype=float)
    dist_dums = pd.get_dummies(sub["district_id"], prefix="dist", drop_first=True, dtype=float)
    
    # Keep only dummies with variation
    sub_fe = pd.concat([sub, year_dums, dist_dums], axis=1)
    rhs = ["second_level", "post", "sl_post"] + covariates + list(year_dums.columns)
    X = sm.add_constant(sub_fe[rhs].astype(float))
    y = sub_fe["NDVI"].astype(float)
    
    model = WLS(y, X, weights=sub_fe["weight"])
    res = model.fit(cov_type="cluster", cov_kwds={"groups": sub_fe["Grid_ID"]})
    
    print("\n  === Second-Level Spillover (15-40km) Results (NDVI) ===")
    print(res.summary2().tables[1].loc["sl_post"].to_frame().T)
    
    # ---------------------------------------------------------------------------
    # 2. Mechanism Search: Land Abandonment vs Intensification
    # ---------------------------------------------------------------------------
    print("\n[extended_analysis] Running Mechanism Search (NTL vs NDVI)...")
    
    # Calculate pre/post means per grid
    grid_means = df.groupby(["Grid_ID", "SEZ", "post"])[["NDVI", "NighttimeLight_nW"]].mean().unstack()
    grid_means.columns = [f"{col}_{p}" for col, p in grid_means.columns]
    
    # Change = Post - Pre
    grid_means["delta_NDVI"] = grid_means["NDVI_1"] - grid_means["NDVI_0"]
    grid_means["delta_NTL"] = grid_means["NighttimeLight_nW_1"] - grid_means["NighttimeLight_nW_0"]
    
    grid_means = grid_means.reset_index().dropna(subset=["delta_NDVI", "delta_NTL"])
    
    print("\n  Correlation between ΔNDVI and ΔNTL by Zone:")
    for zone, label in zip([1, 2, 0], ["Host", "Adjacent", "Control"]):
        z_df = grid_means[grid_means["SEZ"] == zone]
        corr = z_df["delta_NDVI"].corr(z_df["delta_NTL"])
        print(f"    {label:10s}: {corr:8.4f}")
        
    # Visualization: Mechanism Scatter
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=grid_means[grid_means["SEZ"].isin([1, 2])], 
                    x="delta_NTL", y="delta_NDVI", hue="SEZ", alpha=0.5, palette="viridis")
    plt.axvline(0, color="red", linestyle="--", alpha=0.3)
    plt.axhline(0, color="red", linestyle="--", alpha=0.3)
    plt.title("Mechanism Search: Change in Economic Activity (NTL) vs Vegetation (NDVI)")
    plt.xlabel("Change in Nighttime Lights (ΔNTL)")
    plt.ylabel("Change in NDVI (ΔNDVI)")
    
    plt.savefig(os.path.join(FIGURES_DIR, "mechanism_scatter.png"), dpi=300, bbox_inches="tight")
    print(f"  Saved mechanism scatter to {FIGURES_DIR}")
    
    # Interpretation logic
    spillover_means = grid_means[grid_means["SEZ"] == 2]
    abandonment_count = len(spillover_means[(spillover_means["delta_NTL"] < 0) & (spillover_means["delta_NDVI"] > 0)])
    total_spillover = len(spillover_means)
    
    print(f"\n  Evidence for Land Abandonment in Spillover Zone (ΔNTL < 0 & ΔNDVI > 0):")
    print(f"    {abandonment_count} / {total_spillover} grids ({100*abandonment_count/total_spillover:.1f}%)")

if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    run_distance_decay()

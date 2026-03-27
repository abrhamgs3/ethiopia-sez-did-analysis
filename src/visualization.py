"""
Visualization Module for SEZ Environmental Impact Analysis.

Generates:
  1. Trend plots for EVI and NDVI
  2. Event-study coefficient plots
  3. Pre/post entropy balance diagnostic plots
  4. Spatial map showing treated, control, and spillover districts
"""

import os
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
from shapely import wkt


# ---------------------------------------------------------------------------
# Paths and config
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# 1. Trend plots
# ---------------------------------------------------------------------------
def plot_trends(df: pd.DataFrame):
    """Plot annual weighted means of EVI/NDVI by SEZ category."""
    print("  Generating trend plots ...")
    
    # Map SEZ integer to label
    sez_map = {0: "Control", 1: "Treated", 2: "Spillover"}
    
    for dv in ["EVI", "NDVI"]:
        # Calculate weighted mean per year and SEZ category
        weighted_means = []
        for (year, sez), group in df.groupby(["year", "SEZ"]):
            if group["weight"].sum() > 0:
                wm = np.average(group[dv], weights=group["weight"])
                weighted_means.append({"year": year, "Group": sez_map[sez], dv: wm})
        
        trend_df = pd.DataFrame(weighted_means)

        plt.figure(figsize=(10, 6))
        sns.lineplot(data=trend_df, x="year", y=dv, hue="Group", 
                     marker="o", linewidth=2.5)
        
        plt.title(f"Annual Weighted Mean {dv} by SEZ Group", fontsize=14)
        plt.xlabel("Year", fontsize=12)
        plt.ylabel(f"Mean {dv}", fontsize=12)
        plt.xticks(sorted(df["year"].unique()))
        
        # Add a vertical patch to indicate typical treatment rollout (2014-2018)
        plt.axvspan(2014, 2018, color="gray", alpha=0.1, label="Rollout Period")
        
        plt.legend()
        plt.tight_layout()
        
        out = os.path.join(FIG_DIR, f"trend_{dv.lower()}.png")
        plt.savefig(out, dpi=300)
        plt.close()
        print(f"    Saved {out}")


# ---------------------------------------------------------------------------
# 2. Event-study plots
# ---------------------------------------------------------------------------
def plot_event_studies():
    """Plot event-study coefficients with confidence intervals."""
    print("  Generating event-study plots ...")
    
    for dv in ["EVI", "NDVI"]:
        path = os.path.join(RESULTS_DIR, f"event_study_{dv.lower()}.csv")
        if not os.path.exists(path):
            print(f"    Missing {path}, skipping event-study plot")
            continue
            
        cdf = pd.read_csv(path)
        
        plt.figure(figsize=(10, 6))
        
        # Plot coefficients and error bars
        plt.errorbar(
            cdf["event_time"], cdf["coef"],
            yerr=[cdf["coef"] - cdf["ci_lo"], cdf["ci_hi"] - cdf["coef"]],
            fmt="o", capsize=5, capthick=2, markersize=8, color="navy"
        )
        
        # Reference lines
        plt.axhline(0, color="black", linestyle="--", linewidth=1.5)
        plt.axvline(-1, color="maroon", linestyle="--", linewidth=1.5, 
                    label="Reference (t=-1)")
        plt.axvspan(-1, cdf["event_time"].max(), 
                    color="green", alpha=0.05, label="Post-treatment")
        
        plt.title(f"Event Study: Impact of SEZ on {dv}", fontsize=14)
        plt.xlabel("Years relative to SEZ opening", fontsize=12)
        plt.ylabel("Coefficient (ATT)", fontsize=12)
        plt.legend()
        plt.tight_layout()
        
        out = os.path.join(FIG_DIR, f"event_study_{dv.lower()}.png")
        plt.savefig(out, dpi=300)
        plt.close()
        print(f"    Saved {out}")


# ---------------------------------------------------------------------------
# 3. Balance Diagnostics Plot
# ---------------------------------------------------------------------------
def plot_balance(df: pd.DataFrame):
    """Plot standardized mean differences before/after entropy balancing."""
    print("  Generating balance diagnostics plot ...")
    
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    
    # Use earliest year cross-section per Grid_ID (same logic as matching.py)
    idx = df.groupby("Grid_ID")["year"].idxmin()
    cs = df.loc[idx].copy()
    
    treated_cs = cs[cs["treated"] == 1]
    control_cs = cs[cs["treated"] == 0]
    
    rows = []
    for c in covariates:
        t_mean = treated_cs[c].mean()
        c_unw = control_cs[c].mean()
        c_w = np.average(control_cs[c], weights=control_cs["weight"])
        sd = control_cs[c].std() + 1e-8
        
        smd_bef = (t_mean - c_unw) / sd
        smd_aft = (t_mean - c_w) / sd
        
        rows.append({"Covariate": c, "SMD": smd_bef, "Sample": "Unweighted"})
        rows.append({"Covariate": c, "SMD": smd_aft, "Sample": "Weighted"})
        
    smd_df = pd.DataFrame(rows)
    
    plt.figure(figsize=(9, 5))
    sns.stripplot(data=smd_df, x="SMD", y="Covariate", hue="Sample",
                  dodge=True, marker="o", size=10, palette=["#d95f02", "#1b9e77"])
    
    plt.axvline(0, color="gray", linestyle="--")
    plt.title("Covariate Balance Before/After Entropy Balancing", fontsize=14)
    plt.xlabel("Standardized Mean Difference (Treated - Control)", fontsize=12)
    plt.ylabel("")
    plt.tight_layout()
    
    out = os.path.join(FIG_DIR, "balance_check.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print(f"    Saved {out}")


# ---------------------------------------------------------------------------
# 4. Spatial Map
# ---------------------------------------------------------------------------
def plot_map(df: pd.DataFrame):
    """Create a map showing NDVI change and SEZ boundaries."""
    print("  Generating spatial NDVI change map ...")
    
    if "geometry" not in df.columns:
        print("    No 'geometry' column found, skipping map")
        return
        
    print("    Calculating NDVI change (post - pre) ...")
    # Calculate pre and post NDVI
    pre = df[df["post"] == 0].groupby("Grid_ID")["NDVI"].mean().rename("pre_ndvi")
    post = df[df["post"] == 1].groupby("Grid_ID")["NDVI"].mean().rename("post_ndvi")
    
    delta = pd.concat([pre, post], axis=1)
    delta["delta_ndvi"] = delta["post_ndvi"] - delta["pre_ndvi"]
    delta = delta.dropna(subset=["delta_ndvi"])
    
    idx = df.groupby("Grid_ID")["year"].idxmin()
    gdf_df = df.loc[idx, ["Grid_ID", "SEZ", "geometry"]].copy()
    
    gdf_df = gdf_df.merge(delta["delta_ndvi"], on="Grid_ID", how="left")
    
    try:
        print("    Parsing geometries ...")
        gdf_df["geometry"] = gdf_df["geometry"].apply(wkt.loads)
        gdf = gpd.GeoDataFrame(gdf_df, geometry="geometry", crs="EPSG:4326")
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # Plot NDVI Change (Choropleth)
        # Handle zero variation to avoid matplotlib exceptions
        vmax = gdf["delta_ndvi"].abs().quantile(0.95)
        if pd.isna(vmax) or vmax <= 0: 
            vmax = 0.05 # manual fallback to show small changes if quantile is 0
        
        gdf.plot(column="delta_ndvi", cmap="PiYG", vmin=-vmax, vmax=vmax,
                 ax=ax, legend=True, 
                 legend_kwds={'label': "Change in NDVI (Post - Pre)",
                              'orientation': "vertical",
                              'shrink': 0.7})
                                 
        # Overlay Spillover Outlines
        gdf[gdf["SEZ"] == 2].boundary.plot(ax=ax, color="orange", linewidth=1.0, label="Spillover")
                                 
        # Overlay Treated Outlines
        gdf[gdf["SEZ"] == 1].boundary.plot(ax=ax, color="blue", linewidth=1.5, label="SEZ")
                                 
        plt.title("Observed Change in NDVI & SEZ Locations", fontsize=16)
        ax.set_axis_off()
        
        # Legend for boundaries
        import matplotlib.patches as mpatches
        import matplotlib.lines as mlines
        handles = [
            mlines.Line2D([], [], color="blue", linewidth=2.5, label="SEZ (Treated)"),
            mlines.Line2D([], [], color="orange", linewidth=1.5, label="Adjacent (Spillover)")
        ]
        ax.legend(handles=handles, loc="lower right", frameon=True)
        
        plt.tight_layout()
        out = os.path.join(FIG_DIR, "sez_map.png")
        plt.savefig(out, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"    Saved {out}")
    except Exception as e:
        print(f"    Failed to plot map: {e}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_plots(processed_path: str = PROCESSED_PATH):
    """Run the full visualization pipeline."""
    os.makedirs(FIG_DIR, exist_ok=True)
    
    print("[visualization] Loading data ...")
    df = pd.read_csv(processed_path)
    
    plot_trends(df)
    plot_event_studies()
    plot_balance(df)
    plot_map(df)
    
    print("\n[visualization] Done!")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    generate_plots()

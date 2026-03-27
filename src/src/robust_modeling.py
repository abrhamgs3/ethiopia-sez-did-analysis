"""
Robust Modeling Module: Callaway & Sant'Anna (2021) Estimator.
Addresses negative weighting in staggered Difference-in-Differences.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

def calculate_cs_att_gt(df, depvar="NDVI"):
    """
    Computes Group-Time ATTs (ATT(g,t)) using Never-Treated units as controls.
    """
    # 1. Identify cohorts (g) and control pool (G=inf)
    # treated units have a valid year_oper
    cohorts = sorted(df[df["SEZ"] == 1]["year_oper"].unique())
    never_treated = df[df["SEZ"] == 0].copy()
    
    results = []
    
    for g in cohorts:
        # Treatment group for this cohort
        group_g = df[(df["SEZ"] == 1) & (df["year_oper"] == g)].copy()
        
        # Relevant years for this cohort
        # We need g-1 (baseline) and all t >= g
        years_post = sorted(df[df["year"] >= g]["year"].unique())
        
        for t in years_post:
            # $ATT(g,t) = (E[Y_t - Y_{g-1} | G=g]) - (E[Y_t - Y_{g-1} | G=inf])$
            
            # Group G at time t and g-1
            y_g_t = group_g[group_g["year"] == t][depvar]
            y_g_pre = group_g[group_g["year"] == g-1][depvar]
            
            # Control group at time t and g-1
            y_c_t = never_treated[never_treated["year"] == t][depvar]
            y_c_pre = never_treated[never_treated["year"] == t][depvar] # Placeholder logic, fix below
            
            # Wait, we need to match individuals (Grid_ID) for the differencing
            # Merge t and g-1 for both groups
            def get_diff(sub_df, y1, y2):
                d1 = sub_df[sub_df["year"] == y1][["Grid_ID", depvar, "weight"]]
                d2 = sub_df[sub_df["year"] == y2][["Grid_ID", depvar]]
                merged = d1.merge(d2, on="Grid_ID", suffixes=("_t", "_pre"))
                merged["delta"] = merged[f"{depvar}_t"] - merged[f"{depvar}_pre"]
                if len(merged) == 0: return None, None
                # Weighted average delta
                avg_delta = np.average(merged["delta"], weights=merged["weight"])
                # Standard error (simple cluster-robust proxy if needed, but here just mean)
                return avg_delta, len(merged)

            treated_delta, n_t = get_diff(group_g, t, g-1)
            control_delta, n_c = get_diff(never_treated, t, g-1)
            
            if treated_delta is not None and control_delta is not None:
                att_gt = treated_delta - control_delta
                results.append({
                    "cohort": g,
                    "year": t,
                    "event_time": t - g,
                    "att": att_gt,
                    "n_treated": n_t,
                    "n_control": n_c
                })
                
    return pd.DataFrame(results)

def aggregate_event_study(att_gt_df):
    """Aggregates ATT(g,t) into dynamic event-study coefficients."""
    # Group by event_time and average (weighted by cohort size)
    es = att_gt_df.groupby("event_time").apply(
        lambda x: np.average(x["att"], weights=x["n_treated"])
    ).reset_index(name="att")
    return es

def run_comparison():
    print("[robust_modeling] Loading data...")
    df = pd.read_csv(PROCESSED_PATH)
    
    # 1. Standard TWFE (for comparison)
    # We already have results from modeling.py, but let's re-verify here
    # or just use the pre-computed ones. 
    # For a fair comparison, we'll run a simple TWFE on the SAME restricted sample
    
    print("[robust_modeling] Estimating CS ATTs for NDVI...")
    cs_ndvi = calculate_cs_att_gt(df, "NDVI")
    es_ndvi = aggregate_event_study(cs_ndvi)
    
    print("[robust_modeling] Estimating CS ATTs for EVI...")
    cs_evi = calculate_cs_att_gt(df, "EVI")
    es_evi = aggregate_event_study(cs_evi)
    
    # Save results
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cs_ndvi.to_csv(os.path.join(RESULTS_DIR, "cs_att_gt_ndvi.csv"), index=False)
    es_ndvi.to_csv(os.path.join(RESULTS_DIR, "cs_event_study_ndvi.csv"), index=False)
    
    print("\n[robust_modeling] CS Event Study (NDVI):")
    print(es_ndvi.to_string(index=False))
    
    return es_ndvi, es_evi

if __name__ == "__main__":
    run_comparison()

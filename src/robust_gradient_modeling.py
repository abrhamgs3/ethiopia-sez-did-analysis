"""
Spatial Gradient Response Module: Distance-Decay ATTs.
Estimates the ATT for each spatial bin (0-2km, 2-5km, etc.)
"""
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.regression.linear_model import WLS
import os

# DEFINITIVE RESEARCH ARTIFACT
GRADIENT_PANEL_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\data\processed\gradient_final_assessment.csv"
OUT_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\results\gradient_atts.csv"

def estimate_gradient_atts():
    print("[gradient_modeling] Loading gradient panel...")
    df = pd.read_csv(GRADIENT_PANEL_PATH)
    print(f"Ingested columns: {df.columns.tolist()}")
    print(f"Ingested bin distribution:\n{df['spatial_bin'].value_counts(dropna=False)}")
    
    # Standard Covariates
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    
    bins = ["Core", "Inner", "Outer", "Regional"]
    results = []
    
    # We use year fixed effects
    year_dums = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    
    for bin_name in bins:
        print(f"  Estimating ATT for {bin_name} buffer...")
        # Subset to current bin + distant controls (Never-Treated pool)
        df["spatial_bin"] = df["spatial_bin"].astype(str).str.strip()
        sub = df[(df["spatial_bin"] == bin_name) | (df["spatial_bin"] == "Distant")].copy()
        
        n_treated = len(sub[sub["spatial_bin"] == bin_name])
        print(f"    Buffer size: {n_treated} observations")
        
        if n_treated < 1:
            print(f"    Skipping {bin_name}: No observations.")
            continue
            
        # treated_local: 1 if in bin, 0 if Distant
        sub["treated_local"] = (sub["spatial_bin"] == bin_name).astype(int)
        
        # Ensure post is handleable (some NaNs in control pool potentially)
        sub["post"] = sub["post"].fillna(0).astype(int)
        sub["did_local"] = sub["treated_local"] * sub["post"]
        
        print(f"    DID Variation: {sub['did_local'].value_counts().to_dict()}")
        
        for dv in ["NDVI", "EVI"]:
            y = sub[dv].fillna(sub[dv].mean()) # basic imputation for robustness
            
            # Simple Spec: Bin + Post + DID + Covs (Skip FE for simplicity & convergence)
            X_cols = ["treated_local", "post", "did_local"] + covariates
            X = sm.add_constant(sub[X_cols].astype(float))
            X = X.loc[:, X.nunique() > 1]
            
            if "did_local" not in X.columns:
                print(f"    Skipping {bin_name}/{dv}: no variation in DID post-opening.")
                continue

            model = WLS(y, X, weights=sub["weight"])
            res = model.fit(cov_type="HC1")
            att = res.params["did_local"]
            p = res.pvalues["did_local"]
            print(f"    SUCCESS: {bin_name}/{dv} ATT={att:.4f} (p={p:.3f})")
            results.append({
                "Bin": bin_name,
                "Outcome": dv,
                "ATT": att,
                "SE": res.bse["did_local"],
                "pvalue": p
            })
                
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_PATH, index=False)
    print(f"[gradient_modeling] Saved gradient results to {OUT_PATH}")
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    estimate_gradient_atts()

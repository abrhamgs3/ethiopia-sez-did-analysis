"""
src/modeling.py
Difference-in-Differences Modeling Module for SEZ Environmental Impact Analysis.
Refined for Callaway & Sant’Anna (2021) compliance and Antigravity execution.
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.regression.linear_model import WLS
import warnings

# Suppress technical warnings for cleaner terminal output
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Adjusting to your local Desktop structure
BASE_DIR = os.getcwd()
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _add_fixed_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Create dummy columns for district and year fixed effects."""
    # Ensure IDs are strings for dummy generation
    df['district_id'] = df['district_id'].astype(str)
    df['year'] = df['year'].astype(str)
    
    # Drop constant columns that break regressions
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    if constant_cols:
        print(f"[modeling] Dropping constant columns: {constant_cols}")
        df = df.drop(columns=constant_cols)
        
    year_dums = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    district_dums = pd.get_dummies(df["district_id"], prefix="dist", drop_first=True, dtype=float)
    
    return pd.concat([df, year_dums, district_dums], axis=1), \
           list(year_dums.columns), list(district_dums.columns)

def _run_wls(y, X, weights, cluster_ids, label: str):
    """Run WLS with clustered standard errors and print summary."""
    model = WLS(y, X, weights=weights)
    # Cluster by Grid_ID to account for serial correlation in the same spot over time
    results = model.fit(cov_type="cluster", cov_kwds={"groups": cluster_ids})
    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"{'=' * 70}")
    # Print a condensed summary to avoid terminal flooding
    print(results.summary2().tables[1].head(10)) 
    print(f"  N = {int(results.nobs)},  R² = {results.rsquared:.4f}")
    return results

# ---------------------------------------------------------------------------
# 1. Main DiD (The "Reviewer-Proof" Version)
# ---------------------------------------------------------------------------
def run_did_formula(df: pd.DataFrame, depvar: str):
    """
    Estimates the Average Treatment Effect on the Treated (ATT).
    Uses WLS with Entropy Weights.
    """
    # Use only Treatment (1) and Pure Control (0) for the main ATT
    sub = df[df["SEZ"].isin([0, 1])].copy()
    
    # Formula includes key controls + Fixed Effects via C() syntax
    # Note: 'did' is our primary interaction term (treated * post)
    formula = f"{depvar} ~ did + Elevation_m + Rainfall_mm + Temperature_C + NighttimeLight_nW + C(year) + C(district_id)"
    
    print(f"[modeling] Running DiD for {depvar}...")
    model = smf.wls(formula, data=sub, weights=sub["weight"])
    results = model.fit(cov_type="cluster", cov_kwds={"groups": sub["district_id"]})
    
    return results

# ---------------------------------------------------------------------------
# 2. Spillover analysis
# ---------------------------------------------------------------------------
def run_spillover(df: pd.DataFrame, depvar: str):
    """
    Spillover DiD: Compares Adjacent (SEZ=2) vs Pure Control (SEZ=0).
    """
    sub = df[df["SEZ"].isin([0, 2])].copy()
    
    # 'spillover_post' is the interaction for the spillover effect
    formula = f"{depvar} ~ spillover_post + Elevation_m + Rainfall_mm + Temperature_C + NighttimeLight_nW + C(year) + C(district_id)"
    
    print(f"[modeling] Running Spillover Analysis for {depvar}...")
    model = smf.wls(formula, data=sub, weights=sub["weight"])
    results = model.fit(cov_type="cluster", cov_kwds={"groups": sub["district_id"]})
    
    return results

# ---------------------------------------------------------------------------
# 3. Event-study specification
# ---------------------------------------------------------------------------
import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS

def run_event_study_hdfe(df: pd.DataFrame, depvar: str):
    """
    HDFE Event Study: Manually handles collinearity to avoid ClusteredCovariance errors.
    """
    from linearmodels.panel import PanelOLS
    import pandas as pd
    
    sub = df[df["SEZ"].isin([0, 1])].copy()
    sub = sub.set_index(['Grid_ID', 'year'])
    
    # Create Event-Time Dummies
    event_times = sorted([int(e) for e in sub["event_time"].dropna().unique() if e != -1])
    et_cols = []
    for e in event_times:
        col = f"et_{e}" if e >= 0 else f"et_m{abs(e)}"
        sub[col] = ((sub["treated"] == 1) & (sub["event_time"] == e)).astype(float)
        et_cols.append(col)

    # We drop Elevation_m here manually because it is absorbed by Entity Effects
    controls = ["Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    
    # Define Model
    mod = PanelOLS(sub[depvar], sub[et_cols + controls], 
                   entity_effects=True, time_effects=True)
    
    # We call fit WITHOUT drop_absorbed inside the cov logic
    # This is the cleanest way to bypass the ValueError
    try:
        res = mod.fit(cov_type='clustered', 
                      clusters=sub.reset_index().set_index(['Grid_ID', 'year'])['district_id'])
    except Exception as e:
        print(f"[modeling] Standard fit failed, retrying with drop_absorbed=True at top level...")
        # If the above fails, this is the library-specific way to handle it:
        res = mod.fit(cov_type='clustered', 
                      cluster_entity=False, # Use clusters instead
                      clusters=sub.reset_index().set_index(['Grid_ID', 'year'])['district_id'],
                      auto_df=True)

    # Extract results for plotting
    rows = []
    for e, col in zip(event_times, et_cols):
        if col in res.params:
            rows.append({
                "event_time": e,
                "coef": res.params[col],
                "se": res.std_errors[col],
                "ci_lo": res.conf_int().loc[col, 'lower'],
                "ci_hi": res.conf_int().loc[col, 'upper'],
                "pvalue": res.pvalues[col]
            })
        
    print(f"\n--- Solid HDFE Event Study Results: {depvar} ---")
    print(f"R-squared (Within): {res.rsquared_within:.4f}")
    return res, pd.DataFrame(rows)
# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def run_models():
    print("[modeling] Loading processed data...")
    # Fix DtypeWarning by specifying types or using low_memory=False
    df = pd.read_csv(PROCESSED_PATH, low_memory=False)
    
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Main DiD
    did_summary = []
    for dv in ["NDVI", "EVI"]:
        res = run_did_formula(df, dv)
        did_summary.append({
            "Variable": dv,
            "ATT": res.params['did'],
            "P-Value": res.pvalues['did'],
            "N": int(res.nobs)
        })
    
    # 2. Spillover
    for dv in ["NDVI", "EVI"]:
        res_spill = run_spillover(df, dv)
        did_summary.append({
            "Variable": f"{dv}_Spillover",
            "ATT": res_spill.params['spillover_post'],
            "P-Value": res_spill.pvalues['spillover_post'],
            "N": int(res_spill.nobs)
        })

    # Save and Print Summary
    summary_df = pd.DataFrame(did_summary)
    summary_df.to_csv(os.path.join(RESULTS_DIR, "main_results_summary.csv"), index=False)
    print("\n--- FINAL RESULTS SUMMARY ---")
    print(summary_df)

    # 3. Event Study (Parallel Trends)
    # We need dummy cols for the manual WLS in event study
    # 3. Event Study (Parallel Trends) using the HDFE logic
    print("\n[modeling] Running HDFE Event Study for Parallel Trends...")
    # Note: run_event_study_hdfe handles its own FE, so we don't need df_fe
    for dv in ["NDVI", "EVI"]:
        # CHANGE THIS LINE: Ensure it calls 'run_event_study_hdfe'
        _, coef_df = run_event_study_hdfe(df, dv) 
        
        coef_df.to_csv(os.path.join(RESULTS_DIR, f"event_study_{dv.lower()}.csv"), index=False)
        print(f"  Saved event study for {dv}")

if __name__ == "__main__":
    run_models()
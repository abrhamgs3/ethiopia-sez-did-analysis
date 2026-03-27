"""
Entropy Balancing Module for SEZ Environmental Impact Analysis (12-year Panel).
"""
import os
import numpy as np
import pandas as pd

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")

def _entropy_balance_weights(X_control, target_moments, max_iter=2000, tol=1e-4, alpha=1.0):
    n, k = X_control.shape
    w = np.ones(n) / n
    lam = np.zeros(k)
    for iteration in range(max_iter):
        log_w = -X_control @ lam
        log_w -= log_w.max()
        w = np.exp(log_w)
        w /= w.sum()
        current = X_control.T @ w
        imbalance = current - target_moments
        if np.max(np.abs(imbalance)) < tol:
            print(f"  Converged in {iteration + 1} iterations.")
            break
        H = (X_control * w[:, None]).T @ X_control
        reg = 1e-6 * np.eye(k)
        try:
            d_lam = np.linalg.solve(H + reg, imbalance)
        except np.linalg.LinAlgError:
            d_lam = np.linalg.lstsq(H + reg, imbalance, rcond=None)[0]
        lam += alpha * d_lam
    else:
        print(f"  Warning: max iterations reached. Max imbalance = {np.max(np.abs(imbalance)):.6f}")
    return w

def entropy_balance(processed_path: str = PROCESSED_PATH):
    print("[matching] Loading processed data...")
    df = pd.read_csv(processed_path)

    # Standard covariates for matching (at baseline)
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW", "NDVI"]

    # 1. Extract Baseline Cross-Section
    # Match on pre-treatment levels (standard is year_oper - 1)
    def get_baseline_cs(subset_df):
        # Find one observation per Grid_ID that is exactly at their baseline year
        # For control, they use the median baseline of the treated units
        return subset_df[subset_df["year"] == subset_df["year_oper_ref"] - 1].copy()

    treated_base = get_baseline_cs(df[df["SEZ"] == 1])
    control_base = get_baseline_cs(df[df["SEZ"] == 0])

    print(f"  Baseline Treated grids: {len(treated_base)}")
    print(f"  Baseline Control grids: {len(control_base)}")

    if len(treated_base) == 0 or len(control_base) == 0:
        print("  WARNING: No baseline cross-section found. Using earliest year per grid instead.")
        treated_base = df[df["SEZ"] == 1].sort_values("year").groupby("Grid_ID").head(1)
        control_base = df[df["SEZ"] == 0].sort_values("year").groupby("Grid_ID").head(1)

    X_t = treated_base[covariates].values
    X_c = control_base[covariates].values

    # 2. Standardize and create moment matrix (means and variances)
    mu_c = X_c.mean(axis=0)
    sig_c = X_c.std(axis=0) + 1e-8
    X_c_std = (X_c - mu_c) / sig_c
    X_t_std = (X_t - mu_c) / sig_c

    X_c_moments = np.hstack([X_c_std, X_c_std**2])
    target = np.hstack([X_t_std, X_t_std**2]).mean(axis=0)

    # 3. Solve
    print("  Solving EB for means and variances...")
    w_baseline = _entropy_balance_weights(X_c_moments, target, alpha=0.5)
    
    # 4. Assign Weights to full panel
    grid_weight_map = pd.Series(w_baseline, index=control_base["Grid_ID"].values)
    df["weight"] = 1.0
    mask_control = df["SEZ"] == 0
    df.loc[mask_control, "weight"] = df.loc[mask_control, "Grid_ID"].map(grid_weight_map).fillna(1.0/len(control_base))

    # 5. Diagnostic balance table (Optional but good)
    print("\n  === BALANCE TABLE (Baseline Mean) ===")
    for c in covariates:
        t_m = treated_base[c].mean()
        c_m_w = np.average(control_base[c], weights=w_baseline)
        print(f"  {c:20s} | T: {t_m:10.4f} | C_wtd: {c_m_w:10.4f} | Diff: {t_m-c_m_w:10.6f}")

    df.to_csv(processed_path, index=False)
    print(f"  Saved weights to {processed_path}")

if __name__ == "__main__":
    entropy_balance()

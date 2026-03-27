# ============================================================
# ANALYSIS OF SEZ RING GRID-YEAR PANEL
# ============================================================
# Input:
#   data/processed/sez_ring_grid_year_panel.csv
#
# Main estimators:
#   1. Baseline DiD in changes from t=-1
#   2. Matched DiD
#   3. IPW DiD
#   4. AIPW / doubly robust DiD
#
# Main design:
#   - treated ring: one of 0_3km, 3_5km, 5_10km, 10_20km
#   - control group: control_outside_20km
#   - unit: Grid_ID
#
# Outputs:
#   results_ring_analysis/*.csv
#   results_ring_analysis/*.png
# ============================================================

import os
import warnings
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = "data/processed/sez_ring_grid_year_panel.csv"
RESULTS_DIR = "results_ring_analysis"
os.makedirs(RESULTS_DIR, exist_ok=True)

OUTCOMES = ["NDVI", "EVI"]

# Main treatment rings to estimate against outside-20km controls
TREATMENT_RINGS = ["0_3km", "3_5km", "5_10km", "10_20km"]
CONTROL_RING = "control_outside_20km"

# Event window in changes relative to t=-1
PRE_PERIODS = [-3, -2]
POST_PERIODS = [0, 1, 2, 3, 4, 5]
EVENT_WINDOW = PRE_PERIODS + POST_PERIODS

# Matching / weighting settings
N_MATCHES = 3
USE_EXACT_REGION_MATCH = False
PS_MIN = 0.02
PS_MAX = 0.98

# Columns
UNIT_COL = "Grid_ID"
YEAR_COL = "year"
RING_COL = "ring"
COHORT_COL = "year_oper"
REGION_COL = "ADM3_EN"

CONTROL_COLS = [
    "NTL",
    "population",
    "temp_c",
    "precip_mm",
    "elevation_m",
    "urban_share",
    "cropland_share",
    "forest_share",
    "shrub_share",
    "grass_share",
    "water_share",
    "barren_share",
]

# ============================================================
# HELPERS
# ============================================================

def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.sum(x[mask] * w[mask]) / np.sum(w[mask]))


def standard_error_of_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def safe_slope(y_vals: np.ndarray) -> float:
    y_vals = np.asarray(y_vals, dtype=float)
    if np.any(~np.isfinite(y_vals)) or len(y_vals) < 2:
        return np.nan
    t = np.arange(len(y_vals), dtype=float)
    t_mean = t.mean()
    y_mean = y_vals.mean()
    denom = np.sum((t - t_mean) ** 2)
    if denom == 0:
        return np.nan
    return float(np.sum((t - t_mean) * (y_vals - y_mean)) / denom)


def pooled_post_att(event_df: pd.DataFrame) -> Tuple[float, float]:
    post = event_df[event_df["event_time"].isin(POST_PERIODS)]["att"].values
    post = post[np.isfinite(post)]
    if len(post) == 0:
        return np.nan, np.nan
    return float(np.mean(post)), float(standard_error_of_mean(post))


def pretrend_test(event_df: pd.DataFrame) -> Tuple[float, float]:
    pre = event_df[event_df["event_time"].isin(PRE_PERIODS)]["att"].values
    pre = pre[np.isfinite(pre)]
    if len(pre) < 2:
        return np.nan, np.nan
    t_stat, p_val = stats.ttest_1samp(pre, 0.0)
    return float(t_stat), float(p_val)


def aggregate_event_study(gt_df: pd.DataFrame, design_name: str, outcome: str) -> pd.DataFrame:
    if gt_df.empty:
        return pd.DataFrame(columns=["design", "outcome", "event_time", "att", "se", "n_groups"])

    rows = []
    for k, sub in gt_df.groupby("event_time"):
        sub = sub.copy()
        sub["att_gt"] = pd.to_numeric(sub["att_gt"], errors="coerce")
        sub["n_treated"] = pd.to_numeric(sub["n_treated"], errors="coerce")
        sub = sub[np.isfinite(sub["att_gt"]) & np.isfinite(sub["n_treated"])]

        if sub.empty:
            continue

        x = sub["att_gt"].values.astype(float)
        w = sub["n_treated"].values.astype(float)

        att = np.average(x, weights=w) if np.sum(w) > 0 else np.nan
        se = standard_error_of_mean(x)

        rows.append({
            "design": design_name,
            "outcome": outcome,
            "event_time": int(k),
            "att": float(att),
            "se": float(se) if np.isfinite(se) else np.nan,
            "n_groups": int(sub["cohort"].nunique())
        })

    return pd.DataFrame(rows).sort_values("event_time")


def plot_event_studies(event_frames: List[pd.DataFrame], title: str, save_path: str):
    plt.figure(figsize=(10, 6))
    for ev in event_frames:
        if ev.empty:
            continue
        label = ev["design"].iloc[0]
        plt.plot(ev["event_time"], ev["att"], marker="o", label=label)

    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.axvline(-0.5, color="red", linestyle=":", linewidth=1)
    plt.title(title)
    plt.xlabel("Event time")
    plt.ylabel("ATT in changes from t=-1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ============================================================
# LOAD + FILTER
# ============================================================

def load_panel(treatment_ring: str, outcome: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    required = [UNIT_COL, YEAR_COL, RING_COL, COHORT_COL, outcome] + CONTROL_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Keep only treated ring and outside-20km controls
    df = df[df[RING_COL].isin([treatment_ring, CONTROL_RING])].copy()

    # Grid-level unit id
    df["unit_id"] = df[UNIT_COL].astype(str)

    # Cohort definition:
    # - treated ring units keep park operation year
    # - controls get cohort 0
    df["cohort"] = np.where(
        df[RING_COL] == CONTROL_RING,
        0,
        pd.to_numeric(df[COHORT_COL], errors="coerce").fillna(0).astype(int)
    )

    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce").astype(int)
    df["unit_cohort"] = df.groupby("unit_id")["cohort"].transform("max")

    if REGION_COL in df.columns:
        df["unit_region"] = df.groupby("unit_id")[REGION_COL].transform("first")
    else:
        df["unit_region"] = "Unknown"

    # Keep only rows with outcome observed
    df = df.dropna(subset=[outcome]).copy()

    return df


def make_wide_tables(df: pd.DataFrame, cols: List[str]) -> Dict[str, pd.DataFrame]:
    wide = {}
    for col in cols:
        # pivot_table handles duplicates safely
        wide[col] = df.pivot_table(index="unit_id", columns=YEAR_COL, values=col, aggfunc="mean").sort_index()
    return wide


# ============================================================
# FEATURE BUILDING
# ============================================================

def build_cohort_features(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    cohort_g: int,
    outcome: str,
    controls_must_be_never_treated: bool = True
) -> pd.DataFrame:
    pre_years = [cohort_g - 3, cohort_g - 2, cohort_g - 1]

    unit_info = (
        df[["unit_id", "unit_cohort", "unit_region"]]
        .drop_duplicates()
        .set_index("unit_id")
    )

    outcome_w = wide[outcome]
    rows = []

    for u in unit_info.index:
        unit_cohort = int(unit_info.loc[u, "unit_cohort"])
        treated_group = int(unit_cohort == cohort_g)

        if controls_must_be_never_treated:
            control_candidate = int(unit_cohort == 0)
        else:
            control_candidate = int((unit_cohort == 0) or (unit_cohort > cohort_g))

        if not (treated_group or control_candidate):
            continue

        if u not in outcome_w.index or not set(pre_years).issubset(outcome_w.columns):
            continue

        y_pre = outcome_w.loc[u, pre_years]
        if isinstance(y_pre, pd.DataFrame) or y_pre.isna().any():
            continue

        row = {
            "unit_id": u,
            "treated_group": treated_group,
            "unit_cohort": unit_cohort,
            "unit_region": unit_info.loc[u, "unit_region"],
            "pre_mean_outcome": float(y_pre.mean()),
            "pre_slope_outcome": float(safe_slope(y_pre.values)),
            "pre_sd_outcome": float(y_pre.std(ddof=0)),
        }

        good = True
        for c in CONTROL_COLS:
            w = wide[c]
            if u not in w.index or not set(pre_years).issubset(w.columns):
                good = False
                break
            c_pre = w.loc[u, pre_years]
            if isinstance(c_pre, pd.DataFrame) or c_pre.isna().any():
                good = False
                break
            row[f"pre_mean_{c}"] = float(c_pre.mean())
            row[f"pre_slope_{c}"] = float(safe_slope(c_pre.values))

        if good:
            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 1. BASELINE DID
# ============================================================

def baseline_not_yet_did(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str) -> pd.DataFrame:
    outcome_w = wide[outcome]

    unit_info = (
        df[["unit_id", "unit_cohort"]]
        .drop_duplicates()
        .set_index("unit_id")
    )

    cohorts = sorted([g for g in unit_info["unit_cohort"].unique() if g > 0])
    rows = []

    for g in cohorts:
        treated_units = unit_info.index[unit_info["unit_cohort"] == g].tolist()
        t0 = g - 1
        if t0 not in outcome_w.columns:
            continue

        for k in EVENT_WINDOW:
            t1 = g + k
            if t1 == t0 or t1 not in outcome_w.columns:
                continue

            tr_units = outcome_w.index.intersection(treated_units)
            if len(tr_units) == 0:
                continue

            tr = outcome_w.loc[tr_units, [t0, t1]].dropna()
            if tr.empty:
                continue

            eligible_controls = unit_info.index[
                (unit_info["unit_cohort"] == 0) | (unit_info["unit_cohort"] > t1)
            ].tolist()

            ct_units = outcome_w.index.intersection(eligible_controls)
            if len(ct_units) == 0:
                continue

            ct = outcome_w.loc[ct_units, [t0, t1]].dropna()
            if ct.empty:
                continue

            d_tr = tr[t1] - tr[t0]
            d_ct = ct[t1] - ct[t0]
            att = float(d_tr.mean() - d_ct.mean())

            rows.append({
                "design": "baseline_not_yet_did",
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": att,
                "n_treated": int(len(d_tr)),
                "n_control": int(len(d_ct))
            })

    return pd.DataFrame(rows)


# ============================================================
# 2. MATCHED DID
# ============================================================

def nearest_neighbor_match(
    feat: pd.DataFrame,
    n_matches: int = 3,
    exact_region: bool = False
) -> pd.DataFrame:
    treated = feat[feat["treated_group"] == 1].copy()
    control = feat[feat["treated_group"] == 0].copy()

    if treated.empty or control.empty:
        return pd.DataFrame()

    feature_cols = [c for c in feat.columns if c.startswith("pre_")]
    matches = []

    if exact_region and "unit_region" in feat.columns:
        for region in treated["unit_region"].dropna().unique():
            tr_r = treated[treated["unit_region"] == region].copy()
            ct_r = control[control["unit_region"] == region].copy()
            if tr_r.empty or ct_r.empty:
                continue

            scaler = StandardScaler()
            Xc = scaler.fit_transform(ct_r[feature_cols])
            Xt = scaler.transform(tr_r[feature_cols])

            k = min(n_matches, len(ct_r))
            nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
            nn.fit(Xc)
            dist, idx = nn.kneighbors(Xt)

            for i, tu in enumerate(tr_r["unit_id"].values):
                for j in range(k):
                    matches.append({
                        "treated_unit": tu,
                        "control_unit": ct_r.iloc[idx[i, j]]["unit_id"],
                        "distance": float(dist[i, j])
                    })
    else:
        scaler = StandardScaler()
        Xc = scaler.fit_transform(control[feature_cols])
        Xt = scaler.transform(treated[feature_cols])

        k = min(n_matches, len(control))
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(Xc)
        dist, idx = nn.kneighbors(Xt)

        for i, tu in enumerate(treated["unit_id"].values):
            for j in range(k):
                matches.append({
                    "treated_unit": tu,
                    "control_unit": control.iloc[idx[i, j]]["unit_id"],
                    "distance": float(dist[i, j])
                })

    return pd.DataFrame(matches)


def matched_did_event_study(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str) -> pd.DataFrame:
    outcome_w = wide[outcome]
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])
    rows = []

    for g in cohorts:
        feat = build_cohort_features(
            df=df,
            wide=wide,
            cohort_g=g,
            outcome=outcome,
            controls_must_be_never_treated=True
        )
        if feat.empty:
            continue

        pairs = nearest_neighbor_match(feat, n_matches=N_MATCHES, exact_region=USE_EXACT_REGION_MATCH)
        if pairs.empty:
            continue

        t0 = g - 1
        if t0 not in outcome_w.columns:
            continue

        for k in EVENT_WINDOW:
            t1 = g + k
            if t1 == t0 or t1 not in outcome_w.columns:
                continue

            pair_effects = []

            for _, pr in pairs.iterrows():
                tu = pr["treated_unit"]
                cu = pr["control_unit"]

                if (tu not in outcome_w.index) or (cu not in outcome_w.index):
                    continue

                vals = outcome_w.loc[[tu, cu], [t0, t1]]
                if vals.isna().any().any():
                    continue

                d_t = float(vals.loc[tu, t1] - vals.loc[tu, t0])
                d_c = float(vals.loc[cu, t1] - vals.loc[cu, t0])
                pair_effects.append(d_t - d_c)

            if len(pair_effects) == 0:
                continue

            rows.append({
                "design": "matched_did",
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": float(np.mean(pair_effects)),
                "n_treated": int(feat["treated_group"].sum()),
                "n_control": int(len(pairs))
            })

    return pd.DataFrame(rows)


# ============================================================
# 3. IPW / 4. AIPW
# ============================================================

def build_delta_sample_for_cohort(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    outcome: str,
    cohort_g: int,
    event_time: int,
    controls_must_be_never_treated: bool = True
) -> pd.DataFrame:
    t0 = cohort_g - 1
    t1 = cohort_g + event_time

    if t1 == t0:
        return pd.DataFrame()

    outcome_w = wide[outcome]
    if (t0 not in outcome_w.columns) or (t1 not in outcome_w.columns):
        return pd.DataFrame()

    feat = build_cohort_features(
        df=df,
        wide=wide,
        cohort_g=cohort_g,
        outcome=outcome,
        controls_must_be_never_treated=controls_must_be_never_treated
    )
    if feat.empty:
        return pd.DataFrame()

    units = feat["unit_id"].tolist()
    obs = outcome_w.loc[outcome_w.index.intersection(units), [t0, t1]].dropna().copy()
    if obs.empty:
        return pd.DataFrame()

    obs["delta_y"] = obs[t1] - obs[t0]
    obs = obs[["delta_y"]].reset_index()

    sample = feat.merge(obs, on="unit_id", how="inner")
    return sample


def ipw_att(delta_y: np.ndarray, d: np.ndarray, ps: np.ndarray) -> float:
    ps = np.clip(ps, PS_MIN, PS_MAX)
    treated = d == 1
    control = d == 0

    if treated.sum() == 0 or control.sum() == 0:
        return np.nan

    mu1 = float(delta_y[treated].mean())
    w0 = ps[control] / (1.0 - ps[control])
    mu0 = weighted_mean(delta_y[control], w0)

    return float(mu1 - mu0)


def aipw_att(delta_y: np.ndarray, d: np.ndarray, ps: np.ndarray, m0: np.ndarray) -> float:
    ps = np.clip(ps, PS_MIN, PS_MAX)
    n1 = np.sum(d == 1)
    if n1 == 0:
        return np.nan

    term = d * (delta_y - m0) - (1 - d) * (ps / (1.0 - ps)) * (delta_y - m0)
    return float(np.sum(term) / n1)


def ipw_aipw_event_study(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str, design: str) -> pd.DataFrame:
    rows = []
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])

    for g in cohorts:
        for k in EVENT_WINDOW:
            sample = build_delta_sample_for_cohort(
                df=df,
                wide=wide,
                outcome=outcome,
                cohort_g=g,
                event_time=k,
                controls_must_be_never_treated=True
            )
            if sample.empty:
                continue

            d = sample["treated_group"].astype(int).values
            y = sample["delta_y"].astype(float).values
            feature_cols = [c for c in sample.columns if c.startswith("pre_")]
            X = sample[feature_cols].values

            if len(np.unique(d)) < 2:
                continue

            ps_model = LogisticRegression(max_iter=5000, solver="lbfgs")
            ps_model.fit(X, d)
            ps = ps_model.predict_proba(X)[:, 1]
            ps = np.clip(ps, PS_MIN, PS_MAX)

            if design == "ipw_did":
                att = ipw_att(y, d, ps)

            elif design == "aipw_did":
                ctrl = d == 0
                if ctrl.sum() < 5:
                    continue

                out_model = LinearRegression()
                out_model.fit(X[ctrl], y[ctrl])
                m0 = out_model.predict(X)
                att = aipw_att(y, d, ps, m0)

            else:
                raise ValueError("design must be 'ipw_did' or 'aipw_did'")

            rows.append({
                "design": design,
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": float(att),
                "n_treated": int((d == 1).sum()),
                "n_control": int((d == 0).sum())
            })

    return pd.DataFrame(rows)


# ============================================================
# RUN ONE RING x OUTCOME
# ============================================================

def estimate_one_ring(treatment_ring: str, outcome: str):
    print(f"\n================ {treatment_ring} | {outcome} ================\n")

    df = load_panel(treatment_ring, outcome)
    wide = make_wide_tables(df, [outcome] + CONTROL_COLS)

    gt_baseline = baseline_not_yet_did(df, wide, outcome)
    ev_baseline = aggregate_event_study(gt_baseline, "baseline_not_yet_did", outcome)

    gt_matched = matched_did_event_study(df, wide, outcome)
    ev_matched = aggregate_event_study(gt_matched, "matched_did", outcome)

    gt_ipw = ipw_aipw_event_study(df, wide, outcome, design="ipw_did")
    ev_ipw = aggregate_event_study(gt_ipw, "ipw_did", outcome)

    gt_aipw = ipw_aipw_event_study(df, wide, outcome, design="aipw_did")
    ev_aipw = aggregate_event_study(gt_aipw, "aipw_did", outcome)

    all_events = [ev_baseline, ev_matched, ev_ipw, ev_aipw]

    # Save event study tables
    for ev in all_events:
        if ev.empty:
            continue
        design = ev["design"].iloc[0]
        out_csv = os.path.join(RESULTS_DIR, f"{treatment_ring}_{design}_{outcome.lower()}_event_study.csv")
        ev.to_csv(out_csv, index=False)

    # Summary
    summary_rows = []
    for ev in all_events:
        if ev.empty:
            continue
        design = ev["design"].iloc[0]
        pooled_att, pooled_se = pooled_post_att(ev)
        pre_t, pre_p = pretrend_test(ev)

        summary_rows.append({
            "treatment_ring": treatment_ring,
            "control_ring": CONTROL_RING,
            "design": design,
            "outcome": outcome,
            "pooled_post_att": pooled_att,
            "pooled_post_se": pooled_se,
            "pretrend_t": pre_t,
            "pretrend_p": pre_p
        })

    summary = pd.DataFrame(summary_rows).sort_values("design")
    summary_path = os.path.join(RESULTS_DIR, f"{treatment_ring}_{outcome.lower()}_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))

    for ev in all_events:
        if ev.empty:
            continue
        print(f"\n{ev['design'].iloc[0]} event study:")
        print(ev.to_string(index=False))

    plot_path = os.path.join(RESULTS_DIR, f"{treatment_ring}_{outcome.lower()}_compare_event_studies.png")
    plot_event_studies(
        all_events,
        title=f"{outcome} event study | treated: {treatment_ring} vs {CONTROL_RING}",
        save_path=plot_path
    )

    print(f"\nSaved summary to {summary_path}")
    print(f"Saved plot to {plot_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Input file not found: {DATA_PATH}")

    # Quick sanity check
    df = pd.read_csv(DATA_PATH, usecols=[RING_COL])
    print("Ring counts:")
    print(df[RING_COL].value_counts(dropna=False))

    for outcome in OUTCOMES:
        for treatment_ring in TREATMENT_RINGS:
            estimate_one_ring(treatment_ring, outcome)


if __name__ == "__main__":
    main()
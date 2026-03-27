import os
import warnings
from typing import List, Tuple, Dict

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

DATA_PATH = r"data/processed/eep_final_weighted.csv"   # change if needed
OUTCOME = "NDVI"                                       # "NDVI" or "EVI"

UNIT_COL = "Grid_ID"
YEAR_COL = "year"
COHORT_COL_RAW = "year_oper_ref"
SEZ_STATUS_COL = "SEZ_status"
EXCLUDE_STATUS_VALUE = 2

REGION_COL = "ADM3_EN"   # set to None if you do not want region exact matching
CONTROL_COLS = ["precip_mm", "temp_c", "population"]

# We use changes relative to t = -1, so DO NOT include -1 in event window
PRE_PERIODS = [-3, -2]
POST_PERIODS = [0, 1, 2, 3, 4, 5]
EVENT_WINDOW = PRE_PERIODS + POST_PERIODS

N_MATCHES = 3
USE_EXACT_REGION_MATCH = False

PS_MIN = 0.02
PS_MAX = 0.98

RESULTS_DIR = "results_sez_triage"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# BASIC HELPERS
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


# ============================================================
# LOAD + PREP
# ============================================================

def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)

    required = [UNIT_COL, YEAR_COL, COHORT_COL_RAW, OUTCOME] + CONTROL_COLS
    if SEZ_STATUS_COL in df.columns:
        required.append(SEZ_STATUS_COL)
    if REGION_COL is not None and REGION_COL in df.columns:
        required.append(REGION_COL)

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if SEZ_STATUS_COL in df.columns:
        df = df[df[SEZ_STATUS_COL] != EXCLUDE_STATUS_VALUE].copy()

    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df[COHORT_COL_RAW] = pd.to_numeric(df[COHORT_COL_RAW], errors="coerce")

    df = df.dropna(subset=[UNIT_COL, YEAR_COL]).copy()
    df[YEAR_COL] = df[YEAR_COL].astype(int)

    # cohort = first treatment year, 0 for never treated
    df["cohort"] = df[COHORT_COL_RAW].fillna(0).astype(int)

    # one cohort per unit
    unit_cohort = (
        df.groupby(UNIT_COL)["cohort"]
        .max()
        .rename("unit_cohort")
    )
    df = df.merge(unit_cohort, left_on=UNIT_COL, right_index=True, how="left")

    if REGION_COL is not None and REGION_COL in df.columns:
        unit_region = (
            df.groupby(UNIT_COL)[REGION_COL]
            .agg(lambda x: x.dropna().iloc[0] if x.dropna().shape[0] else np.nan)
            .rename("unit_region")
        )
        df = df.merge(unit_region, left_on=UNIT_COL, right_index=True, how="left")

    # keep only columns we need downstream
    keep_cols = [UNIT_COL, YEAR_COL, OUTCOME, "cohort", "unit_cohort"] + CONTROL_COLS
    if "unit_region" in df.columns:
        keep_cols.append("unit_region")

    df = df[keep_cols].copy()
    return df


def make_wide_tables(df: pd.DataFrame, cols: List[str]) -> Dict[str, pd.DataFrame]:
    wide = {}
    for col in cols:
        wide[col] = df.pivot(index=UNIT_COL, columns=YEAR_COL, values=col).sort_index()
    return wide


# ============================================================
# FEATURE BUILDING
# ============================================================

def build_cohort_features(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    cohort_g: int,
    outcome: str,
    pre_periods: List[int],
    use_controls: List[str],
    controls_must_be_never_treated: bool = True
) -> pd.DataFrame:
    pre_years = [cohort_g + k for k in [-3, -2, -1]]

    outcome_w = wide[outcome]
    unit_info_cols = [UNIT_COL, "unit_cohort"]
    if "unit_region" in df.columns:
        unit_info_cols.append("unit_region")

    unit_info = df[unit_info_cols].drop_duplicates().set_index(UNIT_COL)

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

        if u not in outcome_w.index:
            continue
        if not set(pre_years).issubset(outcome_w.columns):
            continue

        y_pre = outcome_w.loc[u, pre_years]
        if isinstance(y_pre, pd.DataFrame):
            continue
        if y_pre.isna().any():
            continue

        row = {
            UNIT_COL: u,
            "treated_group": treated_group,
            "unit_cohort": unit_cohort,
            "pre_mean_outcome": float(y_pre.mean()),
            "pre_slope_outcome": float(safe_slope(y_pre.values)),
            "pre_sd_outcome": float(y_pre.std(ddof=0))
        }

        good = True
        for c in use_controls:
            w = wide[c]
            if u not in w.index or not set(pre_years).issubset(w.columns):
                good = False
                break
            c_pre = w.loc[u, pre_years]
            if isinstance(c_pre, pd.DataFrame):
                good = False
                break
            if c_pre.isna().any():
                good = False
                break
            row[f"pre_mean_{c}"] = float(c_pre.mean())
            row[f"pre_slope_{c}"] = float(safe_slope(c_pre.values))

        if not good:
            continue

        if "unit_region" in unit_info.columns:
            row["unit_region"] = unit_info.loc[u, "unit_region"]

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 1. BASELINE NOT-YET-TREATED DID
# ============================================================

def baseline_not_yet_did(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    outcome: str,
    event_window: List[int]
) -> pd.DataFrame:
    outcome_w = wide[outcome]

    unit_info = (
        df[[UNIT_COL, "unit_cohort"]]
        .drop_duplicates()
        .set_index(UNIT_COL)
    )

    cohorts = sorted([g for g in unit_info["unit_cohort"].unique() if g > 0])
    rows = []

    for g in cohorts:
        treated_units = unit_info.index[unit_info["unit_cohort"] == g].tolist()
        t0 = g - 1

        if t0 not in outcome_w.columns:
            continue

        for k in event_window:
            t1 = g + k

            # skip mechanical baseline duplication
            if t1 == t0:
                continue
            if t1 not in outcome_w.columns:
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

            for i, tu in enumerate(tr_r[UNIT_COL].values):
                for j in range(k):
                    matches.append({
                        "treated_unit": tu,
                        "control_unit": ct_r.iloc[idx[i, j]][UNIT_COL],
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

        for i, tu in enumerate(treated[UNIT_COL].values):
            for j in range(k):
                matches.append({
                    "treated_unit": tu,
                    "control_unit": control.iloc[idx[i, j]][UNIT_COL],
                    "distance": float(dist[i, j])
                })

    return pd.DataFrame(matches)


def matched_did_event_study(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    outcome: str,
    event_window: List[int],
    n_matches: int = 3,
    exact_region: bool = False
) -> pd.DataFrame:
    outcome_w = wide[outcome]
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])
    rows = []

    for g in cohorts:
        feat = build_cohort_features(
            df=df,
            wide=wide,
            cohort_g=g,
            outcome=outcome,
            pre_periods=[-3, -2, -1],
            use_controls=CONTROL_COLS,
            controls_must_be_never_treated=True
        )
        if feat.empty:
            continue

        pairs = nearest_neighbor_match(feat, n_matches=n_matches, exact_region=exact_region)
        if pairs.empty:
            continue

        t0 = g - 1
        if t0 not in outcome_w.columns:
            continue

        for k in event_window:
            t1 = g + k

            if t1 == t0:
                continue
            if t1 not in outcome_w.columns:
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
# 3. IPW + 4. AIPW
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
        pre_periods=[-3, -2, -1],
        use_controls=CONTROL_COLS,
        controls_must_be_never_treated=controls_must_be_never_treated
    )
    if feat.empty:
        return pd.DataFrame()

    units = feat[UNIT_COL].tolist()
    obs = outcome_w.loc[outcome_w.index.intersection(units), [t0, t1]].dropna().copy()
    if obs.empty:
        return pd.DataFrame()

    obs["delta_y"] = obs[t1] - obs[t0]
    obs = obs[["delta_y"]].reset_index()

    sample = feat.merge(obs, on=UNIT_COL, how="inner")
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


def ipw_aipw_event_study(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    outcome: str,
    event_window: List[int],
    design: str = "ipw_did"
) -> pd.DataFrame:
    rows = []
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])

    for g in cohorts:
        for k in event_window:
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

            # Propensity model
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
# AGGREGATION + TESTS + PLOTS
# ============================================================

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


def pooled_post_att(event_df: pd.DataFrame) -> Tuple[float, float]:
    post = event_df[event_df["event_time"].isin(POST_PERIODS)]["att"].values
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


def plot_event_studies(event_frames: List[pd.DataFrame], outcome: str, save_path: str) -> None:
    plt.figure(figsize=(10, 6))

    for ev in event_frames:
        if ev.empty:
            continue
        label = ev["design"].iloc[0]
        plt.plot(ev["event_time"], ev["att"], marker="o", label=label)

    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.axvline(-0.5, color="red", linestyle=":", linewidth=1)
    plt.title(f"SEZ Event Study Comparison: {outcome}")
    plt.xlabel("Event time")
    plt.ylabel("ATT in changes from t=-1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():
    print("Loading data...")
    df = load_and_prepare(DATA_PATH)

    print(f"Rows: {len(df):,}")
    print(f"Units: {df[UNIT_COL].nunique():,}")
    print(f"Treated cohorts: {sorted([int(x) for x in df['unit_cohort'].unique() if x > 0])}")

    wide = make_wide_tables(df, [OUTCOME] + CONTROL_COLS)

    print("\nRunning baseline not-yet-treated DiD...")
    gt_baseline = baseline_not_yet_did(df, wide, OUTCOME, EVENT_WINDOW)
    ev_baseline = aggregate_event_study(gt_baseline, "baseline_not_yet_did", OUTCOME)

    print("Running matched DiD...")
    gt_matched = matched_did_event_study(
        df=df,
        wide=wide,
        outcome=OUTCOME,
        event_window=EVENT_WINDOW,
        n_matches=N_MATCHES,
        exact_region=USE_EXACT_REGION_MATCH
    )
    ev_matched = aggregate_event_study(gt_matched, "matched_did", OUTCOME)

    print("Running IPW DiD...")
    gt_ipw = ipw_aipw_event_study(
        df=df,
        wide=wide,
        outcome=OUTCOME,
        event_window=EVENT_WINDOW,
        design="ipw_did"
    )
    ev_ipw = aggregate_event_study(gt_ipw, "ipw_did", OUTCOME)

    print("Running AIPW / DR DiD...")
    gt_aipw = ipw_aipw_event_study(
        df=df,
        wide=wide,
        outcome=OUTCOME,
        event_window=EVENT_WINDOW,
        design="aipw_did"
    )
    ev_aipw = aggregate_event_study(gt_aipw, "aipw_did", OUTCOME)

    all_events = [ev_baseline, ev_matched, ev_ipw, ev_aipw]

    # Save event study tables
    for ev in all_events:
        if not ev.empty:
            name = ev["design"].iloc[0]
            ev.to_csv(os.path.join(RESULTS_DIR, f"{name}_{OUTCOME.lower()}_event_study.csv"), index=False)

    # Build summary table
    summary_rows = []
    for ev in all_events:
        if ev.empty:
            continue
        name = ev["design"].iloc[0]
        pooled_att, pooled_se = pooled_post_att(ev)
        pre_t, pre_p = pretrend_test(ev)

        summary_rows.append({
            "design": name,
            "outcome": OUTCOME,
            "pooled_post_att": pooled_att,
            "pooled_post_se": pooled_se,
            "pretrend_t": pre_t,
            "pretrend_p": pre_p
        })

    summary = pd.DataFrame(summary_rows).sort_values("design")
    summary_path = os.path.join(RESULTS_DIR, f"summary_{OUTCOME.lower()}.csv")
    summary.to_csv(summary_path, index=False)

    # Plot
    plot_event_studies(
        all_events,
        OUTCOME,
        os.path.join(RESULTS_DIR, f"compare_event_studies_{OUTCOME.lower()}.png")
    )

    print("\n================ SUMMARY ================\n")
    if summary.empty:
        print("No results produced. Check columns, missingness, or treatment coding.")
    else:
        print(summary.to_string(index=False))

    for ev in all_events:
        if ev.empty:
            continue
        print(f"\n{ev['design'].iloc[0]} event study:")
        print(ev.to_string(index=False))

    print(f"\nSaved outputs to: {RESULTS_DIR}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
# ============================================
# CLEAN CAUSAL PIPELINE (SEZ × YEAR LEVEL)
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv(r"data/processed/eep_final.csv", low_memory=False)

# =========================
# 2. PREP VARIABLES
# =========================

# Cohort (treatment year)
df['cohort'] = df['year_oper_ref'].fillna(0).astype(int)

# Keep only treated + valid controls (exclude buffers if needed)
df = df[df['SEZ_status'] != 2].copy()

# =========================
# 3. ENSURE YOU HAVE SEZ IDs
# =========================
# If you DON'T have SEZ_ID, create it from coordinates
# (Adjust column names if needed)

if 'SEZ_ID' not in df.columns:
    df['SEZ_ID'] = df.groupby(['lat', 'lon']).ngroup()

# =========================
# 4. AGGREGATE TO SEZ × YEAR
# =========================

df_sez = (
    df.groupby(['SEZ_ID', 'year'])
    .agg({
        'NDVI': 'mean',
        'EVI': 'mean',
        'cohort': 'first'
    })
    .reset_index()
)

print("Aggregated dataset size:", df_sez.shape)

# =========================
# 5. CS-STYLE ATT(g,t)
# =========================

def compute_att_gt(df, outcome):

    results = []

    cohorts = sorted(df['cohort'].unique())
    cohorts = [g for g in cohorts if g > 0]

    years = sorted(df['year'].unique())

    for g in cohorts:
        for t in years:

            treated = df[(df['cohort'] == g) & (df['year'] == t)]

            controls = df[
                ((df['cohort'] > t) | (df['cohort'] == 0)) &
                (df['year'] == t)
            ]

            if len(treated) == 0 or len(controls) == 0:
                continue

            att = treated[outcome].mean() - controls[outcome].mean()

            results.append({
                'cohort': g,
                'year': t,
                'event_time': t - g,
                'ATT': att,
                'n_treated': len(treated),
                'n_control': len(controls)
            })

    return pd.DataFrame(results)

# =========================
# 6. RUN FOR NDVI & EVI
# =========================

att_ndvi = compute_att_gt(df_sez, 'NDVI')
att_evi  = compute_att_gt(df_sez, 'EVI')

# =========================
# 7. EVENT STUDY
# =========================

# event_ndvi = att_ndvi.groupby('event_time')['ATT'].mean().reset_index()
event_evi  = att_evi.groupby('event_time')['ATT'].mean().reset_index()
#print("\nEvent Study NDVI:\n", event_ndvi)

event_ndvi = att_ndvi.groupby('event_time')['ATT'].mean().reset_index()

# ============================================
# APPLY EVENT WINDOW RESTRICTION HERE
# ============================================
event_ndvi = event_ndvi[
    (event_ndvi['event_time'] >= -3) &
    (event_ndvi['event_time'] <= 5)
].copy()

print("\nEvent Study NDVI (RESTRICTED):\n", event_ndvi)

print("\nEvent time range:", event_ndvi['event_time'].min(), "to", event_ndvi['event_time'].max())
# =========================
# 8. PRE-TREND TEST
# =========================

pre_ndvi = event_ndvi[event_ndvi['event_time'] < 0]['ATT']

t_stat, p_val = stats.ttest_1samp(pre_ndvi, 0)

print(f"\nPre-trend test NDVI: t={t_stat:.3f}, p={p_val:.3f}")

# =========================
# 9. POOLED ATT (POST)
# =========================

post_ndvi = event_ndvi[event_ndvi['event_time'] >= 0]['ATT']
pooled_att_ndvi = post_ndvi.mean()

print(f"\nPooled ATT NDVI (t>=0): {pooled_att_ndvi:.4f}")

# =========================
# 10. APPROX STANDARD ERROR
# =========================

se_ndvi = post_ndvi.std() / np.sqrt(len(post_ndvi))

print(f"Std Error (approx): {se_ndvi:.4f}")

# =========================
# 11. PLOT (PUBLICATION STYLE)
# =========================

plt.figure(figsize=(10,6))

plt.plot(event_ndvi['event_time'], event_ndvi['ATT'], marker='o', color='forestgreen')
plt.axhline(0, linestyle='--', color='black')
plt.axvline(0, linestyle=':', color='red')

plt.title('Event Study: SEZ Impact on NDVI (10km Buffer)')
plt.xlabel('Years Relative to SEZ Opening')
plt.ylabel('ATT (NDVI)')

plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# =========================
# 12. SAVE RESULTS
# =========================

event_ndvi.to_csv('event_study_ndvi.csv', index=False)
event_evi.to_csv('event_study_evi.csv', index=False)

print("\nDONE: Clean causal estimation complete.")


# normalized ATT
baseline = event_ndvi[event_ndvi['event_time'] == -1]['ATT'].values[0]
event_ndvi['ATT_norm'] = event_ndvi['ATT'] - baseline

print("\nEvent Study NDVI (normalized):\n", event_ndvi[['event_time', 'ATT_norm']])
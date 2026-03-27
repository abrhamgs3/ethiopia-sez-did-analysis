import pandas as pd
import numpy as np
from scipy import stats

INPUT_PATH = "data/processed/eep_final.csv"
df = pd.read_csv(INPUT_PATH, low_memory=False)

df['cohort'] = df['year_oper_ref']
df['treated'] = (df['year'] >= df['cohort']) & (df['cohort'] > 0)
df['never_treated'] = df['cohort'].isna() | (df['cohort'] == 0)

def compute_att_gt(df, outcome):
    atts = []
    cohorts = sorted(df['cohort'].dropna().unique())
    cohorts = [g for g in cohorts if g > 0]
    for g in cohorts:
        for t in range(int(df['year'].min()), int(df['year'].max()) + 1):
            treated = df[(df['cohort'] == g) & (df['year'] == t)]
            controls = df[((df['cohort'] > t) | (df['cohort'] == 0)) & (df['year'] == t)]
            if len(treated) == 0 or len(controls) == 0:
                continue
            att = treated[outcome].mean() - controls[outcome].mean()
            atts.append({
                'cohort': g,
                'year': t,
                'event_time': t - g,
                'ATT': att,
                'n_treated': len(treated),
                'n_control': len(controls)
            })
    return pd.DataFrame(atts)

# Example usage:
outcome = 'NDVI'  # or your outcome variable
att_df = compute_att_gt(df, outcome)

# Aggregate ATT
def aggregate_att(att_df):
    post = att_df[att_df['event_time'] >= 0]
    weights = post['n_treated']
    att = np.average(post['ATT'], weights=weights)
    return att

agg_att = aggregate_att(att_df)
print(f'Weighted post-treatment ATT: {agg_att:.4f}')

# Event Study
event_study = att_df.groupby('event_time')['ATT'].mean().reset_index()
print(event_study)

# Pre-Trend Test
pre = event_study[event_study['event_time'] < 0]
t_stat, p_val = stats.ttest_1samp(pre['ATT'], 0)
print(f'Pre-trend t-test: t={t_stat:.3f}, p={p_val:.3g}')
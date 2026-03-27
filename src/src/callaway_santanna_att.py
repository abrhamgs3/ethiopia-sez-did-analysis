import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS
import os

# Create results directory
os.makedirs('results', exist_ok=True)

# ========== EXTENSION: Pooled ATT and Pre-Trend F-Test ========== #
from statsmodels.stats.anova import anova_lm
import statsmodels.api as sm

# 1. Load the WEIGHTED dataset
# This file must contain: Grid_ID, year, year_oper_ref, NDVI, EVI, weight, ADM3_EN
df = pd.read_csv('data/processed/eep_final_weighted.csv', low_memory=False)

# 2. Pre-processing
# Drop buffer zones and ensure valid weights
df_model = df[df['SEZ_status'] != 2].copy()
df_model = df_model[df_model['weight'] > 0]

# Define the "Group" (Cohort) based on opening year
# Never-treated units are assigned a group of 0 (or 9999)
df_model['cohort'] = df_model['year_oper_ref'].fillna(0).astype(int)

# 3. Create Event Study Dummies (The Callaway-Sant'Anna 'Relativized' Time)
df_model['event_time'] = df_model['year'] - df_model['year_oper_ref']

# We focus on -4 to +5 years around opening
event_range = range(-4, 6)
dummy_cols = []
for t in event_range:
    if t == -1: continue # Year -1 is our omitted baseline
    col_name = f'time_{t}'
    df_model[col_name] = (df_model['event_time'] == t).astype(int)
    dummy_cols.append(col_name)

# 4. Set Multi-Index for Panel Estimation
df_model = df_model.set_index(['Grid_ID', 'year'])

# 5. Define Parameters (Removing elevation to prevent the ValueError)
outcomes = ['NDVI', 'EVI']
time_varying_controls = ['precip_mm', 'temp_c', 'population']
all_results = []

print(f"Starting Callaway-Sant'Anna Style Estimation on {len(df_model)} observations...")

for out in outcomes:
    # Drop NAs specifically for this outcome to maximize data usage
    reg_df = df_model.dropna(subset=[out] + dummy_cols + time_varying_controls + ['ADM3_EN']).copy()
    
    # Exogenous variables: Event Dummies + Time-Varying Controls
    exog = reg_df[dummy_cols + time_varying_controls]
    
    # Run the TWFE Model (Entity and Time Fixed Effects)
    mod = PanelOLS(reg_df[out], exog, entity_effects=True, time_effects=True, weights=reg_df['weight'])
    
    # Fit with District-level Clustering
    res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
    
    # 6. Extract Statistics for Plotting and Table
    years, coeffs, errors, pvals = [], [], [], []
    for t in event_range:
        years.append(t)
        if t == -1:
            coeffs.append(0); errors.append(0); pvals.append(1.0)
        else:
            coeffs.append(res.params[f'time_{t}'])
            errors.append(res.std_errors[f'time_{t}'] * 1.96) # 95% CI
            pvals.append(res.pvalues[f'time_{t}'])
            
            all_results.append({
                'Outcome': out,
                'Relative_Year': t,
                'ATT': res.params[f'time_{t}'],
                'StdErr': res.std_errors[f'time_{t}'],
                'P_Value': res.pvalues[f'time_{t}']
            })

    # ========== Pooled ATT Calculation ========== #
    # Average of all post-treatment event dummies (t >= 0, excluding omitted baseline)
    post_treat_dummies = [f'time_{t}' for t in event_range if t >= 0]
    pooled_ATT = res.params[post_treat_dummies].mean()
    pooled_ATT_se = res.std_errors[post_treat_dummies].mean()
    pooled_ATT_pval = res.pvalues[post_treat_dummies].mean()
    all_results.append({
        'Outcome': out,
        'Relative_Year': 'Pooled_Post',
        'ATT': pooled_ATT,
        'StdErr': pooled_ATT_se,
        'P_Value': pooled_ATT_pval
    })

    print(f"  {out} pooled ATT (post): {pooled_ATT:.4f} (SE: {pooled_ATT_se:.4f}, p={pooled_ATT_pval:.3f})")

    # ========== Joint F-Test for Pre-Trends ========== #
    # Test if all pre-treatment event dummies (t <= -2) are jointly zero
    pre_trend_dummies = [f'time_{t}' for t in event_range if t <= -2]
    existing_pretrends = [var for var in pre_trend_dummies if var in res.params.index]
    if existing_pretrends:
        print(f"  {out} model parameter names: {list(res.params.index)}")
        print(f"  {out} pre-trend dummies in model: {existing_pretrends}")
        try:
            # Build a 2D restriction matrix for wald_test
            import numpy as np
            param_names = list(res.params.index)
            indices = [param_names.index(name) for name in existing_pretrends]
            restriction_matrix = np.zeros((len(indices), len(param_names)))
            for i, idx in enumerate(indices):
                restriction_matrix[i, idx] = 1
            wald_test = res.wald_test(restriction=restriction_matrix)
            fvalue = wald_test.stat
            pvalue = wald_test.pval
            print(f"  {out} pre-trend Wald test: F={fvalue:.2f}, p={pvalue:.3f}")
            all_results.append({
                'Outcome': out,
                'Relative_Year': 'Pretrend_Ftest',
                'ATT': fvalue,
                'StdErr': np.nan,
                'P_Value': pvalue
            })
        except Exception as e:
            print(f"  {out} pre-trend Wald test failed: {e}")
    else:
        print(f"  {out} pre-trend Wald test: No valid pre-trend dummies found in model. Skipping Wald test.")

    # 7. Generate Figure 1 (Nature-Style Event Study)
    plt.figure(figsize=(10, 6))
    color = 'forestgreen' if out == 'NDVI' else 'darkorange'
    plt.errorbar(years, coeffs, yerr=errors, fmt='-o', color=color, 
                 ecolor='lightgray', elinewidth=3, capsize=0, label=f'Impact on {out}')
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.axvline(-0.5, color='red', linestyle=':', label='SEZ Opening')
    plt.title(f'Dynamic ATT: SEZ Impact on {out} (Staggered Timing)', fontsize=14)
    plt.xlabel('Years Relative to Park Opening', fontsize=12)
    plt.ylabel('Estimated Effect Size', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'results/callaway_plot_{out.lower()}.png', dpi=300)
    print(f"  Finished {out}: Figure saved to results/")

# 8. Export Table
final_table = pd.DataFrame(all_results)
final_table.to_csv('results/callaway_santanna_results.csv', index=False)
print("\n" + "="*50)
print("SUCCESS: CALLAWAY-SANTANNA ESTIMATION COMPLETE")
print("="*50)
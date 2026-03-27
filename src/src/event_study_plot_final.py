import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS
import os

# Create results directory
os.makedirs('results', exist_ok=True)

# 1. Load the WEIGHTED dataset
df = pd.read_csv('data/processed/eep_final_weighted.csv', low_memory=False)
df = df[df['SEZ_status'] != 2].copy() # Exclude Buffer

# 2. Setup Event Time (Relative to Opening Year)
df['event_time'] = df['year'] - df['year_oper_ref']

# 3. Create Time Dummies (-4 to +5 years)
# We exclude -1 as the Baseline/Reference Year
event_range = range(-4, 6)
dummy_cols = []
for t in event_range:
    if t == -1: continue
    col_name = f'time_{t}'
    df[col_name] = (df['event_time'] == t).astype(int)
    dummy_cols.append(col_name)

# 4. Define Parameters
# CRITICAL: We DO NOT include 'elevation' here. 
# Entity effects already account for it. Including it causes the crash.
time_varying_controls = ['precip_mm', 'temp_c', 'population']
outcomes = ['NDVI', 'EVI']
event_stats = []

# Set Multi-Index
df = df.set_index(['Grid_ID', 'year'])

print("Starting Staggered Timing (Callaway-Sant'Anna Style) Estimation...")

for out in outcomes:
    # Drop NAs for this specific outcome
    reg_df = df.dropna(subset=[out, 'weight', 'ADM3_EN'] + dummy_cols + time_varying_controls).copy()
    reg_df = reg_df[reg_df['weight'] > 0]
    
    # Define Exogenous variables
    exog = reg_df[dummy_cols + time_varying_controls]
    
    # 5. Initialize Model
    mod = PanelOLS(reg_df[out], exog, entity_effects=True, time_effects=True, weights=reg_df['weight'])
    
    # 6. THE FIX: Run WITHOUT 'drop_absorbed'
    # Since we manually excluded elevation, the model is 'clean' and won't crash.
    res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
    
    # 7. Extract Results
    plot_years, plot_coeffs, plot_errors = [], [], []
    for t in event_range:
        plot_years.append(t)
        if t == -1:
            plot_coeffs.append(0); plot_errors.append(0)
            event_stats.append({'Outcome': out, 'Year_Rel': t, 'Coef': 0, 'SE': 0, 'P-Val': 1.0})
        else:
            c, se, p = res.params[f'time_{t}'], res.std_errors[f'time_{t}'], res.pvalues[f'time_{t}']
            plot_coeffs.append(c)
            plot_errors.append(se * 1.96) # 95% CI
            event_stats.append({'Outcome': out, 'Year_Rel': t, 'Coef': c, 'SE': se, 'P-Val': p})

    # 8. Plotting
    plt.figure(figsize=(9, 5))
    color = 'forestgreen' if out == 'NDVI' else 'darkorange'
    plt.errorbar(plot_years, plot_coeffs, yerr=plot_errors, fmt='-o', 
                 color=color, ecolor='lightgray', elinewidth=2, capsize=4, label=f'{out} ATT')
    
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.axvline(-0.5, color='red', linestyle=':', label='Opening Year')
    plt.title(f'Staggered DiD: {out} Response to SEZ Opening', fontsize=13)
    plt.xlabel('Years Relative to Opening', fontsize=11)
    plt.ylabel('Estimated ATT (Weighted)', fontsize=11)
    plt.grid(axis='y', alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'results/event_study_{out.lower()}.png', dpi=300)
    print(f"  Finished {out} successfully.")

# Export Stats
pd.DataFrame(event_stats).to_csv('results/callaway_santanna_stats.csv', index=False)
print("\nDone! Check your 'results/' folder for the 2 plots and the stats table.")
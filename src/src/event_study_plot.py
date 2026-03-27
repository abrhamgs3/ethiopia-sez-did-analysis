import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linearmodels.panel import PanelOLS
import os

# Create results directory if it doesn't exist
os.makedirs('results', exist_ok=True)

# 1. Load the WEIGHTED dataset
df = pd.read_csv('data/processed/eep_final_weighted.csv', low_memory=False)
df = df[df['SEZ_status'] != 2].copy()

# Setup Event Time Logic
df['event_time'] = df['year'] - df['year_oper_ref']
event_range = range(-4, 6)
dummy_cols = []
for t in event_range:
    if t == -1: continue
    col_name = f'time_{t}'
    df[col_name] = (df['event_time'] == t).astype(int)
    dummy_cols.append(col_name)

# Define Variables (Manual removal of elevation to prevent ClusteredCovariance Error)
outcomes = ['NDVI', 'EVI']
time_varying_controls = ['precip_mm', 'temp_c', 'population']

# Set Panel Index
df = df.set_index(['Grid_ID', 'year'])

# --- PHASE 1: STANDARD TWFE (Table 1) ---
print("Running Standard TWFE Analysis...")
twfe_results = []
for out in outcomes:
    reg_df = df.dropna(subset=[out, 'did', 'weight', 'ADM3_EN'] + time_varying_controls).copy()
    reg_df = reg_df[reg_df['weight'] > 0]
    
    exog = reg_df[['did'] + time_varying_controls]
    mod = PanelOLS(reg_df[out], exog, entity_effects=True, time_effects=True, weights=reg_df['weight'])
    res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
    
    twfe_results.append({'Outcome': out, 'ATT': res.params['did'], 'P-Val': res.pvalues['did']})
    print(f"  {out} ATT: {res.params['did']:.6f}")

# --- PHASE 2: EVENT STUDY (Figure 1) ---
print("\nRunning Event Study Analysis...")
event_stats = []
for out in outcomes:
    reg_df = df.dropna(subset=[out] + dummy_cols + time_varying_controls + ['ADM3_EN']).copy()
    reg_df = reg_df[reg_df['weight'] > 0]
    
    exog = reg_df[dummy_cols + time_varying_controls]
    mod = PanelOLS(reg_df[out], exog, entity_effects=True, time_effects=True, weights=reg_df['weight'])
    
    # We NO LONGER use drop_absorbed=True here to avoid the ValueError
    res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
    
    plot_years, plot_coeffs, plot_errors = [], [], []
    for t in event_range:
        plot_years.append(t)
        if t == -1:
            plot_coeffs.append(0); plot_errors.append(0)
            event_stats.append({'Outcome': out, 'Year_Rel': t, 'Coef': 0, 'SE': 0})
        else:
            c, se = res.params[f'time_{t}'], res.std_errors[f'time_{t}']
            plot_coeffs.append(c); plot_errors.append(se * 1.96)
            event_stats.append({'Outcome': out, 'Year_Rel': t, 'Coef': c, 'SE': se})

    # Plotting
    plt.figure(figsize=(8, 5))
    color = 'forestgreen' if out == 'NDVI' else 'darkorange'
    plt.errorbar(plot_years, plot_coeffs, yerr=plot_errors, fmt='-o', color=color, 
                 ecolor='lightgray', elinewidth=2, capsize=4, label=f'{out} ATT')
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    plt.axvline(-0.5, color='red', linestyle=':', label='Opening')
    plt.title(f'Event Study: {out} Response to SEZ Opening')
    plt.legend(); plt.tight_layout()
    plt.savefig(f'results/event_study_{out.lower()}.png', dpi=300)

pd.DataFrame(event_stats).to_csv('results/event_study_stats_table.csv', index=False)
print("\nSuccess! Results and Plots generated.")
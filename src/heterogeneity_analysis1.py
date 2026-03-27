
import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS

import geopandas as gpd
from shapely.geometry import Point

INPUT_PATH = "data/processed/eep_final_weighted_with_centroids_filled.csv"
df = pd.read_csv(INPUT_PATH, low_memory=False)
# Only assign Owner/Sector to treated grids (SEZ_status==1)
treated_id = df['SEZ_status'] == 1
treated_df = df[treated_id].copy()


df_model = df[df['SEZ_status'] != 2].copy()

df_model = df[df['SEZ_status'] != 2].copy()

# 2. Define the Split Criteria (e.g., Elevation > 1500m)
# We do the split BEFORE setting the index to make it easier
highland_df = df_model[df_model['elevation_m'] > 1].copy()
lowland_df = df_model[df_model['elevation_m'] <= 1].copy()

# 3. Setup ParametersS
outcomes = ['NDVI']
# NOTICE: We only include variables that CHANGE over time here
time_varying_controls = ['precip_mm', 'temp_c', 'population']
het_results = []

# 4. Loop through the two separate dataframes
for label, sub_df in [("Highland (>1500m)", highland_df), ("Lowland (<=1500m)", lowland_df)]:
    print(f"Processing Sub-sample: {label}")
    # Prepare index for PanelOLS
    sub_df = sub_df.set_index(['Grid_ID', 'year'])
    for out in outcomes:
        # Clean data for this sub-sample
        reg_df = sub_df.dropna(subset=[out, 'did', 'weight', 'ADM3_EN'] + time_varying_controls).copy()
        reg_df = reg_df[reg_df['weight'] > 0]
        # Check if we actually have treated observations in this sub-sample
        if reg_df['did'].sum() == 0:
            print(f"  Skipping {label}: No treated observations found.")
            continue
        # Run the Model
        exog = reg_df[['did'] + time_varying_controls]
        mod = PanelOLS(reg_df[out], exog, entity_effects=True, time_effects=True, weights=reg_df['weight'])
        res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
        het_results.append({
            'Subsample': label,
            'Outcome': out,
            'ATT': res.params['did'],
            'P-Val': res.pvalues['did'],
            'N': int(res.nobs)
        })



# Diagnostic: Show treated counts by Owner and Sector
print("\nTreated (did==1) counts by Owner:")
print(df_model[df_model['did'] == 1]['Owner'].value_counts(dropna=False))
print("\nTreated (did==1) counts by Sector:")
print(df_model[df_model['did'] == 1]['Sector'].value_counts(dropna=False))

# 5. Display Elevation Comparison
comparison_df = pd.DataFrame(het_results)
print("\n" + "="*60)
print("HETEROGENEITY RESULTS: Elevation Split")
print("="*60)
print(comparison_df)

# 6. Heterogeneity by Ownership and Sector
print("\n" + "="*60)
print("HETEROGENEITY RESULTS: By Ownership and Sector")
print("="*60)
covariates = ['precip_mm', 'temp_c', 'population']
outcomes = ['NDVI']
het_results2 = []
for dimension in ['Owner', 'Sector']:
    if dimension not in df_model.columns:
        print(f"[Warning] {dimension} not found in data. Skipping.")
        continue
    groups = df_model[dimension].dropna().unique()
    for group in groups:
        print(f"  Estimating {dimension}: {group}...")
        # Subgroup: Current treated group + NEVER treated controls
        sub = df_model[(df_model[dimension] == group) | (df_model['did'] == 0)].copy()
        if sub['did'].sum() == 0:
            print(f"    Skipping {group}: No treated observations.")
            continue
        sub = sub.set_index(['Grid_ID', 'year'])
        for dv in outcomes:
            reg_df = sub.dropna(subset=[dv, 'did', 'weight', 'ADM3_EN'] + covariates).copy()
            reg_df = reg_df[reg_df['weight'] > 0]
            if reg_df['did'].sum() == 0:
                print(f"    Skipping {group} ({dv}): No treated obs after cleaning.")
                continue
            mod = PanelOLS(
                reg_df[dv],
                reg_df[['did'] + covariates],
                entity_effects=True,
                time_effects=True,
                weights=reg_df['weight']
            )
            res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
            het_results2.append({
                'Dimension': dimension,
                'Group': group,
                'Outcome': dv,
                'ATT': res.params['did'],
                'SE': res.std_errors['did'],
                'P-Value': res.pvalues['did'],
                'N': int(res.nobs)
            })
if het_results2:
    res_df2 = pd.DataFrame(het_results2)
    print(res_df2[['Dimension', 'Group', 'Outcome', 'ATT', 'SE', 'P-Value', 'N']])
else:
    print("No valid heterogeneity results by Ownership/Sector.")
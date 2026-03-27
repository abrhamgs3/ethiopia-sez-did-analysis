import pandas as pd
import numpy as np
from linearmodels.panel import PanelOLS
import os

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_final_weighted.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "heterogeneity_results.csv")

# Metadata mapping
parks_metadata = [
    {"District": "Bole", "Park": "Bole Lemi", "Owner": "Public", "Sector": "Textile"},
    {"District": "Hawassa", "Park": "Hawassa", "Owner": "Public", "Sector": "Textile"},
    {"District": "Kombolcha", "Park": "Kombolcha", "Owner": "Public", "Sector": "Textile"},
    {"District": "Enderta", "Park": "Mekelle", "Owner": "Public", "Sector": "Textile"},
    {"District": "Adama", "Park": "Adama", "Owner": "Public", "Sector": "Textile"},
    {"District": "Jimma", "Park": "Jimma", "Owner": "Public", "Sector": "Textile"},
    {"District": "Bahir Dar", "Park": "Bahir Dar", "Owner": "Public", "Sector": "Textile"},
    {"District": "Debre Berhan", "Park": "Debre Berhan", "Owner": "Public", "Sector": "Textile"},
    {"District": "Dire Dawa", "Park": "Dire Dawa", "Owner": "Public", "Sector": "Mixed"},
    {"District": "Akaki", "Park": "Kilinto/Huajian", "Owner": "Mixed", "Sector": "Mixed"},
    {"District": "Dukem", "Park": "Eastern", "Owner": "Private", "Sector": "Mixed"},
    {"District": "Lome", "Park": "George Shoe", "Owner": "Private", "Sector": "Leather"},
]

def run_heterogeneity_analysis():
    print("[heterogeneity] Loading weighted dataset...")
    df = pd.read_csv(PROCESSED_PATH, low_memory=False)
    
    # 1. DATA CLEANING: Force merge keys to be strings to avoid float vs str error
    df['ADM3_EN'] = df['ADM3_EN'].astype(str).str.strip().str.lower()
    
    meta_df = pd.DataFrame(parks_metadata)
    meta_df['District'] = meta_df['District'].astype(str).str.strip().str.lower()
    
    # 2. MERGE: Join on District names (much more reliable than park names)
    df = df.merge(meta_df, left_on="ADM3_EN", right_on="District", how="left")
    
    # Check if we have any matches
    if 'Owner' not in df.columns or df['Owner'].isna().all():
        print("!!! Error: No matches found between CSV districts and Metadata.")
        print("Check if ADM3_EN contains these names:", meta_df['District'].unique()[:5])
        return

    matched_count = df['Owner'].notna().sum()
    print(f"[heterogeneity] Successfully matched {matched_count} observations.")

    # 3. SETUP MODEL
    covariates = ["precip_mm", "temp_c", "population"]
    outcomes = ["NDVI", "EVI"]
    results = []
    
    # We analyze by splitting the treated groups
    for dimension in ["Owner", "Sector"]:
        groups = df[dimension].dropna().unique()
        
        for group in groups:
            print(f"  Estimating {dimension}: {group}...")
            
            # Subgroup: Current treated group + NEVER treated controls
            sub = df[(df[dimension] == group) | (df['did'] == 0)].copy()
            
            if sub['did'].sum() == 0:
                continue
            
            sub = sub.set_index(['Grid_ID', 'year'])
            
            for dv in outcomes:
                reg_df = sub.dropna(subset=[dv, 'did', 'weight', 'ADM3_EN'] + covariates).copy()
                reg_df = reg_df[reg_df['weight'] > 0]
                
                # Run the model
                mod = PanelOLS(
                    reg_df[dv], 
                    reg_df[['did'] + covariates], 
                    entity_effects=True, 
                    time_effects=True, 
                    weights=reg_df['weight']
                )
                
                res = mod.fit(cov_type='clustered', clusters=reg_df['ADM3_EN'])
                
                results.append({
                    "Dimension": dimension,
                    "Group": group,
                    "Outcome": dv,
                    "ATT": res.params["did"],
                    "SE": res.std_errors["did"],
                    "P-Value": res.pvalues["did"],
                    "N": int(res.nobs)
                })

    # 4. EXPORT
    if results:
        res_df = pd.DataFrame(results)
        res_df.to_csv(OUTPUT_PATH, index=False)
        print(f"\n[heterogeneity] Results saved to {OUTPUT_PATH}")
        print(res_df[res_df['Outcome'] == 'NDVI'][['Group', 'ATT', 'P-Value']])
    else:
        print("No results were generated. Check 'did' variation.")

if __name__ == "__main__":
    run_heterogeneity_analysis()
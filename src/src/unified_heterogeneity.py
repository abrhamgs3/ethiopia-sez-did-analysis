"""
Unified SEZ Heterogeneity Pipeline - FINAL.
Combines analysis and visualization with robust persistence and weight handling.
"""
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")

# Metadata from user (Abagna 2025 aligned)
parks_metadata = [
    {"Park": "Bole Lemi", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Hawassa", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Kombolcha", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Mekelle", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Adama", "Owner": "Public", "Sector": "Textile/Machinery"},
    {"Park": "Jimma", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Bahir Dar", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Debre Berhan", "Owner": "Public", "Sector": "Textile/Apparel"},
    {"Park": "Dire Dawa", "Owner": "Public", "Sector": "Mixed"},
    {"Park": "Kilinto", "Owner": "Public", "Sector": "Pharmaceutical"},
    {"Park": "Eastern", "Owner": "Private", "Sector": "Mixed/Building"},
    {"Park": "DBL", "Owner": "Private", "Sector": "Apparel"},
    {"Park": "Huajian", "Owner": "Private", "Sector": "Footwear"},
    {"Park": "George Shoe", "Owner": "Private", "Sector": "Leather"},
]

def run_unified_heterogeneity():
    print("[unified_hetero] Loading panel...")
    df = pd.read_csv(PROCESSED_PATH)
    
    if 'industrial_park_name' not in df.columns:
        print("  Error: industrial_park_name missing.")
        return

    meta_df = pd.DataFrame(parks_metadata)
    df = df.merge(meta_df, left_on="industrial_park_name", right_on="Park", how="left")
    
    owner_col = 'Owner_y' if 'Owner_y' in df.columns else 'Owner'
    df['Owner_fixed'] = df[owner_col]
    
    results = []
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    
    print("[unified_hetero] Modeling...")
    for owner in ["Public", "Private"]:
        sub = df[(df["Owner_fixed"] == owner) | (df["SEZ"] == 0)].copy()
        if sub.empty or len(sub[sub["Owner_fixed"] == owner]) == 0:
            continue
            
        sub["post"] = sub["post"].fillna(0)
        sub["did"] = (sub["Owner_fixed"] == owner).astype(int) * sub["post"]
        
        for dv in ["NDVI", "EVI"]:
            y = sub[dv].dropna()
            X = sub.loc[y.index, ["did", "post"] + covariates]
            X = sm.add_constant(X)
            
            # ABSOLUTELY ROBUST WEIGHT HANDLING
            if "weight" in sub.columns:
                w = pd.to_numeric(sub.loc[y.index, "weight"], errors='coerce').fillna(1.0)
            else:
                w = np.ones(len(y))
            
            res = sm.WLS(y, X, weights=w).fit(cov_type="HC1")
            results.append({
                "Group": owner, "Outcome": dv, "ATT": res.params["did"], "SE": res.bse["did"]
            })
            print(f"    {owner} {dv}: {res.params['did']:.4f}")

    # Visualization
    print("[unified_hetero] Visualizing...")
    res_df = pd.DataFrame(results)
    ndvi_res = res_df[res_df["Outcome"] == "NDVI"]
    
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    sns.barplot(data=ndvi_res, x="Group", y="ATT", palette="viridis")
    
    for i, row in ndvi_res.reset_index().iterrows():
        plt.errorbar(i, row["ATT"], yerr=1.96*row["SE"], fmt='none', color='black', alpha=0.5, capsize=5)

    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title("Environmental Performance by Ownership Model (NDVI ATT)", fontsize=14, fontweight='bold')
    plt.ylabel("ATT (Environmental Improvement Index)", fontsize=12)
    
    # SAVE TO ROOT FOR PERSISTENCE
    FINAL_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\hetero_own.png"
    plt.savefig(FINAL_PATH, dpi=300, bbox_inches='tight')
    plt.close()
    
    if os.path.exists(FINAL_PATH):
        print(f"  SUCCESS: Saved and verified {FINAL_PATH}")

if __name__ == "__main__":
    run_unified_heterogeneity()

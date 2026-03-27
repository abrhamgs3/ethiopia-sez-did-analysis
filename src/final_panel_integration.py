"""
Final Panel Integration Module.
Enriches the primary analytical panel with Market Access and Metadata.
"""
import pandas as pd
import os

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")
# READ FROM ROOT FOR PERSISTENCE
INFRA_PATH = os.path.join(BASE_DIR, "road_density_longitudinal.csv")
# SAVE TO ROOT FOR PERSISTENCE
FINAL_OUT = os.path.join(BASE_DIR, "eep_market_access_final.csv")

def integrate_final_panel():
    print("[final_integration] Loading panel and infra data...")
    df = pd.read_csv(PROCESSED_PATH)
    infra = pd.read_csv(INFRA_PATH)
    
    # 1. Join Infrastructure (Market Access)
    # Join on ADM3_EN and year
    print(f"  Initial panel: {len(df)} rows")
    df = df.merge(
        infra[['ADM3_EN', 'year', 'road_density', 'road_length_m']], 
        on=['ADM3_EN', 'year'], 
        how='left'
    )
    
    # Normalize Road Density: if NaN for a non-study district, we might want to keep it NaN 
    # or interpolate from national mean if needed, but for now we keep as is.
    
    # 2. Variable Creation: Market Access Interaction
    # Interact road density with the treatment indicator
    df['road_interact'] = df['road_density'] * df['did']
    
    # 3. Save
    df.to_csv(FINAL_OUT, index=False)
    print(f"  Successfully integrated Market Access. Saved to {FINAL_OUT}")
    print(f"  Sample summary: Road records found in {df.road_density.notna().sum()} observations")

if __name__ == "__main__":
    integrate_final_panel()

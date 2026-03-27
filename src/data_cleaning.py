"""
Data Cleaning Module for SEZ Environmental Impact Analysis (Longitudinal).
"""
import os
import pandas as pd
import numpy as np

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "processed", "comprehensive_sez_panel_fixed.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")

def clean_data(raw_path: str = RAW_PATH, out_path: str = OUT_PATH):
    print(f"[data_cleaning] Ingesting longitudinal panel: {raw_path}")
    df = pd.read_csv(raw_path)
    print(f"  Raw records found: {len(df)}")

    # 1. Column Alignment
    if 'SEZ_status' in df.columns:
        df = df.rename(columns={'SEZ_status': 'SEZ'})
    
    # Rename to analysis-ready names
    df = df.rename(columns={
        'elevation_m': 'Elevation_m',
        'precip_mm': 'Rainfall_mm',
        'temp_c': 'Temperature_C',
        'NTL': 'NighttimeLight_nW'
    })

    modeling_cols = ["NDVI", "Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    
    # 2. Filtering missing covariates
    before = len(df)
    df = df.dropna(subset=modeling_cols)
    after = len(df)
    print(f"  Dropped {before - after} rows with missing covariates -> {after} rows remain")

    # 3. Treatment Identification (Staggered DiD)
    # treated indicator (SEZ=1 is host)
    df["treated"] = (df["SEZ"] == 1).astype(int)
    # spillover indicator (SEZ=2 is adjacent)
    df["spillover"] = (df["SEZ"] == 2).astype(int)

    # Assignment of 'post' and 'did'
    # year_oper is already in the panel from fix_panel_spatial.py
    # If missing (control), assign a dummy reference (median year_oper) for balanced analysis
    median_oper = df.loc[df["treated"] == 1, "year_oper"].median()
    df["year_oper_ref"] = df["year_oper"].fillna(median_oper)
    
    df["post"] = (df["year"] >= df["year_oper_ref"]).astype(int)
    # True DiD only for treated cells in their post period
    df["did"] = df["treated"] * (df["year"] >= df["year_oper"]).fillna(False).astype(int)
    df["spillover_post"] = df["spillover"] * df["post"]

    # 4. Event Time (Years relative to SEZ opening)
    df["event_time"] = df["year"] - df["year_oper"]

    # 5. District and Grid Identifiers
    df["district_id"] = pd.factorize(df["ADM3_EN"])[0]

    # Save
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"  Saved final analytical panel to {out_path}")
    print(f"  SEZ distribution: {df['SEZ'].value_counts().to_dict()}")

if __name__ == "__main__":
    clean_data()

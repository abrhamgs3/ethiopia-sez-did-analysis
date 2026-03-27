"""
Exploratory Data Analysis (EDA) Script for SEZ Environmental Impact

This script performs basic EDA on the processed SEZ dataset:
- Summary statistics
- Distributions of EVI and NDVI
- Correlation matrices for covariates
- Annual means table
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "eep_processed.csv")

def run_eda():
    if not os.path.exists(PROCESSED_PATH):
        print(f"File not found: {PROCESSED_PATH}. Please run data cleaning first.")
        return

    df = pd.read_csv(PROCESSED_PATH)
    print("=" * 60)
    print("  SEZ Environmental Impact - EDA Summary")
    print("=" * 60)
    
    print(f"\n1. Data Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
    print("\n2. SEZ Categories:")
    print(df["SEZ"].map({0: "Control", 1: "Treated", 2: "Spillover"}).value_counts())
    
    print("\n3. Treatment Years (year_oper) for SEZ=1:")
    print(df.loc[df["SEZ"] == 1, ["Grid_ID", "year_oper"]].drop_duplicates()["year_oper"].value_counts().sort_index())
    
    print("\n4. Summary Statistics (EVI and NDVI):")
    print(df[["EVI", "NDVI"]].describe().T)
    
    print("\n5. Covariate Summary:")
    covCols = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    print(df[covCols].describe().T)
    
    print("\n6. Covariate Correlation Matrix (Spearman):")
    print(df[covCols + ["EVI", "NDVI"]].corr(method="spearman").round(3))
    
    print("\n7. Annual Means of EVI by SEZ:")
    means = df.groupby(["year", "SEZ"])["EVI"].mean().unstack()
    means.columns = ["Control", "Treated", "Spillover"]
    print(means.round(4))
    
    print("\nDone.")

if __name__ == "__main__":
    run_eda()

import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import WLS
import os

PROCESSED_PATH = "data/processed/eep_processed.csv"
OUT_PATH = "results/annex_heterogeneity.csv"

def run_heterogeneous_effects():
    df = pd.read_csv(PROCESSED_PATH)
    
    # Identify unique treated districts
    districts = df[df["SEZ"] == 1]["ADM3_EN"].unique()
    
    # Covariates and Fixed Effects
    covariates = ["Elevation_m", "Rainfall_mm", "Temperature_C", "NighttimeLight_nW"]
    year_dums = pd.get_dummies(df["year"], prefix="yr", drop_first=True, dtype=float)
    
    rows = []
    for dist in districts:
        print(f"  Estimating for {dist}...")
        # Subset to this host + all controls (SEZ=0)
        sub = df[(df["ADM3_EN"] == dist) | (df["SEZ"] == 0)].copy()
        
        # treated = 1 if current district, else 0
        sub["treated_local"] = (sub["ADM3_EN"] == dist).astype(int)
        sub["did_local"] = sub["treated_local"] * sub["post"]
        
        y = sub["NDVI"]
        X_vars = ["treated_local", "post", "did_local"] + covariates
        X = sm.add_constant(pd.concat([sub[X_vars], year_dums.loc[sub.index]], axis=1).astype(float))
        
        # Drop columns with no variation
        X = X.loc[:, X.nunique() > 1]
        
        model = WLS(y, X, weights=sub["weight"])
        try:
            res = model.fit(cov_type="HC1")
            att = res.params["did_local"]
            p = res.pvalues["did_local"]
            year_oper = sub[sub["treated_local"] == 1]["year_oper"].iloc[0]
            
            rows.append({
                "SEZ Name": dist,
                "Year Operational": int(year_oper),
                "NDVI Coefficient": att,
                "Significant": "Yes" if p < 0.05 else "No"
            })
        except:
            print(f"    Failed for {dist}")
            
    annex_df = pd.DataFrame(rows)
    annex_df.to_csv(OUT_PATH, index=False)
    print(f"  Saved Annex stats to {OUT_PATH}")

if __name__ == "__main__":
    run_heterogeneous_effects()

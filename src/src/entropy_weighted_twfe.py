import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
import os

def calculate_strict_weights(df, covs):
    print("Step 1: Calculating STRICT Entropy Balancing (With Scaling)...")
    
    bal_df = df.dropna(subset=covs + ['treated']).copy()
    
    # CRITICAL: Scale covariates to prevent math overflow
    scaler = StandardScaler()
    bal_df[covs] = scaler.fit_transform(bal_df[covs])
    
    treated = bal_df[bal_df['treated'] == 1][covs]
    control = bal_df[(bal_df['treated'] == 0) & (bal_df['SEZ_status'] == 0)][covs]
    
    # Target: Means AND Variances
    targets = np.concatenate([treated.mean(axis=0).values, treated.var(axis=0).values])
    X_c_combined = np.hstack([control.values, control.values**2])
    
    # Optimization
    lambdas = np.zeros(X_c_combined.shape[1])
    def loss(l, X, t):
        dot_prod = np.clip(X @ l, -500, 500) # Prevents exp(700+) overflow
        weights = np.exp(dot_prod)
        return np.log(np.sum(weights)) - np.dot(t, l)
    
    res = minimize(loss, lambdas, args=(X_c_combined, targets), method='BFGS', tol=1e-5)
    
    # Apply weights
    if res.success:
        print("   Optimization Successful!")
        raw_weights = np.exp(np.clip(X_c_combined @ res.x, -500, 500))
        normalized_weights = (raw_weights / np.sum(raw_weights)) * len(control)
    else:
        print("   Warning: Optimization did not converge. Using uniform weights.")
        normalized_weights = np.ones(len(control))

    bal_df['weight'] = 0.0
    bal_df.loc[bal_df['treated'] == 1, 'weight'] = 1.0
    bal_df.loc[(bal_df['treated'] == 0) & (bal_df['SEZ_status'] == 0), 'weight'] = normalized_weights
        
    return bal_df

def main():
    df = pd.read_csv('data/processed/eep_processed_v4.csv', low_memory=False)
    covs = ['elevation_m', 'precip_mm', 'temp_c', 'population']
    outcomes = ['NDVI', 'EVI']
    
    # 1. Balance
    df_balanced = calculate_strict_weights(df, covs)
    
    # 2. Regress
    print("\nStep 2: Running Weighted TWFE...")
    results_list = []
    # Ensure control units are NOT dropped (check for > 0)
    reg_df = df_balanced[df_balanced['weight'] > 0].copy()
    
    print(f"   Final Regression N: {len(reg_df)} ({reg_df['treated'].sum()} treated)")

    reg_df['cluster_id'] = reg_df['ADM3_EN'].fillna(reg_df['Grid_ID'].astype(str))

    for out in outcomes:
        reg_df['y_fe'] = reg_df[out] - reg_df.groupby('Grid_ID')[out].transform('mean')
        reg_df['did_fe'] = reg_df['did'] - reg_df.groupby('Grid_ID')['did'].transform('mean')
        reg_df['y_final'] = reg_df['y_fe'] - reg_df.groupby('year')['y_fe'].transform('mean')
        reg_df['did_final'] = reg_df['did_fe'] - reg_df.groupby('year')['did_fe'].transform('mean')
        
        X = sm.add_constant(reg_df['did_final'])
        model = sm.WLS(reg_df['y_final'], X, weights=reg_df['weight'])
        
        # Safe clustering
        n_clusters = reg_df['cluster_id'].nunique()
        res = model.fit(cov_type='cluster', cov_kwds={'groups': reg_df['cluster_id']})
        
        results_list.append({
            'Outcome': out, 'ATT': res.params['did_final'], 
            'P-Value': res.pvalues['did_final'], 'N': int(res.nobs), 'Clusters': n_clusters
        })

    print("\n" + "="*60)
    print(pd.DataFrame(results_list))

if __name__ == "__main__":
    main()
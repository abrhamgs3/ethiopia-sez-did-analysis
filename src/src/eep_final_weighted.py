import pandas as pd
# Import the balancing function from your existing script
from entropy_weighted_twfe import calculate_strict_weights 

# 1. Load the v4 data
df = pd.read_csv('data/processed/eep_processed_v4.csv', low_memory=False)

# 2. Define your covariates again
covs = ['elevation_m', 'precip_mm', 'temp_c', 'population']

# 3. Generate the weights
df_weighted = calculate_strict_weights(df, covs)

# 4. SAVE THE FILE PERMANENTLY
df_weighted.to_csv('data/processed/eep_final_weighted.csv', index=False)
print("Success! 'weight' column is now permanently saved in eep_final_weighted.csv")
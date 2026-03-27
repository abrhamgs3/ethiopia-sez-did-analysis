import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data

df = pd.read_csv('results/event_study_ndvi.csv')
# Use correct columns: 'event_time', 'coef', 'ci_lo', 'ci_hi', 'pvalue'

sns.set(style="whitegrid", font_scale=1.2)
plt.figure(figsize=(8, 5))

# Plot point estimates and 95% CI
plt.errorbar(
    df['event_time'],
    df['coef'],
    yerr=[df['coef'] - df['ci_lo'], df['ci_hi'] - df['coef']],
    fmt='o',
    color='C0',
    ecolor='C0',
    elinewidth=2,
    capsize=4,
    label='Estimate ± 95% CI'
)

# Highlight years -3 to -1 if p-value > 0.05 (statistically insignificant)
pre_period = df[(df['event_time'] >= -3) & (df['event_time'] <= -1)]
insig = pre_period[pre_period['pvalue'] > 0.05]
plt.scatter(insig['event_time'], insig['coef'], color='gray', s=80, zorder=5, label='Parallel Trends (NS)')

# Vertical line at 0 (SEZ opening)
plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='SEZ Opening')

plt.xlabel('Years relative to SEZ Opening')
plt.ylabel('NDVI Change')
plt.title('Event Study: NDVI Response to SEZ Opening')
plt.legend()
plt.tight_layout()

# Save as high-res PDF
plt.savefig('results/figures/event_study_ndvi_seaborn.pdf', dpi=300)
plt.close()

print('Plot saved to results/figures/event_study_ndvi_seaborn.pdf')

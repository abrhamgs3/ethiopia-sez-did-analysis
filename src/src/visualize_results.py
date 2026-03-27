import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set Seaborn style for publication-quality plots
sns.set(style="whitegrid", context="talk", font_scale=1.2)

# Read event study results
csv_path = "results/event_study_ndvi.csv"
df = pd.read_csv(csv_path)

# Prepare data
x = df['event_time']
y = df['coef']
yerr = 1.96 * df['se']  # 95% CI

fig, ax = plt.subplots(figsize=(8, 5))

# Plot coefficient line
ax.plot(x, y, marker='o', color='C0', label='Estimate')
# Plot 95% CI as error bars
ax.errorbar(x, y, yerr=yerr, fmt='o', color='C0', capsize=4, alpha=0.8)

# Vertical dashed line at event time 0
ax.axvline(0, color='k', linestyle='--', lw=1.5, label='SEZ Start (Year 0)')

# Axis labels and title
ax.set_xlabel('Years since SEZ Start')
ax.set_ylabel('Coefficient')
ax.set_title('Event Study: NDVI Response to SEZ Opening')

# Add horizontal line at 0
ax.axhline(0, color='grey', lw=1, linestyle=':')

# Legend
ax.legend(frameon=True)

# Tight layout and save
plt.tight_layout()
plt.savefig('results/figures/event_study_ndvi_pub.png', dpi=300)
plt.show()
plt.show()

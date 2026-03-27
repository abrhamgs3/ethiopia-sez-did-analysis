import pandas as pd

# Example data: Replace with your actual balanced data file if available
# Here, we use the values from your LaTeX and AGENTS.md for illustration
balance_data = {
    'Variable': ['Elevation (m)', 'Rainfall (mm)', r'Temperature ($^\circ$C)'],
    'Treated': [2153.4, 1084.2, 18.2],
    'Control Unweighted': [1842.1, 1012.3, 20.1],
    'Control Weighted': [2153.4, 1084.2, 18.2]
}
df = pd.DataFrame(balance_data)

# Generate LaTeX table
latex_table = r"""
\begin{table}[ht]
\centering
\caption{Covariate Means Before and After Entropy Balancing (Baseline Year)}
\label{tab:balance}
\begin{tabular}{lccc}
	oprule
Variable & Treated (SEZ=1) & Control Unweighted & Control Weighted \\
\midrule
"""
for _, row in df.iterrows():
    latex_table += f"{row['Variable']} & {row['Treated']} & {row['Control Unweighted']} & {row['Control Weighted']} \\\n"
latex_table += r"""\bottomrule
\end{tabular}
\end{table}
"""

with open("results/balance_table.tex", "w") as f:
    f.write(latex_table)

print("LaTeX table saved to results/balance_table.tex")

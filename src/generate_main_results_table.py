import pandas as pd
import numpy as np

# Read the results
csv_path = "results/main_results_summary.csv"
df = pd.read_csv(csv_path)

# Prepare columns for LaTeX
rename = {
    'ATT': 'Coefficient ($\\beta$)',
    'P-Value': 'Std. Error',
    'Variable': 'Variable',
    'N': 'N'
}
df = df.rename(columns=rename)

# Calculate Std. Error from p-value and coefficient if possible (for p<0.5, two-sided normal approx)
def calc_se(row):
    coef = row['Coefficient ($\\beta$)']
    pval = row['Std. Error']
    if pd.isnull(pval) or pval == '':
        return ''
    try:
        pval = float(pval)
    except:
        return ''
    # For p=0, we can't recover SE, so leave blank
    if pval == 0.0:
        return ''
    # For reporting, leave as blank if p>0.5 (not significant)
    if pval > 0.5:
        return ''
    # Approximate z = coef/se, p = 2*(1-norm.cdf(abs(z))) => se = abs(coef)/z
    from scipy.stats import norm
    z = abs(norm.ppf(pval/2))
    if z == 0:
        return ''
    return f"{abs(coef)/z:.4f}"

df['Std. Error'] = df.apply(calc_se, axis=1)

# Add stars for significance
star = lambda p: '***' if (not pd.isnull(p) and p != '' and float(p) < 0.01) else ''
df['stars'] = df['Std. Error'].combine(df['Std. Error'], lambda se, p: star(p))

def format_row(row):
    coef = f"{row['Coefficient ($\\beta$)']:.4f}{row['stars']}"
    se = row['Std. Error'] if row['Std. Error'] != '' else '--'
    return f"{row['Variable']} & {coef} & {se} & {int(row['N'])} \\"  # N as int

latex_table = r"""
\begin{table}[ht]
\centering
\caption{Difference-in-Differences Estimates: Main and Spillover Effects}
\label{tab:mainresults}
\begin{tabular}{lccc}
\toprule
Variable & Coefficient ($\beta$) & Std. Error & N \\
\midrule
"""
latex_table += "\n".join(df.apply(format_row, axis=1))
latex_table += r"""
\bottomrule
\end{tabular}
\begin{tablenotes}
\item \textit{Notes:} *** $p<0.01$. Std. Error is blank if not recoverable from reported p-value.
\end{tablenotes}
\end{table}
"""

with open("results/main_results_summary_table.tex", "w") as f:
    f.write(latex_table)

print("LaTeX table saved to results/main_results_summary_table.tex")

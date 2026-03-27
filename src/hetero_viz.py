"""
SEZ Heterogeneity Visualization Module - Robust.
Generates comparative plots for Public vs. Private industrial environmental performance.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# RELATIVE PATHS FOR STABILITY
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(BASE_DIR, "results", "heterogeneity_results.csv")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")

def visualize_heterogeneity():
    print(f"[hetero_viz] Working Directory: {os.getcwd()}")
    print(f"[hetero_viz] Looking for results at: {RESULTS_PATH}")
    
    if not os.path.exists(RESULTS_PATH):
        print(f"[hetero_viz] ERROR: {RESULTS_PATH} does not exist.")
        if os.path.exists(os.path.join(BASE_DIR, "results")):
             print(f"[hetero_viz] Contents of {os.path.join(BASE_DIR, 'results')}: {os.listdir(os.path.join(BASE_DIR, 'results'))}")
        return

    df = pd.read_csv(RESULTS_PATH)
    os.makedirs(FIG_DIR, exist_ok=True)
    
    # Ownership Comparison (Public vs Private)
    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Filter for NDVI for primary comparison
    ndvi_df = df[df["Outcome"] == "NDVI"].copy()
    if ndvi_df.empty:
        print("[hetero_viz] No NDVI results found to plot.")
        return
        
    sns.barplot(data=ndvi_df, x="Group", y="ATT", palette="viridis")
    
    # Add Error Bars
    for i, row in ndvi_df.reset_index().iterrows():
        ci = 1.96 * row["SE"]
        plt.errorbar(i, row["ATT"], yerr=ci, fmt='none', color='black', alpha=0.5, capsize=5)

    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title("Environmental Performance by Ownership Model (NDVI ATT)", fontsize=14, fontweight='bold')
    plt.ylabel("ATT (Environmental Improvement Index)", fontsize=12)
    plt.xlabel("Governance Regime", fontsize=12)
    
    out_path = os.path.join(FIG_DIR, "heterogeneity_ownership.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"  Saved ownership heterogeneity plot to {out_path}")

if __name__ == "__main__":
    visualize_heterogeneity()

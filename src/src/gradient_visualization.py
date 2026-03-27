"""
Spatial Gradient Visualization Module.
Generates distance-decay plots and land-cover transition heatmaps.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
ATTS_PATH = os.path.join(BASE_DIR, "results", "gradient_atts.csv")
TRANS_PATH = os.path.join(BASE_DIR, "results", "landcover_transitions.csv")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")

def visualize_gradient_results():
    print("[gradient_viz] Loading results...")
    atts = pd.read_csv(ATTS_PATH)
    trans = pd.read_csv(TRANS_PATH)
    os.makedirs(FIG_DIR, exist_ok=True)
    
    # 1. Distance Decay Plot (ATTs)
    plt.figure(figsize=(10, 6))
    # Order bins
    bin_order = ["Core", "Inner", "Outer", "Regional"]
    atts["Bin"] = pd.Categorical(atts["Bin"], categories=bin_order, ordered=True)
    
    sns.lineplot(data=atts, x="Bin", y="ATT", hue="Outcome", marker="o", linewidth=2.5)
    
    # Add Error Bars (95% CI)
    for i, row in atts.iterrows():
        ci = 1.96 * row["SE"]
        plt.errorbar(row["Bin"], row["ATT"], yerr=ci, fmt='none', color='gray', alpha=0.5, capsize=5)

    plt.axhline(0, color='black', linestyle='--', alpha=0.3)
    plt.title("Environmental Impact by Distance from SEZ Centroid (Green Halo Effect)", fontsize=14, fontweight='bold')
    plt.ylabel("ATT (Marginal Change in Index)", fontsize=12)
    plt.xlabel("Spatial Buffer (Distance from SEZ)", fontsize=12)
    plt.grid(True, alpha=0.2)
    
    out_path = os.path.join(FIG_DIR, "distance_decay_halo.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"  Saved distance-decay plot to {out_path}")
    
    # 2. Land-cover Transitions Heatmap (Top transitions per bin)
    plt.figure(figsize=(12, 8))
    # Filter for top transitions to keep it clean
    top_trans = trans[trans["Pct"] > 0.01].pivot(index="Transition", columns="Bin", values="Pct").fillna(0)
    # Reorder columns
    top_trans = top_trans[[c for c in bin_order if c in top_trans.columns]]
    
    sns.heatmap(top_trans, annot=True, cmap="YlGn", fmt=".1%", cbar_kws={'label': 'Transition Probability'})
    plt.title("Land-Cover Transition Probabilities by Spatial Buffer", fontsize=14, fontweight='bold')
    plt.xlabel("Distance Buffer", fontsize=12)
    plt.ylabel("Habitat Shift", fontsize=12)
    
    out_path_lc = os.path.join(FIG_DIR, "landcover_transition_heatmap.png")
    plt.savefig(out_path_lc, dpi=300, bbox_inches='tight')
    print(f"  Saved land-cover heatmap to {out_path_lc}")

if __name__ == "__main__":
    visualize_gradient_results()

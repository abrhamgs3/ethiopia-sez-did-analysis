"""
Robust Visualization Module: Comparative Event-Study.
Overlays Callaway & Sant'Anna results with standard TWFE.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

sns.set_theme(style="whitegrid")

def plot_robust_comparison():
    print("[robust_visualization] Loading estimates...")
    # 1. Load CS results
    cs_path = os.path.join(RESULTS_DIR, "cs_event_study_ndvi.csv")
    if not os.path.exists(cs_path):
        print(f"Error: {cs_path} not found.")
        return
    cs_df = pd.read_csv(cs_path)
    
    # 2. Load TWFE results (pre-computed in modeling.py results)
    twfe_path = os.path.join(RESULTS_DIR, "event_study_ndvi.csv")
    if not os.path.exists(twfe_path):
        print(f"Error: {twfe_path} not found.")
        return
    twfe_df = pd.read_csv(twfe_path)
    
    # Ensure event_time is and int
    cs_df["event_time"] = cs_df["event_time"].astype(int)
    twfe_df["event_time"] = twfe_df["event_time"].astype(int)
    
    # Filter for overlap in event_time (mostly positive)
    common_et = sorted(list(set(cs_df["event_time"]).intersection(set(twfe_df["event_time"]))))
    common_et = [et for et in common_et if et >= 0]
    
    cs_plot = cs_df[cs_df["event_time"].isin(common_et)]
    twfe_plot = twfe_df[twfe_df["event_time"].isin(common_et)]
    
    plt.figure(figsize=(10, 6))
    
    # Plot TWFE (Traditional)
    plt.plot(twfe_plot["event_time"], twfe_plot["coef"], label="Standard TWFE (Biased)", 
             marker="s", linestyle="--", color="gray", alpha=0.7)
    
    # Plot CS (Robust)
    plt.plot(cs_plot["event_time"], cs_plot["att"], label="Callaway & Sant’Anna (Robust)", 
             marker="o", linewidth=2.5, color="maroon")
    
    plt.axhline(0, color="black", linewidth=1.2, linestyle="-")
    
    plt.title("Robustness Check: CS (2021) vs. Standard TWFE (NDVI)", fontsize=14)
    plt.xlabel("Years Relative to SEZ Opening", fontsize=12)
    plt.ylabel("Estimated Impact on NDVI", fontsize=12)
    plt.legend()
    
    os.makedirs(FIG_DIR, exist_ok=True)
    out_path = os.path.join(FIG_DIR, "robust_comparison_ndvi.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[robust_visualization] Saved comparison plot to {out_path}")

if __name__ == "__main__":
    plot_robust_comparison()

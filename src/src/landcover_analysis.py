"""
Land-Cover Transition Module: ESA WorldCover.
Analyzes habitat shifts (e.g. Cropland to Built-up) per spatial bin.
"""
import pandas as pd
import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRADIENT_PANEL_PATH = os.path.join(BASE_DIR, "data", "processed", "spatial_gradient_panel.csv")
OUT_PATH = os.path.join(BASE_DIR, "results", "landcover_transitions.csv")

# ESA WorldCover Labels
LC_MAP = {
    10: "Trees",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Barren",
    80: "Water",
    90: "Wetland"
}

def analyze_transitions():
    print("[landcover_analysis] Loading gradient panel...")
    df = pd.read_csv(GRADIENT_PANEL_PATH)
    
    # 1. Isolate Baseline vs. Terminal
    df["Grid_ID"] = df["Grid_ID"].astype(int)
    
    # Baseline: 2013 (earliest panel year) for a fair longitudinal comparison
    baseline = df[df["year"] == 2013][["Grid_ID", "landcover", "spatial_bin"]].rename(columns={"landcover": "lc_base"})
    terminal = df[df["year"] == 2024][["Grid_ID", "landcover"]].rename(columns={"landcover": "lc_term"})
    
    merged = baseline.merge(terminal, on="Grid_ID", how="inner")
    
    if len(merged) == 0:
        print("CRITICAL: No baseline/terminal overlap found.")
        return
    
    # Map labels
    merged["lc_base"] = merged["lc_base"].map(LC_MAP).fillna("Other")
    merged["lc_term"] = merged["lc_term"].map(LC_MAP).fillna("Other")
    merged["transition"] = merged["lc_base"] + " -> " + merged["lc_term"]
    
    print("[landcover_analysis] Computing transition matrices per bin...")
    out_rows = []
    for bin_name in ["Core", "Inner", "Outer", "Regional"]:
        sub = merged[merged["spatial_bin"] == bin_name]
        total = len(sub)
        if total == 0: continue
        
        counts = sub["transition"].value_counts()
        for trans, count in counts.items():
            pct = count / total
            out_rows.append({
                "Bin": bin_name,
                "Transition": trans,
                "Count": count,
                "Pct": pct
            })
            
    res = pd.DataFrame(out_rows)
    if res.empty:
        print("Warning: No transitions found in specified bins.")
        return

    res.to_csv(OUT_PATH, index=False)
    print(f"[landcover_analysis] Saved transitions to {OUT_PATH}")
    
    # Print highlight for the Core (Built-up)
    if "Bin" in res.columns:
        core_build = res[(res["Bin"] == "Core") & (res["Transition"].str.contains("-> Built-up"))]
        if not core_build.empty:
            print("\n[landcover_analysis] Core Built-up Transitions:")
            print(core_build.to_string(index=False))
        else:
            print("\n[landcover_analysis] No built-up transitions identified in the Core (0-2km).")

if __name__ == "__main__":
    analyze_transitions()

"""
Demonstrative OSM Infrastructure Visualization (2020).
Queries geometries via Ohsome API and plots arterial network for study area.
"""
import requests
import geopandas as gpd
import matplotlib.pyplot as plt
import os
import json

# Paths
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
OUT_PATH = os.path.join(BASE_DIR, "results", "figures", "infra_2020_demonstration.png")

# OH_SOME API URL for geometries
# https://api.ohsome.org/v1/elements/geometry
GEOM_URL = "https://api.ohsome.org/v1/elements/geometry"

def visualize_2020_infra():
    print("[infra_viz] Querying 2020 arterial network for demo area (Addis-Adama corridor)...")
    
    # Bbox around Addis Ababa and Adama (major SEZ cluster)
    # [minLon, minLat, maxLon, maxLat]
    demo_bbox = "38.5,8.3,39.5,9.2"
    
    payload = {
        "bboxes": demo_bbox,
        "filter": "highway in (motorway, primary, secondary, tertiary) and type:way",
        "time": "2020-01-01",
        "properties": "tags"
    }

    try:
        response = requests.post(GEOM_URL, data=payload)
        if response.status_code == 200:
            data = response.json()
            if 'features' in data and len(data['features']) > 0:
                gdf = gpd.GeoDataFrame.from_features(data['features'], crs="EPSG:4326")
                print(f"  Successfully retrieved {len(gdf)} road segments for 2020.")
                
                # Plot
                plt.figure(figsize=(12, 10))
                os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
                
                # Differentiate by type if possible
                road_types = gdf['highway'].unique()
                colors = {'motorway': 'red', 'primary': 'orange', 'secondary': 'yellow', 'tertiary': 'green'}
                
                for r_type in road_types:
                    sub = gdf[gdf['highway'] == r_type]
                    sub.plot(ax=plt.gca(), color=colors.get(r_type, 'gray'), linewidth=1, label=r_type)
                
                plt.title("Ethiopia Highway Network Demonstration: 2020 (Addis-Adama Cluster)", fontsize=14, fontweight='bold')
                plt.xlabel("Longitude")
                plt.ylabel("Latitude")
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.6)
                
                # PERSIST TO ROOT TOO FOR CERTAINTY
                ROOT_SAVE = r"c:\Users\Lenovo\Desktop\AGU\SEZ\infra_2020.png"
                plt.savefig(ROOT_SAVE, dpi=300, bbox_inches='tight')
                plt.savefig(OUT_PATH, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"  Saved demonstration plot to {ROOT_SAVE}")
            else:
                print("  Warning: No features found for demo area.")
        else:
            print(f"  Error: API returned {response.status_code} - {response.text}")
            
    except Exception as e:
        print(f"  Exception during viz: {e}")

if __name__ == "__main__":
    visualize_2020_infra()

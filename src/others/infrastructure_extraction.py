import geopandas as gpd
import pandas as pd
import requests
import os
import json
import time

# --- CONFIGURATION ---
BASE_DIR = r"c:\Users\Lenovo\Desktop\AGU\SEZ"
GRID_PATH = os.path.join(BASE_DIR, "data", "admin", "Grid_10km_Clipped.shp")
ADMIN_PATH = os.path.join(BASE_DIR, "data", "admin", "eth_admbnda_adm3_csa_bofedb_2021.shp")
OUT_PATH = os.path.join(BASE_DIR, "road_density_grid_longitudinal.csv")

OHSOME_BATCH_URL = "https://api.ohsome.org/v1/elements/length/groupBy/boundary"

def get_historical_roads_grid(grid_gdf, batch_size=50):
    """Extracts road length using the Ohsome GroupBy Boundary endpoint."""
    all_results = []
    years = [str(y) for y in range(2013, 2025)]
    timestamps = [f"{y}-01-01" for y in years]
    filter_expr = "highway in (primary, secondary, tertiary)"
    
    chunks = [grid_gdf.iloc[i:i + batch_size] for i in range(0, len(grid_gdf), batch_size)]
    print(f"Starting extraction for {len(grid_gdf)} cells in {len(chunks)} batches...")

    for i, chunk in enumerate(chunks):
        features = []
        for idx, row in chunk.iterrows():
            grid_id = str(row['Grid_ID'])
            features.append({
                "type": "Feature",
                "geometry": row.geometry.__geo_interface__,
                "properties": {"id": grid_id}
            })
        
        payload = {
            "bpolys": json.dumps({"type": "FeatureCollection", "features": features}),
            "filter": filter_expr,
            "time": ",".join(timestamps)
        }
        
        try:
            response = requests.post(OHSOME_BATCH_URL, data=payload)
            if response.status_code == 200:
                data = response.json()
                for boundary_result in data.get('groupByResult', []):
                    grid_id = boundary_result.get('boundaryId')
                    # Match string ID back to chunk
                    match = chunk[chunk['Grid_ID'].astype(str) == str(grid_id)]
                    if match.empty: continue
                    original_row = match.iloc[0]
                    
                    for entry in boundary_result.get('result', []):
                        val = entry['value']
                        all_results.append({
                            "Grid_ID": grid_id,
                            "year": int(entry['timestamp'][:4]),
                            "road_length_m": val,
                            "area_km2": original_row['area_km2'],
                            "road_density": (val / 1000.0) / original_row['area_km2'] if original_row['area_km2'] > 0 else 0,
                            "SEZ_status": original_row.get('SEZ_status'),
                            "ADM3_EN": original_row.get('ADM3_EN')
                        })
                print(f"  Batch {i+1}/{len(chunks)} Success.")
            else:
                print(f"  Batch {i+1} Failed: {response.status_code}")
            
            time.sleep(1) # Rate limit protection
        except Exception as e:
            print(f"  Error in batch {i+1}: {e}")
            
    return pd.DataFrame(all_results)

def main():
    # 1. Load Data
    if not os.path.exists(GRID_PATH):
        print(f"ERROR: Could not find grid file at {GRID_PATH}")
        return

    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    admin = gpd.read_file(ADMIN_PATH).to_crs("EPSG:4326")

    # 2. Prepare IDs and SEZ status
    if 'SEZ_status' not in admin.columns:
        admin['SEZ_status'] = 0
    if 'Grid_ID' not in grid.columns:
        grid['Grid_ID'] = grid.index.astype(str)

    # 3. Centroid Join (Spatial Logic)
    grid_metric = grid.to_crs("EPSG:32637")
    grid_metric['area_km2'] = grid_metric.geometry.area / 1e6
    
    grid_centroids = grid_metric.copy()
    grid_centroids.geometry = grid_metric.geometry.centroid
    grid_centroids = grid_centroids.to_crs("EPSG:4326")

    # Join attributes from admin to centroids
    grid_admin = gpd.sjoin(grid_centroids, admin[['geometry', 'ADM3_EN', 'SEZ_status']], how="left", predicate="within")

    # Restore original 10km box geometries
    grid_admin.set_geometry(grid.geometry, inplace=True)

    # 4. Diagnostic Check
    matched_count = grid_admin['ADM3_EN'].notna().sum()
    print(f"Diagnostic: {matched_count} out of {len(grid_admin)} cells matched to districts.")
    
    # 5. Extraction
    # TIP: Use grid_admin.head(10) first to test!
    road_panel = get_historical_roads_grid(grid_admin)

    # 6. Save
    if not road_panel.empty:
        road_panel.to_csv(OUT_PATH, index=False)
        print(f"Process Complete. Data saved to {OUT_PATH}")
    else:
        print("No data was collected.")

if __name__ == "__main__":
    main()
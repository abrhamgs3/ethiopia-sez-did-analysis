import pandas as pd
import geopandas as gpd

# Paths
GRID_PATH = "data/admin/Grid_10km_Clipped.shp"
PANEL_PATH = "data/processed/eep_final_weighted.csv"
OUTPUT_PATH = "data/processed/eep_final_weighted_with_centroids.csv"

# Load grid shapefile
print("Loading grid shapefile...")
gdf = gpd.read_file(GRID_PATH)

# Compute centroids (if not already present)
gdf['centroid_lon'] = gdf.geometry.centroid.x
gdf['centroid_lat'] = gdf.geometry.centroid.y

# Load panel data
print("Loading panel data...")
df = pd.read_csv(PANEL_PATH, low_memory=False)

# Merge on Grid_ID (assumes unique Grid_ID in grid shapefile)
if 'Grid_ID' not in gdf.columns:
    raise ValueError("Grid_ID column not found in grid shapefile.")

centroids = gdf[['Grid_ID', 'centroid_lon', 'centroid_lat']]
df = df.merge(centroids, on='Grid_ID', how='left')

# Save output
print(f"Saving merged file to {OUTPUT_PATH} ...")
df.to_csv(OUTPUT_PATH, index=False)
print("Done. Centroid columns added.")

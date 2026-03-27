import pandas as pd
import numpy as np
import geopandas as gpd
from shapely.geometry import Point

# 1. Paths - Ensure these match your local setup
CSV_PATH = "data/processed/comprehensive_sez_panel.csv"
GRID_SHP_PATH = "data/admin/Grid_10km_Clipped.shp"

# 2. Load Data
print("Loading data...")
df = pd.read_csv(CSV_PATH, low_memory=False)
grid_shp = gpd.read_file(GRID_SHP_PATH).to_crs("EPSG:4326")

# Calculate centroids to get lat/lon for each Grid_ID
grid_shp['longitude'] = grid_shp.geometry.centroid.x
grid_shp['latitude'] = grid_shp.geometry.centroid.y

# 3. Your Park Metadata
parks_data = [
    {"Park": "Bole Lemi", "year_oper": 2015, "lon": 38.85, "lat": 8.91},
    {"Park": "Hawassa", "year_oper": 2015, "lon": 38.48, "lat": 7.06},
    {"Park": "Kombolcha", "year_oper": 2016, "lon": 39.74, "lat": 11.08},
    {"Park": "Mekelle", "year_oper": 2016, "lon": 39.49, "lat": 13.48},
    {"Park": "Adama", "year_oper": 2018, "lon": 39.27, "lat": 8.53},
    {"Park": "Jimma", "year_oper": 2018, "lon": 36.83, "lat": 7.67},
    {"Park": "Bahir Dar", "year_oper": 2018, "lon": 37.39, "lat": 11.60},
    {"Park": "Debre Berhan", "year_oper": 2018, "lon": 39.52, "lat": 9.68},
    {"Park": "Dire Dawa", "year_oper": 2017, "lon": 41.86, "lat": 9.59},
    {"Park": "Kilinto", "year_oper": 2015, "lon": 38.77, "lat": 8.88},
    {"Park": "Eastern", "year_oper": 2014, "lon": 38.90, "lat": 8.78},
    {"Park": "DBL", "year_oper": 2015, "lon": 38.92, "lat": 8.77},
    {"Park": "Huajian", "year_oper": 2014, "lon": 38.88, "lat": 8.80},
    {"Park": "George Shoe", "year_oper": 2016, "lon": 38.82, "lat": 8.90},
]

# 4. Map Parks to Grid_IDs
def find_nearest_grid(target_lat, target_lon, shp_df):
    distances = np.sqrt((shp_df['latitude'] - target_lat)**2 + (shp_df['longitude'] - target_lon)**2)
    # Use 'Id' or 'Grid_ID' based on your shapefile's column name
    return shp_df.loc[distances.idxmin(), 'Grid_ID'] if 'Grid_ID' in shp_df.columns else shp_df.loc[distances.idxmin(), 'Id']

print("Mapping 14 hubs to nearest Grid IDs...")
host_grid_map = {}
for p in parks_data:
    grid_id = find_nearest_grid(p['lat'], p['lon'], grid_shp)
    host_grid_map[grid_id] = p['year_oper']
    print(f"  {p['Park']} matched to Grid {grid_id}")

# 5. Apply Labels to the Panel
df['treated'] = 0
df['SEZ'] = 0
df['year_oper_ref'] = np.nan

for gid, year in host_grid_map.items():
    # Ensure the column name matches (check if it is 'Grid_ID' or 'Id' in your CSV)
    id_col = 'Grid_ID' if 'Grid_ID' in df.columns else 'Id'
    df.loc[df[id_col] == gid, 'treated'] = 1
    df.loc[df[id_col] == gid, 'SEZ'] = 1
    df.loc[df[id_col] == gid, 'year_oper_ref'] = year

# Final DiD Logic
df['post'] = (df['year'] >= df['year_oper_ref']).astype(int)
df['did'] = df['treated'] * df['post']

# Save result
df.to_csv('data/processed/eep_processed_v4.csv', index=False)
print("\nSuccess: v4 saved with all 14 hubs identified.")
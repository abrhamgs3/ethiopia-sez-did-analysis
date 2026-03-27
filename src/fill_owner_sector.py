
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import numpy as np

# Define parks_data
parks_data = [
    {"Park": "Bole Lemi", "Region": "Addis Ababa", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2015, "lon": 38.85, "lat": 8.91},
    {"Park": "Hawassa", "Region": "Sidama", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2015, "lon": 38.48, "lat": 7.06},
    {"Park": "Kombolcha", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2016, "lon": 39.74, "lat": 11.08},
    {"Park": "Mekelle", "Region": "Tigray", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2016, "lon": 39.49, "lat": 13.48},
    {"Park": "Adama", "Region": "Oromia", "Owner": "Public", "Sector": "Textile/Machinery", "year_oper": 2018, "lon": 39.27, "lat": 8.53},
    {"Park": "Jimma", "Region": "Oromia", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 36.83, "lat": 7.67},
    {"Park": "Bahir Dar", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 37.39, "lat": 11.60},
    {"Park": "Debre Berhan", "Region": "Amhara", "Owner": "Public", "Sector": "Textile/Apparel", "year_oper": 2018, "lon": 39.52, "lat": 9.68},
    {"Park": "Dire Dawa", "Region": "Dire Dawa", "Owner": "Public", "Sector": "Mixed", "year_oper": 2017, "lon": 41.86, "lat": 9.59},
    {"Park": "Kilinto", "Region": "Addis Ababa", "Owner": "Public", "Sector": "Pharmaceutical", "year_oper": 2015, "lon": 38.77, "lat": 8.88},
    {"Park": "Eastern", "Region": "Oromia", "Owner": "Private", "Sector": "Mixed/Building", "year_oper": 2014, "lon": 38.90, "lat": 8.78},
    {"Park": "DBL", "Region": "Oromia", "Owner": "Private", "Sector": "Apparel", "year_oper": 2015, "lon": 38.92, "lat": 8.77},
    {"Park": "Huajian", "Region": "Oromia", "Owner": "Private", "Sector": "Footwear", "year_oper": 2014, "lon": 38.88, "lat": 8.80},
    {"Park": "George Shoe", "Region": "Addis Ababa", "Owner": "Private", "Sector": "Leather", "year_oper": 2016, "lon": 38.82, "lat": 8.90},
]

# Read the input file
input_path = "data/processed/eep_final_weighted_with_centroids.csv"
df = pd.read_csv(input_path, low_memory=False)

# Check for centroid columns
if 'centroid_lat' not in df.columns or 'centroid_lon' not in df.columns:
    raise ValueError("centroid_lat and centroid_lon columns required in input file for spatial merge.")

# Create GeoDataFrame for grids
points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df['centroid_lon'], df['centroid_lat']), crs="EPSG:32637")

# Create GeoDataFrame for parks (convert to same CRS)
parks_df = pd.DataFrame(parks_data)
parks_gdf = gpd.GeoDataFrame(parks_df, geometry=gpd.points_from_xy(parks_df['lon'], parks_df['lat']), crs="EPSG:4326")
parks_gdf = parks_gdf.to_crs(points.crs)

# Only assign Owner/Sector to treated grids (SEZ_status==1)
treated_idx = points['SEZ_status'] == 1
treated_gdf = points[treated_idx].copy().reset_index()

# Find nearest park for each treated grid
def get_nearest_park_idx(row):
    distances = parks_gdf.distance(row.geometry)
    return distances.idxmin()

treated_gdf['nearest_park_idx'] = treated_gdf.apply(get_nearest_park_idx, axis=1)
treated_gdf['Owner'] = treated_gdf['nearest_park_idx'].apply(lambda i: parks_gdf.loc[i, 'Owner'])
treated_gdf['Sector'] = treated_gdf['nearest_park_idx'].apply(lambda i: parks_gdf.loc[i, 'Sector'])

# Fill Owner/Sector in main df

# Ensure columns exist and are of type object (string)
df['Owner'] = df['Owner'].astype('object') if 'Owner' in df.columns else ''
df['Sector'] = df['Sector'].astype('object') if 'Sector' in df.columns else ''
df['Owner'] = ''
df['Sector'] = ''
df.loc[treated_gdf['index'], 'Owner'] = treated_gdf['Owner'].values
df.loc[treated_gdf['index'], 'Sector'] = treated_gdf['Sector'].values

# Save output
output_path = "data/processed/eep_final_weighted_with_centroids_filled.csv"
df.to_csv(output_path, index=False)
print(f"Filled Owner/Sector columns saved to {output_path}")

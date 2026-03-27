import geopandas as gpd
import matplotlib.pyplot as plt

# Load AidData GeoPackage (update the path and layer name if needed)
aiddata_path = r"data/raw/all_combined_global.gpkg/all_combined_global.gpkg"
# List layers if unsure: layers = fiona.listlayers(aiddata_path)
layer_name = None  # Set to the correct layer name if needed, else None for default
gdf = gpd.read_file(aiddata_path, layer=layer_name)

# Check for the correct country column
country_col = None
for col in gdf.columns:
	if col.lower() in ['recipient', 'country', 'recipient_country', 'adm0_name']:
		country_col = col
		break
if country_col is None:
	print("Available columns:", list(gdf.columns))
	raise KeyError("Could not find a country/recipient column. Please check the column names above.")

# Filter for Ethiopia
ethiopia_gdf = gdf[gdf[country_col] == 'Ethiopia']

# Drop rows without geometry
ethiopia_gdf = ethiopia_gdf[ethiopia_gdf.geometry.notnull()]

# Load Ethiopia boundary shapefile (update path as needed)
ethiopia_shp = "data/admin/eth_admbnda_adm0_csa_bofedb_itos_2021.shp"
ethiopia_boundary = gpd.read_file(ethiopia_shp)

# Plot
fig, ax = plt.subplots(figsize=(8, 8))
ethiopia_boundary.plot(ax=ax, color='white', edgecolor='black')
ethiopia_gdf.plot(ax=ax, color='red', markersize=10, alpha=0.7)
plt.title("Chinese Development Finance Projects in Ethiopia (AidData)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.show()

import fiona

aiddata_path = r"data/raw/all_combined_global.gpkg/all_combined_global.gpkg"
print("Layers in the GeoPackage:")
print(fiona.listlayers(aiddata_path))

# Try reading the first layer and print columns
import geopandas as gpd
layer_name = fiona.listlayers(aiddata_path)[0]
gdf = gpd.read_file(aiddata_path, layer=layer_name)
print("Columns in the first layer:")
print(gdf.columns)
print(gdf.head())
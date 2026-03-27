import geopandas as gpd

# Path to your shapefile (use the .shp file)
shapefile_path = r"C:\Users\Lenovo\Desktop\AGU\SEZ\data\admin\eth_admbnda_adm3_csa_bofedb_2021.shp"

# Read the shapefile
gdf = gpd.read_file(shapefile_path)

# Display the first few rows
print(gdf.head())

import geopandas as gpd
import matplotlib.pyplot as plt

# Path to your shapefile
#shapefile_path = "data/shapefiles/eth_admbnda_adm1_csa_bofedb_2021.shp"

# Read the shapefile
gdf = gpd.read_file(shapefile_path)

# Plot the shapefile
gdf.plot(edgecolor='black', figsize=(10, 8))
plt.title("Ethiopia Administrative Boundaries (ADM1)")
plt.show()

# Show all column names
print(gdf.columns)

# Replace 'NAME' with the actual column for names (e.g., 'ADM1_EN', 'ADM2_EN', etc.)
print(gdf[gdf['ADM3_EN'] == 'Unknown'])
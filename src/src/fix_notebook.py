import json
import os
from pathlib import Path

# Paths
NB_PATH = r"c:\Users\Lenovo\Desktop\AGU\SEZ\src\admin.ipynb"

def fix_notebook():
    if not os.path.exists(NB_PATH):
        print(f"Error: {NB_PATH} not found.")
        return

    with open(NB_PATH, 'r', encoding='utf-8') as f:
        nb = json.load(f)

    # 1. Update Cell 1 (Imports and Path Discovery)
    cell1_source = [
        "import geopandas as gpd\n",
        "import os\n",
        "from pathlib import Path\n",
        "import matplotlib.pyplot as plt\n",
        "from shapely.geometry import Point\n",
        "\n",
        "# DYNAMIC PATH DISCOVERY\n",
        "notebook_dir = Path(os.getcwd())\n",
        "project_root = notebook_dir.parent if (notebook_dir.parent / 'data').exists() else notebook_dir\n",
        "\n",
        "admin_shp = project_root / 'data' / 'admin' / 'eth_admbnda_adm3_csa_bofedb_2021.shp'\n",
        "grid_shp = project_root / 'data' / 'admin' / 'Grid_10km_Clipped.shp'\n",
        "\n",
        "print(f'Project Root: {project_root}')\n",
        "print(f'Admin Path Exists: {admin_shp.exists()}')\n",
        "\n",
        "admin_gdf = gpd.read_file(admin_shp)\n",
        "print(f'Admin CRS: {admin_gdf.crs}')\n",
        "admin_gdf.head()"
    ]
    nb['cells'][0]['source'] = cell1_source
    nb['cells'][0]['outputs'] = []

    # 2. Update Cell 2 (Grid Data & SEZ Metadata)
    cell2_source = [
        "grid_gdf = gpd.read_file(grid_shp)\n",
        "\n",
        "parks_data = [\n",
        "    {'Park': 'Bole Lemi', 'year_oper': 2015, 'lon': 38.85, 'lat': 8.91},\n",
        "    {'Park': 'Hawassa', 'year_oper': 2015, 'lon': 38.48, 'lat': 7.06},\n",
        "    {'Park': 'Kombolcha', 'year_oper': 2016, 'lon': 39.74, 'lat': 11.08},\n",
        "    {'Park': 'Mekelle', 'year_oper': 2016, 'lon': 39.49, 'lat': 13.48},\n",
        "    {'Park': 'Adama', 'year_oper': 2018, 'lon': 39.27, 'lat': 8.53},\n",
        "    {'Park': 'Jimma', 'year_oper': 2018, 'lon': 36.83, 'lat': 7.67},\n",
        "    {'Park': 'Bahir Dar', 'year_oper': 2018, 'lon': 37.39, 'lat': 11.60},\n",
        "    {'Park': 'Debre Berhan', 'year_oper': 2018, 'lon': 39.52, 'lat': 9.68},\n",
        "    {'Park': 'Dire Dawa', 'year_oper': 2017, 'lon': 41.86, 'lat': 9.59},\n",
        "    {'Park': 'Kilinto', 'year_oper': 2015, 'lon': 38.77, 'lat': 8.88},\n",
        "    {'Park': 'Eastern', 'year_oper': 2014, 'lon': 38.90, 'lat': 8.78},\n",
        "    {'Park': 'DBL', 'year_oper': 2015, 'lon': 38.92, 'lat': 8.77},\n",
        "    {'Park': 'Huajian', 'year_oper': 2014, 'lon': 38.88, 'lat': 8.80},\n",
        "    {'Park': 'George Shoe', 'year_oper': 2016, 'lon': 38.82, 'lat': 8.90}\n",
        "]\n",
        "\n",
        "parks_gdf = gpd.GeoDataFrame(\n",
        "    parks_data, \n",
        "    geometry=[Point(p['lon'], p['lat']) for p in parks_data], \n",
        "    crs='EPSG:4326'\n",
        ")\n",
        "\n",
        "print(f'Loaded {len(parks_gdf)} SEZ centroids.')\n",
        "grid_gdf.head()"
    ]
    nb['cells'][1]['source'] = cell2_source
    nb['cells'][1]['outputs'] = []

    # 3. Add Visualization Cell
    viz_source = [
        "# Overlay Visualization\n"
        "fig, ax = plt.subplots(figsize=(12, 10))\n",
        "admin_gdf.to_crs('EPSG:4326').plot(ax=ax, color='white', edgecolor='darkgrey', alpha=0.8)\n",
        "parks_gdf.plot(ax=ax, color='red', markersize=60, marker='*', label='SEZ Hubs', zorder=5)\n",
        "plt.title('Ethiopia Administrative Context: 14 SEZ Hubs', fontsize=15)\n",
        "plt.legend()\n",
        "plt.grid(True, linestyle='--', alpha=0.3)\n",
        "plt.show()"
    ]
    
    # Update Kernel Metadata
    nb['metadata']['kernelspec'] = {
        "display_name": "SEZ (.venv)",
        "language": "python",
        "name": "sez_env"
    }

    # Keep only the fixed 3 cells
    nb['cells'] = nb['cells'][:3]

    with open(NB_PATH, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print("Update complete (Synced Kernelspec).")

if __name__ == '__main__':
    fix_notebook()

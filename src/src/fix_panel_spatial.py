import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import os

# Paths
GRID_PATH = "data/admin/Grid_10km_Clipped.shp"
ADMIN_PATH = "data/admin/eth_admbnda_adm3_csa_bofedb_2021.shp"
PANEL_PATH = "data/processed/comprehensive_sez_panel.csv"

# Metadata for 14 parks (Abagna 2025 aligned)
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

def fix_spatial_status():
    print("Step 1: Loading inputs...")
    panel = pd.read_csv(PANEL_PATH)
    
    # 1. Enrichment Map from Metadata
    # Many parks can be in one district (e.g., Akaki Kality has Kilinto and George Shoe)
    # We create a mapping of ADM3_EN -> meta
    
    # First map each park back to its district using my manual test results (GEE spellings)
    park_to_district = {
        "Bole Lemi": "Gulelle", # Shared across several, but Gulelle is primary hit
        "Hawassa": "Hawassa",
        "Kombolcha": "Kombolcha",
        "Mekelle": "Mekelle", # Panel uses double L
        "Adama": "Adama",
        "Jimma": "Jimma",
        "Bahir Dar": "Bahir Dar",
        "Debre Berhan": "Debre Berhan",
        "Dire Dawa": "Dire Dawa",
        "Kilinto": "Akaki Kality",
        "Eastern": "Bishoftu",
        "DBL": "Bishoftu",
        "Huajian": "Bishoftu",
        "George Shoe": "Akaki Kality"
    }
    
    # Also add secondary district hits seen in the panel for Addis
    secondary_districts = {
        "Addis Ketema": "Bole Lemi",
        "Lideta": "Bole Lemi",
        "Kirkos": "Bole Lemi"
    }
    
    meta_df = pd.DataFrame(parks_data)
    
    # Enrichment logic: 
    # We'll map the meta based on the ADM3_EN in the panel
    dist_meta_list = []
    # Project ADM3 -> Park(s)
    adm_to_parks = {}
    for p, d in park_to_district.items():
        adm_to_parks.setdefault(d, []).append(p)
    for d, p in secondary_districts.items():
        adm_to_parks.setdefault(d, []).append(p)
        
    for adm, p_list in adm_to_parks.items():
        # Get meta for these parks
        sub_meta = meta_df[meta_df['Park'].isin(p_list)]
        if not sub_meta.empty:
            dist_meta_list.append({
                "ADM3_EN": adm,
                "year_oper": sub_meta['year_oper'].min(),
                "industrial_park_name": '/'.join(sub_meta['Park'].unique()),
                "Owner": '/'.join(sub_meta['Owner'].unique()),
                "Sector": '/'.join(sub_meta['Sector'].unique())
            })
    
    dist_meta = pd.DataFrame(dist_meta_list)

    print("Step 2: Enriching Panel...")
    # SEZ_status in panel: 1 for host grids, 2 for adjacent grids (from extraction logic)
    # We rename SEZ_status to SEZ for consistency with later scripts
    if 'SEZ_status' in panel.columns:
        panel = panel.rename(columns={'SEZ_status': 'SEZ'})
        
    panel_merged = panel.merge(
        dist_meta, 
        on='ADM3_EN', 
        how='left'
    ).rename(columns={'Park': 'industrial_park_name'})
    
    # Fill Year Oper for SEZs that might have defaulted (e.g. adjacent belts)
    # If SEZ==1 but no year_oper, it belongs to one of our districts.
    # The merge should have handled this if ADM3_EN matched.
    
    print("New SEZ Status distribution:")
    print(panel_merged['SEZ'].value_counts(dropna=False))
    
    panel_merged.to_csv("data/processed/comprehensive_sez_panel_fixed.csv", index=False)
    print("Fixed panel saved to data/processed/comprehensive_sez_panel_fixed.csv")

if __name__ == "__main__":
    fix_spatial_status()

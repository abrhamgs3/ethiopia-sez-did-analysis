import ee
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

# 1. Initialize Earth Engine with your specific project
try:
    ee.Initialize(project='ee-abrhamgs33')
except Exception:
    ee.Authenticate()
    ee.Initialize(project='ee-abrhamgs33')

# 2. Paths and Metadata
GRID_PATH = "data/admin/Grid_10km_Clipped.shp"
ADMIN_PATH = "data/admin/eth_admbnda_adm3_csa_bofedb_2021.shp" 
OUTPUT_PATH = "data/processed/comprehensive_sez_panel.csv"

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

def preprocess_spatial_logic():
    print("Step 1: Loading Shapefiles and building Spatial Logic...")
    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    admin = gpd.read_file(ADMIN_PATH).to_crs("EPSG:4326")
    
    # Create Points for Parks
    parks_gdf = gpd.GeoDataFrame(
        parks_data, 
        geometry=[Point(p['lon'], p['lat']) for p in parks_data], 
        crs="EPSG:4326"
    )

    # A. Identify Host Districts (SEZ=1)
    # Join parks to admin to find which Woredas contain an SEZ
    host_districts = gpd.sjoin(admin, parks_gdf, how="inner", predicate="contains")
    host_ids = host_districts['ADM3_EN'].unique() # Adjust ID column name based on your shp
    
    admin['SEZ_status'] = 0
    admin.loc[admin['ADM3_EN'].isin(host_ids), 'SEZ_status'] = 1

    # B. Identify Adjacent Districts (SEZ=2) - "First-Level Commuting"
    # Find districts that touch the boundary of a host district
    hosts_geom = admin[admin['SEZ_status'] == 1].unary_union
    adjacent = admin[admin.geometry.touches(hosts_geom)]
    admin.loc[(admin['SEZ_status'] == 0) & (admin['ADM3_EN'].isin(adjacent['ADM3_EN'])), 'SEZ_status'] = 2

    # C. Map District Status to Grids
    # This ensures every 10km grid cell knows if it is Host, Adjacent, or Control
    grid_with_status = gpd.sjoin(grid, admin[['geometry', 'ADM3_EN', 'SEZ_status']], how="left", predicate="within")
    
    return grid_with_status

def extract_ee_data(grid_with_status):
    print("Step 2: Starting Google Earth Engine Extraction (2013-2024)...")
    
    # Convert GeoDataFrame to EE FeatureCollection
    grid_ee = ee.FeatureCollection(ee.List(grid_with_status.__geo_interface__['features']))
    
    # Static Layers (Elevation)
    elevation = ee.Image('USGS/SRTMGL1_003').select('elevation').rename('elevation_m')
    
    # Define columns to extract (No roads)
    cols = ['NDVI', 'EVI', 'NTL', 'landcover', 'population', 'temp_c', 'precip_mm', 'elevation_m', 'SEZ_status', 'Grid_ID', 'year', 'ADM3_EN']

    all_data = []

    for year in range(2013, 2025):
        print(f"Processing Year: {year}")
        t1, t2 = f'{year}-01-01', f'{year}-12-31'

        # Environmental Indices (MODIS 250m)
        veg = ee.ImageCollection('MODIS/061/MOD13Q1').filterDate(t1, t2).median().multiply(0.0001).select(['NDVI', 'EVI'])
        
        # Economic (Nighttime Lights) - Robust Multi-stage Fallback
        def get_ntl_robust(start, end):
            # 1. Try VIIRS
            viirs = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterDate(start, end)
            if viirs.size().getInfo() > 0:
                return viirs.median().select('avg_rad').rename('NTL')
            # 2. Try DMSP-OLS
            dmsp = ee.ImageCollection('NOAA/DMSP-OLS/NIGHTTIME_LIGHTS').filterDate(start, end)
            if dmsp.size().getInfo() > 0:
                img = dmsp.median()
                bands = img.bandNames().getInfo()
                if 'stable_lights' in bands: return img.select('stable_lights').rename('NTL')
                if 'avg_vis' in bands: return img.select('avg_vis').rename('NTL')
            # 3. Last Resort: Use 2014 VIIRS as proxy for 2013
            return ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterDate('2014-01-01', '2014-12-31').median().select('avg_rad').rename('NTL')

        ntl = get_ntl_robust(t1, t2)
        
        # Land Cover (ESA WorldCover 10m)
        lc = ee.ImageCollection("ESA/WorldCover/v200").first().rename('landcover')
        
        # Population (WorldPop 100m)
        pop_col = ee.ImageCollection("WorldPop/GP/100m/pop").filterDate(t1, t2)
        pop = pop_col.mosaic().rename('population') if pop_col.size().getInfo() > 0 else ee.Image.constant(0).rename('population')

        # Climate (ERA5-Land)
        climate = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(t1, t2).median()
        temp = climate.select('temperature_2m').subtract(273.15).rename('temp_c')
        precip = climate.select('total_precipitation_sum').multiply(1000).rename('precip_mm')

        # Combined Multiband Image
        combined = veg.addBands([ntl, lc, pop, temp, precip, elevation])

        # Local chunking of the GeoDataFrame to avoid sending a massive FC to the server at once
        chunk_size = 5000
        
        # Clean the grid data for reliable GEE transfer
        grid_data = grid_with_status.copy()
        grid_data['ADM3_EN'] = grid_data['ADM3_EN'].fillna('Unknown')
        grid_data['SEZ_status'] = grid_data['SEZ_status'].fillna(0).astype(int)
        if 'index_right' in grid_data.columns:
            grid_data = grid_data.drop(columns=['index_right'])
        
        # Ensure ID column is named correctly for extraction
        if 'Id' in grid_data.columns and 'Grid_ID' not in grid_data.columns:
            grid_data['Grid_ID'] = grid_data['Id']
        
        # Select available columns (Must include Grid_ID for joining)
        cols = ['NDVI', 'EVI', 'NTL', 'landcover', 'population', 'temp_c', 'precip_mm', 'elevation_m', 'SEZ_status', 'ADM3_EN', 'Grid_ID']
        
        year_chunks = []
        for i in range(0, grid_data.shape[0], chunk_size):
            end_idx = min(i + chunk_size, grid_data.shape[0])
            print(f"  Batch {i} to {end_idx}...")
            chunk_gdf = grid_data.iloc[i : end_idx]
            
            try:
                fc = ee.FeatureCollection(chunk_gdf.__geo_interface__['features'])
                reduced = combined.reduceRegions(
                    collection=fc,
                    reducer=ee.Reducer.mean(),
                    scale=500  # Optimized scale
                ).select(cols, None, False).getInfo()
                
                chunk_df = pd.DataFrame([f['properties'] for f in reduced['features']])
                year_chunks.append(chunk_df)
            except Exception as e:
                print(f"FAILED at Batch {i}: {e}")

        if year_chunks:
            year_df = pd.concat(year_chunks)
            year_df['year'] = year
            all_data.append(year_df)
            print(f"  Completed Year {year} ({len(year_df)} records)")
            
            # Intermediate Progress Save
            pd.concat(all_data).to_csv(OUTPUT_PATH, index=False)
            print(f"  Progress checkpointed to {OUTPUT_PATH}")
        else:
            print(f"  CRITICAL: No data collected for Year {year}")

    # Final Merge
    full_panel = pd.concat(all_data)
    full_panel.to_csv(OUTPUT_PATH, index=False)
    print(f"Successfully saved comprehensive panel to {OUTPUT_PATH}")

if __name__ == "__main__":
    processed_grid = preprocess_spatial_logic()
    extract_ee_data(processed_grid)
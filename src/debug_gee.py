import ee
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

ee.Initialize(project='ee-abrhamgs33')

def debug_2013():
    year = 2013
    t1, t2 = f'{year}-01-01', f'{year}-12-31'
    
    # Static
    elevation = ee.Image('CGIAR/SRTM/f90_08').select('elevation').rename('elevation_m')
    roads = ee.FeatureCollection('projects/google/grip4/Ethiopia')
    roads_mask = ee.Image().paint(roads, 1)
    road_dist = roads_mask.fastDistanceTransform().multiply(ee.Image.pixelArea().sqrt()).rename('dist_to_road')
    
    # Components
    veg = ee.ImageCollection('MODIS/061/MOD13Q1').filterDate(t1, t2).median().multiply(0.0001).select(['NDVI', 'EVI'])
    print(f"Veg bands: {veg.bandNames().getInfo()}")
    
    ntl_col = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').filterDate(t1, t2)
    print(f"VIIRS 2013 size: {ntl_col.size().getInfo()}")
    
    dmsp = ee.ImageCollection('NOAA/DMSP-OLS/NIGHTTIME_LIGHTS').filterDate(t1, t2).median()
    try:
        print(f"DMSP bands: {dmsp.bandNames().getInfo()}")
        ntl = dmsp.select('stable_lights').rename('NTL')
    except Exception as e:
        print(f"DMSP failed: {e}")
        ntl = ee.Image.constant(0).rename('NTL')
        
    lc = ee.ImageCollection("ESA/WorldCover/v200").first().rename('landcover')
    pop_col = ee.ImageCollection("WorldPop/GP/100m/pop").filterDate(t1, t2)
    pop = pop_col.mosaic().rename('population') if pop_col.size().getInfo() > 0 else ee.Image.constant(0).rename('population')
    
    climate = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(t1, t2).median()
    print(f"Climate bands: {climate.bandNames().getInfo()}")
    temp = climate.select('temperature_2m').subtract(273.15).rename('temp_c')
    precip = climate.select('total_precipitation').multiply(1000).rename('precip_mm')

    combined = veg.addBands([ntl, lc, pop, temp, precip, elevation, road_dist])
    print(f"Combined bands: {combined.bandNames().getInfo()}")
    
    # Test reduction for ONE feature
    test_pt = ee.Geometry.Point([38.8, 8.8]).buffer(100)
    res = combined.reduceRegion(reducer=ee.Reducer.mean(), geometry=test_pt, scale=250).getInfo()
    print(f"Test Reduction: {res}")

if __name__ == "__main__":
    debug_2013()

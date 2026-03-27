# ============================================================
# SEZ RING-BASED EXTRACTION + MATCHED/IPW/AIPW ESTIMATION
# ============================================================
# What this script does:
# 1. Build park-centered distance rings from point locations
# 2. Extract annual remote sensing and covariate data by grid cell
# 3. Collapse to park x ring x year
# 4. Estimate ring-specific effects using:
#    - baseline not-yet-treated DiD
#    - matched DiD
#    - IPW DiD
#    - AIPW / doubly robust DiD
#
# Main improvements over your old workflow:
# - treatment measured by distance rings, not host district
# - annual landcover shares from MODIS MCD12Q1
# - matched / weighted estimators built on pre-trends
# ============================================================

#RUN_EXTRACTION = True
#RUN_ESTIMATION = False

import os
import warnings
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------
# OPTIONAL: Earth Engine
# ------------------------------------------------------------
USE_GEE = True
try:
    import ee
except Exception:
    USE_GEE = False

# ============================================================
# USER CONFIG
# ============================================================

# ---------- Paths ----------
GRID_PATH = "data/admin/Grid_10km_Clipped.shp"
ADMIN_PATH = "data/admin/eth_admbnda_adm3_csa_bofedb_2021.shp"

RING_GRID_PATH = "data/processed/sez_ring_grid.geojson"
GRID_YEAR_PANEL_PATH = "data/processed/sez_ring_grid_year_panel.csv"
#PARK_YEAR_RING_PANEL_PATH = "data/processed/sez_park_year_ring_panel.csv"
GRID_YEAR_PANEL_PATH = "data/processed/sez_ring_grid_year_panel.csv"

RESULTS_DIR = "results_ring_estimators"
os.makedirs("data/processed", exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------- Earth Engine ----------
EE_PROJECT = "ee-abrhamgs33"

# ---------- Analysis settings ----------
RUN_EXTRACTION = False   # set True to rebuild extraction from GEE
RUN_ESTIMATION = True    # set True to run matched/IPW/AIPW

OUTCOMES = ["NDVI", "EVI"]
RINGS_TO_ESTIMATE = ["0_3km", "3_5km", "5_10km", "10_20km"]

PRE_PERIODS = [-3, -2]               # changes relative to t=-1
POST_PERIODS = [0, 1, 2, 3, 4, 5]
EVENT_WINDOW = PRE_PERIODS + POST_PERIODS

N_MATCHES = 3
USE_EXACT_REGION_MATCH = False
PS_MIN = 0.02
PS_MAX = 0.98

# ---------- Park metadata ----------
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

RINGS_KM = [
    (0, 3, "0_3km"),
    (3, 5, "3_5km"),
    (5, 10, "5_10km"),
    (10, 20, "10_20km"),
]

# Controls used in matching / weighting
CONTROL_COLS = [
    "NTL",
    "population",
    "temp_c",
    "precip_mm",
    "elevation_m",
    "urban_share",
    "cropland_share",
    "forest_share",
    "shrub_share",
    "grass_share",
    "water_share",
    "barren_share"
]

# ============================================================
# GENERAL HELPERS
# ============================================================

def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    mask = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.sum(x[mask] * w[mask]) / np.sum(w[mask]))


def standard_error_of_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) <= 1:
        return np.nan
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


def safe_slope(y_vals: np.ndarray) -> float:
    y_vals = np.asarray(y_vals, dtype=float)
    if np.any(~np.isfinite(y_vals)) or len(y_vals) < 2:
        return np.nan
    t = np.arange(len(y_vals), dtype=float)
    t_mean = t.mean()
    y_mean = y_vals.mean()
    denom = np.sum((t - t_mean) ** 2)
    if denom == 0:
        return np.nan
    return float(np.sum((t - t_mean) * (y_vals - y_mean)) / denom)


# ============================================================
# EARTH ENGINE HELPERS
# ============================================================

def initialize_ee():
    if not USE_GEE:
        raise ImportError("earthengine-api not installed.")
    try:
        ee.Initialize(project=EE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT)


def get_ntl_robust(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"

    viirs = ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG").filterDate(start, end)
    if viirs.size().getInfo() > 0:
        return viirs.median().select("avg_rad").rename("NTL")

    dmsp = ee.ImageCollection("NOAA/DMSP-OLS/NIGHTTIME_LIGHTS").filterDate(start, end)
    if dmsp.size().getInfo() > 0:
        img = dmsp.median()
        bands = img.bandNames().getInfo()
        if "stable_lights" in bands:
            return img.select("stable_lights").rename("NTL")
        if "avg_vis" in bands:
            return img.select("avg_vis").rename("NTL")

    # fallback
    return ee.Image.constant(0).rename("NTL")


def get_population(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    pop_col = ee.ImageCollection("WorldPop/GP/100m/pop").filterDate(start, end)
    if pop_col.size().getInfo() > 0:
        return pop_col.mosaic().rename("population")
    return ee.Image.constant(0).rename("population")


def get_climate(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    climate = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR").filterDate(start, end).median()
    temp = climate.select("temperature_2m").subtract(273.15).rename("temp_c")
    precip = climate.select("total_precipitation_sum").multiply(1000).rename("precip_mm")
    return temp.addBands(precip)


def get_vegetation(year: int):
    start = f"{year}-01-01"
    end = f"{year}-12-31"
    veg = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .filterDate(start, end)
        .median()
        .multiply(0.0001)
        .select(["NDVI", "EVI"])
    )
    return veg


def get_landcover_shares(year: int):
    """
    MODIS MCD12Q1 LC_Type1 annual land cover shares.
    IGBP LC_Type1 class mapping used:
      1-5  = forest types
      6-7  = shrublands
      8-10 = savannas / grasslands
      12   = croplands
      13   = urban and built-up
      0    = water
      16   = barren
    """
    lc = (
        ee.ImageCollection("MODIS/061/MCD12Q1")
        .filter(ee.Filter.calendarRange(year, year, "year"))
        .first()
        .select("LC_Type1")
        .rename("landcover")
    )

    forest = lc.remap([1, 2, 3, 4, 5], [1, 1, 1, 1, 1], 0).rename("forest_share")
    shrub = lc.remap([6, 7], [1, 1], 0).rename("shrub_share")
    grass = lc.remap([8, 9, 10], [1, 1, 1], 0).rename("grass_share")
    cropland = lc.eq(12).rename("cropland_share")
    urban = lc.eq(13).rename("urban_share")
    water = lc.eq(0).rename("water_share")
    barren = lc.eq(16).rename("barren_share")

    return forest.addBands([
        shrub, grass, cropland, urban, water, barren
    ])


# ============================================================
# 1. BUILD RING GRID
# ============================================================

def build_ring_grid() -> gpd.GeoDataFrame:
    print("Loading shapefiles...")
    grid = gpd.read_file(GRID_PATH).to_crs("EPSG:4326")
    admin = gpd.read_file(ADMIN_PATH).to_crs("EPSG:4326")

    if "Grid_ID" not in grid.columns:
        if "Id" in grid.columns:
            grid["Grid_ID"] = grid["Id"]
        else:
            grid["Grid_ID"] = np.arange(1, len(grid) + 1)

    grid_proj = grid.to_crs("EPSG:3857").copy()
    grid_proj["centroid"] = grid_proj.geometry.centroid

    parks_gdf = gpd.GeoDataFrame(
        parks_data,
        geometry=[Point(p["lon"], p["lat"]) for p in parks_data],
        crs="EPSG:4326"
    ).to_crs("EPSG:3857")

    rows = []

    for _, park in parks_gdf.iterrows():
        dists_km = grid_proj["centroid"].distance(park.geometry) / 1000.0

        for inner_km, outer_km, ring_label in RINGS_KM:
            mask = (dists_km > inner_km) & (dists_km <= outer_km)
            sub = grid.loc[mask.values].copy()
            if sub.empty:
                continue

            sub["Park"] = park["Park"]
            sub["Region"] = park["Region"]
            sub["Owner"] = park["Owner"]
            sub["Sector"] = park["Sector"]
            sub["year_oper"] = park["year_oper"]
            sub["park_lon"] = park["lon"]
            sub["park_lat"] = park["lat"]
            sub["ring"] = ring_label
            sub["ring_inner_km"] = inner_km
            sub["ring_outer_km"] = outer_km

            rows.append(sub)

    ring_grid = pd.concat(rows, ignore_index=True)
    ring_grid = gpd.GeoDataFrame(ring_grid, geometry="geometry", crs="EPSG:4326")

    # attach ADM3 if available
    if "ADM3_EN" in admin.columns:
        admin_small = admin[["ADM3_EN", "geometry"]].copy()
        ring_grid = gpd.sjoin(ring_grid, admin_small, how="left", predicate="within")
        if "index_right" in ring_grid.columns:
            ring_grid = ring_grid.drop(columns=["index_right"])
        ring_grid["ADM3_EN"] = ring_grid["ADM3_EN"].fillna("Unknown")
    else:
        ring_grid["ADM3_EN"] = "Unknown"

    ring_grid.to_file(RING_GRID_PATH, driver="GeoJSON")
    print(f"Saved ring grid to {RING_GRID_PATH}")
    print(f"Ring-grid rows: {len(ring_grid):,}")
    return ring_grid


# ============================================================
# 2. EXTRACT GRID-YEAR PANEL FROM GEE
# ============================================================

def extract_grid_year_panel(ring_grid: gpd.GeoDataFrame):
    initialize_ee()
    elevation = ee.Image("USGS/SRTMGL1_003").select("elevation").rename("elevation_m")

    all_years = []
    chunk_size = 4000

    ring_grid = ring_grid.copy()
    ring_grid["ADM3_EN"] = ring_grid["ADM3_EN"].fillna("Unknown")

    keep_cols = [
        "Grid_ID", "Park", "Region", "Owner", "Sector", "year_oper",
        "ring", "ring_inner_km", "ring_outer_km", "ADM3_EN",
        "NDVI", "EVI", "NTL", "population", "temp_c", "precip_mm",
        "elevation_m", "forest_share", "shrub_share", "grass_share",
        "cropland_share", "urban_share", "water_share", "barren_share", "year"
    ]

    for year in range(2013, 2025):
        print(f"\nProcessing year {year}...")

        veg = get_vegetation(year)
        ntl = get_ntl_robust(year)
        pop = get_population(year)
        climate = get_climate(year)
        lc_shares = get_landcover_shares(year)

        combined = veg.addBands([ntl, pop, climate, elevation, lc_shares])

        year_chunks = []

        for i in range(0, len(ring_grid), chunk_size):
            j = min(i + chunk_size, len(ring_grid))
            print(f"  Batch {i} to {j}...")

            chunk = ring_grid.iloc[i:j].copy()
            try:
                fc = ee.FeatureCollection(chunk.__geo_interface__["features"])
                reduced = combined.reduceRegions(
                    collection=fc,
                    reducer=ee.Reducer.mean(),
                    scale=500
                ).getInfo()

                batch_df = pd.DataFrame([f["properties"] for f in reduced["features"]])
                batch_df["year"] = year
                cols = [c for c in keep_cols if c in batch_df.columns]
                batch_df = batch_df[cols].copy()
                year_chunks.append(batch_df)

            except Exception as e:
                print(f"FAILED batch {i}-{j}: {e}")

        if year_chunks:
            year_df = pd.concat(year_chunks, ignore_index=True)
            all_years.append(year_df)

            temp = pd.concat(all_years, ignore_index=True)
            temp.to_csv(GRID_YEAR_PANEL_PATH, index=False)
            print(f"Checkpoint saved: {GRID_YEAR_PANEL_PATH}")

    if not all_years:
        raise RuntimeError("No yearly data extracted from GEE.")

    out = pd.concat(all_years, ignore_index=True)
    out.to_csv(GRID_YEAR_PANEL_PATH, index=False)
    print(f"\nSaved full grid-year panel to {GRID_YEAR_PANEL_PATH}")


# ============================================================
# 3. COLLAPSE TO PARK x RING x YEAR PANEL
# ============================================================

def collapse_to_park_year_ring():
    df = pd.read_csv(GRID_YEAR_PANEL_PATH)

    agg_cols = {
        "NDVI": "mean",
        "EVI": "mean",
        "NTL": "mean",
        "population": "mean",
        "temp_c": "mean",
        "precip_mm": "mean",
        "elevation_m": "mean",
        "forest_share": "mean",
        "shrub_share": "mean",
        "grass_share": "mean",
        "cropland_share": "mean",
        "urban_share": "mean",
        "water_share": "mean",
        "barren_share": "mean"
    }

    group_cols = [
        "Park", "Region", "Owner", "Sector", "year_oper",
        "ring", "ring_inner_km", "ring_outer_km", "year"
    ]

    panel = df.groupby(group_cols, dropna=False).agg(agg_cols).reset_index()
    panel["event_time"] = panel["year"] - panel["year_oper"]
    panel["treated"] = (panel["year"] >= panel["year_oper"]).astype(int)
    panel["unit_id"] = panel["Park"] + "__" + panel["ring"]

    panel.to_csv(GRID_YEAR_PANEL_PATH, index=False)
    print(f"Saved park-year-ring panel to {GRID_YEAR_PANEL_PATH}")


# ============================================================
# 4. ESTIMATION HELPERS
# ============================================================

def load_panel_for_ring(panel_path: str, ring_label: str, outcome: str) -> pd.DataFrame:
    df = pd.read_csv(panel_path)
    df["unit_id"] = df["Grid_ID"].astype(str) + "_" + df["ring"]
    
    needed = [
        "Park", "Region", "Owner", "Sector", "year_oper", "ring", "year", "unit_id",
        outcome
    ] + CONTROL_COLS

    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for estimation: {missing}")

    df = df[df["ring"] == ring_label].copy()
    df["cohort"] = pd.to_numeric(df["year_oper"], errors="coerce").fillna(0).astype(int)
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    df["unit_cohort"] = df.groupby("unit_id")["cohort"].transform("max")

    if "Region" in df.columns:
        df["unit_region"] = df.groupby("unit_id")["Region"].transform("first")
    else:
        df["unit_region"] = "Unknown"

    df = df.dropna(subset=[outcome])
    return df


def make_wide_tables(df: pd.DataFrame, cols: List[str]) -> Dict[str, pd.DataFrame]:
    wide = {}
    for col in cols:
        wide[col] = df.pivot(index="unit_id", columns="year", values=col).sort_index()
    return wide


def build_cohort_features(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    cohort_g: int,
    outcome: str,
    controls_must_be_never_treated: bool = True
) -> pd.DataFrame:
    pre_years = [cohort_g - 3, cohort_g - 2, cohort_g - 1]

    unit_info = (
        df[["unit_id", "unit_cohort", "unit_region"]]
        .drop_duplicates()
        .set_index("unit_id")
    )

    outcome_w = wide[outcome]
    rows = []

    for u in unit_info.index:
        unit_cohort = int(unit_info.loc[u, "unit_cohort"])
        treated_group = int(unit_cohort == cohort_g)

        if controls_must_be_never_treated:
            control_candidate = int(unit_cohort == 0)
        else:
            control_candidate = int((unit_cohort == 0) or (unit_cohort > cohort_g))

        if not (treated_group or control_candidate):
            continue

        if u not in outcome_w.index or not set(pre_years).issubset(outcome_w.columns):
            continue

        y_pre = outcome_w.loc[u, pre_years]
        if isinstance(y_pre, pd.DataFrame) or y_pre.isna().any():
            continue

        row = {
            "unit_id": u,
            "treated_group": treated_group,
            "unit_cohort": unit_cohort,
            "unit_region": unit_info.loc[u, "unit_region"],
            "pre_mean_outcome": float(y_pre.mean()),
            "pre_slope_outcome": float(safe_slope(y_pre.values)),
            "pre_sd_outcome": float(y_pre.std(ddof=0)),
        }

        good = True
        for c in CONTROL_COLS:
            w = wide[c]
            if u not in w.index or not set(pre_years).issubset(w.columns):
                good = False
                break
            c_pre = w.loc[u, pre_years]
            if isinstance(c_pre, pd.DataFrame) or c_pre.isna().any():
                good = False
                break
            row[f"pre_mean_{c}"] = float(c_pre.mean())
            row[f"pre_slope_{c}"] = float(safe_slope(c_pre.values))

        if good:
            rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 5. BASELINE DID
# ============================================================

def baseline_not_yet_did(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str) -> pd.DataFrame:
    outcome_w = wide[outcome]

    unit_info = (
        df[["unit_id", "unit_cohort"]]
        .drop_duplicates()
        .set_index("unit_id")
    )

    cohorts = sorted([g for g in unit_info["unit_cohort"].unique() if g > 0])
    rows = []

    for g in cohorts:
        treated_units = unit_info.index[unit_info["unit_cohort"] == g].tolist()
        t0 = g - 1
        if t0 not in outcome_w.columns:
            continue

        for k in EVENT_WINDOW:
            t1 = g + k
            if t1 == t0 or t1 not in outcome_w.columns:
                continue

            tr_units = outcome_w.index.intersection(treated_units)
            if len(tr_units) == 0:
                continue

            tr = outcome_w.loc[tr_units, [t0, t1]].dropna()
            if tr.empty:
                continue

            eligible_controls = unit_info.index[
                (unit_info["unit_cohort"] == 0) | (unit_info["unit_cohort"] > t1)
            ].tolist()

            ct_units = outcome_w.index.intersection(eligible_controls)
            if len(ct_units) == 0:
                continue

            ct = outcome_w.loc[ct_units, [t0, t1]].dropna()
            if ct.empty:
                continue

            d_tr = tr[t1] - tr[t0]
            d_ct = ct[t1] - ct[t0]
            att = float(d_tr.mean() - d_ct.mean())

            rows.append({
                "design": "baseline_not_yet_did",
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": att,
                "n_treated": int(len(d_tr)),
                "n_control": int(len(d_ct))
            })

    return pd.DataFrame(rows)


# ============================================================
# 6. MATCHED DID
# ============================================================

def nearest_neighbor_match(feat: pd.DataFrame, n_matches: int = 3, exact_region: bool = False) -> pd.DataFrame:
    treated = feat[feat["treated_group"] == 1].copy()
    control = feat[feat["treated_group"] == 0].copy()

    if treated.empty or control.empty:
        return pd.DataFrame()

    feature_cols = [c for c in feat.columns if c.startswith("pre_")]
    matches = []

    if exact_region:
        for region in treated["unit_region"].dropna().unique():
            tr_r = treated[treated["unit_region"] == region].copy()
            ct_r = control[control["unit_region"] == region].copy()
            if tr_r.empty or ct_r.empty:
                continue

            scaler = StandardScaler()
            Xc = scaler.fit_transform(ct_r[feature_cols])
            Xt = scaler.transform(tr_r[feature_cols])

            k = min(n_matches, len(ct_r))
            nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
            nn.fit(Xc)
            dist, idx = nn.kneighbors(Xt)

            for i, tu in enumerate(tr_r["unit_id"].values):
                for j in range(k):
                    matches.append({
                        "treated_unit": tu,
                        "control_unit": ct_r.iloc[idx[i, j]]["unit_id"],
                        "distance": float(dist[i, j])
                    })
    else:
        scaler = StandardScaler()
        Xc = scaler.fit_transform(control[feature_cols])
        Xt = scaler.transform(treated[feature_cols])

        k = min(n_matches, len(control))
        nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(Xc)
        dist, idx = nn.kneighbors(Xt)

        for i, tu in enumerate(treated["unit_id"].values):
            for j in range(k):
                matches.append({
                    "treated_unit": tu,
                    "control_unit": control.iloc[idx[i, j]]["unit_id"],
                    "distance": float(dist[i, j])
                })

    return pd.DataFrame(matches)


def matched_did_event_study(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str) -> pd.DataFrame:
    outcome_w = wide[outcome]
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])
    rows = []

    for g in cohorts:
        feat = build_cohort_features(
            df=df,
            wide=wide,
            cohort_g=g,
            outcome=outcome,
            controls_must_be_never_treated=True
        )
        if feat.empty:
            continue

        pairs = nearest_neighbor_match(feat, n_matches=N_MATCHES, exact_region=USE_EXACT_REGION_MATCH)
        if pairs.empty:
            continue

        t0 = g - 1
        if t0 not in outcome_w.columns:
            continue

        for k in EVENT_WINDOW:
            t1 = g + k
            if t1 == t0 or t1 not in outcome_w.columns:
                continue

            pair_effects = []

            for _, pr in pairs.iterrows():
                tu = pr["treated_unit"]
                cu = pr["control_unit"]

                if (tu not in outcome_w.index) or (cu not in outcome_w.index):
                    continue

                vals = outcome_w.loc[[tu, cu], [t0, t1]]
                if vals.isna().any().any():
                    continue

                d_t = float(vals.loc[tu, t1] - vals.loc[tu, t0])
                d_c = float(vals.loc[cu, t1] - vals.loc[cu, t0])
                pair_effects.append(d_t - d_c)

            if len(pair_effects) == 0:
                continue

            rows.append({
                "design": "matched_did",
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": float(np.mean(pair_effects)),
                "n_treated": int(feat["treated_group"].sum()),
                "n_control": int(len(pairs))
            })

    return pd.DataFrame(rows)


# ============================================================
# 7. IPW / AIPW
# ============================================================

def build_delta_sample_for_cohort(
    df: pd.DataFrame,
    wide: Dict[str, pd.DataFrame],
    outcome: str,
    cohort_g: int,
    event_time: int,
    controls_must_be_never_treated: bool = True
) -> pd.DataFrame:
    t0 = cohort_g - 1
    t1 = cohort_g + event_time

    if t1 == t0:
        return pd.DataFrame()

    outcome_w = wide[outcome]
    if (t0 not in outcome_w.columns) or (t1 not in outcome_w.columns):
        return pd.DataFrame()

    feat = build_cohort_features(
        df=df,
        wide=wide,
        cohort_g=cohort_g,
        outcome=outcome,
        controls_must_be_never_treated=controls_must_be_never_treated
    )
    if feat.empty:
        return pd.DataFrame()

    units = feat["unit_id"].tolist()
    obs = outcome_w.loc[outcome_w.index.intersection(units), [t0, t1]].dropna().copy()
    if obs.empty:
        return pd.DataFrame()

    obs["delta_y"] = obs[t1] - obs[t0]
    obs = obs[["delta_y"]].reset_index()

    sample = feat.merge(obs, on="unit_id", how="inner")
    return sample


def ipw_att(delta_y: np.ndarray, d: np.ndarray, ps: np.ndarray) -> float:
    ps = np.clip(ps, PS_MIN, PS_MAX)
    treated = d == 1
    control = d == 0

    if treated.sum() == 0 or control.sum() == 0:
        return np.nan

    mu1 = float(delta_y[treated].mean())
    w0 = ps[control] / (1.0 - ps[control])
    mu0 = weighted_mean(delta_y[control], w0)

    return float(mu1 - mu0)


def aipw_att(delta_y: np.ndarray, d: np.ndarray, ps: np.ndarray, m0: np.ndarray) -> float:
    ps = np.clip(ps, PS_MIN, PS_MAX)
    n1 = np.sum(d == 1)
    if n1 == 0:
        return np.nan

    term = d * (delta_y - m0) - (1 - d) * (ps / (1.0 - ps)) * (delta_y - m0)
    return float(np.sum(term) / n1)


def ipw_aipw_event_study(df: pd.DataFrame, wide: Dict[str, pd.DataFrame], outcome: str, design: str) -> pd.DataFrame:
    rows = []
    cohorts = sorted([g for g in df["unit_cohort"].drop_duplicates().tolist() if g > 0])

    for g in cohorts:
        for k in EVENT_WINDOW:
            sample = build_delta_sample_for_cohort(
                df=df,
                wide=wide,
                outcome=outcome,
                cohort_g=g,
                event_time=k,
                controls_must_be_never_treated=True
            )
            if sample.empty:
                continue

            d = sample["treated_group"].astype(int).values
            y = sample["delta_y"].astype(float).values

            feature_cols = [c for c in sample.columns if c.startswith("pre_")]
            X = sample[feature_cols].values

            if len(np.unique(d)) < 2:
                continue

            ps_model = LogisticRegression(max_iter=5000, solver="lbfgs")
            ps_model.fit(X, d)
            ps = ps_model.predict_proba(X)[:, 1]
            ps = np.clip(ps, PS_MIN, PS_MAX)

            if design == "ipw_did":
                att = ipw_att(y, d, ps)

            elif design == "aipw_did":
                ctrl = d == 0
                if ctrl.sum() < 5:
                    continue

                out_model = LinearRegression()
                out_model.fit(X[ctrl], y[ctrl])
                m0 = out_model.predict(X)
                att = aipw_att(y, d, ps, m0)

            else:
                raise ValueError("design must be 'ipw_did' or 'aipw_did'")

            rows.append({
                "design": design,
                "cohort": int(g),
                "event_time": int(k),
                "att_gt": float(att),
                "n_treated": int((d == 1).sum()),
                "n_control": int((d == 0).sum())
            })

    return pd.DataFrame(rows)


# ============================================================
# 8. AGGREGATION / DIAGNOSTICS / PLOTS
# ============================================================

def aggregate_event_study(gt_df: pd.DataFrame, design_name: str, outcome: str) -> pd.DataFrame:
    if gt_df.empty:
        return pd.DataFrame(columns=["design", "outcome", "event_time", "att", "se", "n_groups"])

    rows = []
    for k, sub in gt_df.groupby("event_time"):
        sub = sub.copy()
        sub["att_gt"] = pd.to_numeric(sub["att_gt"], errors="coerce")
        sub["n_treated"] = pd.to_numeric(sub["n_treated"], errors="coerce")
        sub = sub[np.isfinite(sub["att_gt"]) & np.isfinite(sub["n_treated"])]

        if sub.empty:
            continue

        x = sub["att_gt"].values.astype(float)
        w = sub["n_treated"].values.astype(float)

        att = np.average(x, weights=w) if np.sum(w) > 0 else np.nan
        se = standard_error_of_mean(x)

        rows.append({
            "design": design_name,
            "outcome": outcome,
            "event_time": int(k),
            "att": float(att),
            "se": float(se) if np.isfinite(se) else np.nan,
            "n_groups": int(sub["cohort"].nunique())
        })

    return pd.DataFrame(rows).sort_values("event_time")


def pooled_post_att(event_df: pd.DataFrame) -> Tuple[float, float]:
    post = event_df[event_df["event_time"].isin(POST_PERIODS)]["att"].values
    if len(post) == 0:
        return np.nan, np.nan
    return float(np.mean(post)), float(standard_error_of_mean(post))


def pretrend_test(event_df: pd.DataFrame) -> Tuple[float, float]:
    pre = event_df[event_df["event_time"].isin(PRE_PERIODS)]["att"].values
    pre = pre[np.isfinite(pre)]
    if len(pre) < 2:
        return np.nan, np.nan
    t_stat, p_val = stats.ttest_1samp(pre, 0.0)
    return float(t_stat), float(p_val)


def plot_event_studies(event_frames: List[pd.DataFrame], title: str, save_path: str):
    plt.figure(figsize=(10, 6))

    for ev in event_frames:
        if ev.empty:
            continue
        label = ev["design"].iloc[0]
        plt.plot(ev["event_time"], ev["att"], marker="o", label=label)

    plt.axhline(0, color="black", linestyle="--", linewidth=1)
    plt.axvline(-0.5, color="red", linestyle=":", linewidth=1)
    plt.title(title)
    plt.xlabel("Event time")
    plt.ylabel("ATT in changes from t=-1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ============================================================
# 9. RUN RING-SPECIFIC ESTIMATION
# ============================================================

def estimate_one_ring(panel_path: str, ring_label: str, outcome: str):
    print(f"\n================ {ring_label} | {outcome} ================\n")

    df = load_panel_for_ring(panel_path, ring_label, outcome)

    wide = make_wide_tables(df, [outcome] + CONTROL_COLS)

    gt_baseline = baseline_not_yet_did(df, wide, outcome)
    ev_baseline = aggregate_event_study(gt_baseline, "baseline_not_yet_did", outcome)

    gt_matched = matched_did_event_study(df, wide, outcome)
    ev_matched = aggregate_event_study(gt_matched, "matched_did", outcome)

    gt_ipw = ipw_aipw_event_study(df, wide, outcome, design="ipw_did")
    ev_ipw = aggregate_event_study(gt_ipw, "ipw_did", outcome)

    gt_aipw = ipw_aipw_event_study(df, wide, outcome, design="aipw_did")
    ev_aipw = aggregate_event_study(gt_aipw, "aipw_did", outcome)

    all_events = [ev_baseline, ev_matched, ev_ipw, ev_aipw]

    # save event study tables
    for ev in all_events:
        if not ev.empty:
            name = ev["design"].iloc[0]
            out_csv = os.path.join(RESULTS_DIR, f"{ring_label}_{name}_{outcome.lower()}_event_study.csv")
            ev.to_csv(out_csv, index=False)

    summary_rows = []
    for ev in all_events:
        if ev.empty:
            continue
        name = ev["design"].iloc[0]
        pooled_att, pooled_se = pooled_post_att(ev)
        pre_t, pre_p = pretrend_test(ev)

        summary_rows.append({
            "ring": ring_label,
            "design": name,
            "outcome": outcome,
            "pooled_post_att": pooled_att,
            "pooled_post_se": pooled_se,
            "pretrend_t": pre_t,
            "pretrend_p": pre_p
        })

    summary = pd.DataFrame(summary_rows).sort_values("design")
    summary_path = os.path.join(RESULTS_DIR, f"{ring_label}_{outcome.lower()}_summary.csv")
    summary.to_csv(summary_path, index=False)

    print(summary.to_string(index=False))

    for ev in all_events:
        if ev.empty:
            continue
        print(f"\n{ev['design'].iloc[0]} event study:")
        print(ev.to_string(index=False))

    plot_path = os.path.join(RESULTS_DIR, f"{ring_label}_{outcome.lower()}_compare_event_studies.png")
    plot_event_studies(
        all_events,
        title=f"{outcome} event study comparison | {ring_label}",
        save_path=plot_path
    )

    print(f"\nSaved summary to {summary_path}")
    print(f"Saved plot to {plot_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    if RUN_EXTRACTION:
        ring_grid = build_ring_grid()
        extract_grid_year_panel(ring_grid)
        collapse_to_park_year_ring()

    if RUN_ESTIMATION:
        if not os.path.exists(GRID_YEAR_PANEL_PATH):
            raise FileNotFoundError(
                f"{GRID_YEAR_PANEL_PATH} not found. "
                "Run extraction first or point GRID_YEAR_PANEL_PATH to an existing file."
            )

        for outcome in OUTCOMES:
            for ring in RINGS_TO_ESTIMATE:
                estimate_one_ring(GRID_YEAR_PANEL_PATH, ring, outcome)


if __name__ == "__main__":
    main()
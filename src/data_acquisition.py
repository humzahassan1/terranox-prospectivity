"""
data_acquisition.py — Download, load, and preprocess raw geoscience data
for uranium prospectivity mapping on the Colorado Plateau.

Handles:
  - MRDS uranium occurrence points (positive labels)
  - NURE stream sediment geochemistry (features)
  - Airborne radiometric grids: K, eU, eTh (features)
  - Aeromagnetic anomaly grid (features)
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Study Area ──────────────────────────────────────────────────────────
BOUNDS = {
    "west": -112.0,
    "east": -106.0,
    "south": 34.0,
    "north": 40.0,
}
STUDY_AREA_BOX = box(BOUNDS["west"], BOUNDS["south"], BOUNDS["east"], BOUNDS["north"])
CRS_WGS84 = "EPSG:4326"

# ── Paths ───────────────────────────────────────────────────────────────
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
#  1. MRDS Uranium Occurrences (Labels)
# ═══════════════════════════════════════════════════════════════════════

def load_mrds(filepath: str = None) -> gpd.GeoDataFrame:
    """
    Load MRDS uranium occurrence CSV and return a GeoDataFrame
    clipped to the Colorado Plateau study area.
    """
    if filepath is None:
        filepath = RAW_DIR / "mrds_uranium.csv"

    print(f"[MRDS] Loading from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)

    # MRDS uses various column names — handle common variants
    lat_col = _find_column(df, ["latitude", "lat", "y", "lat_dd"])
    lon_col = _find_column(df, ["longitude", "lon", "long", "x", "lon_dd"])

    if lat_col is None or lon_col is None:
        raise ValueError(
            f"Could not find lat/lon columns. Available: {list(df.columns)}"
        )

    # Drop rows with missing coordinates
    df = df.dropna(subset=[lat_col, lon_col])
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=[lat_col, lon_col])

    # Build GeoDataFrame
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=CRS_WGS84,
    )

    # Clip to study area
    gdf = gdf[gdf.geometry.within(STUDY_AREA_BOX)].copy()
    gdf = gdf.reset_index(drop=True)

    print(f"[MRDS] Loaded {len(gdf)} uranium occurrences in study area")
    return gdf


# ═══════════════════════════════════════════════════════════════════════
#  2. NURE Stream Sediment Geochemistry (Features)
# ═══════════════════════════════════════════════════════════════════════

# Elements we care about for uranium prospectivity
TARGET_ELEMENTS = ["U", "TH", "K", "CU", "ZN", "AS", "PB", "FE", "CE", "HF", "NA", "TI"]

def load_nure(filepath: str = None) -> gpd.GeoDataFrame:
    """
    Load NURE-HSSR stream sediment data and return a cleaned
    GeoDataFrame clipped to the study area.
    """
    if filepath is None:
        filepath = RAW_DIR / "nure_sediment.csv"

    print(f"[NURE] Loading from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)

    # Find coordinate columns
    lat_col = _find_column(df, ["latitude", "lat", "y", "lat_dd"])
    lon_col = _find_column(df, ["longitude", "lon", "long", "x", "lon_dd"])

    if lat_col is None or lon_col is None:
        raise ValueError(
            f"Could not find lat/lon columns. Available: {list(df.columns)}"
        )

    df = df.dropna(subset=[lat_col, lon_col])
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=[lat_col, lon_col])

    # Match element columns (case-insensitive)
    element_map = _match_element_columns(df, TARGET_ELEMENTS)
    print(f"[NURE] Matched element columns: {element_map}")

    # Convert element columns to numeric
    for elem, col in element_map.items():
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Build GeoDataFrame
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df[lon_col], df[lat_col]),
        crs=CRS_WGS84,
    )

    # Clip to study area
    gdf = gdf[gdf.geometry.within(STUDY_AREA_BOX)].copy()
    gdf = gdf.reset_index(drop=True)

    # Rename element columns to standardized names
    rename_map = {col: elem for elem, col in element_map.items()}
    gdf = gdf.rename(columns=rename_map)

    print(f"[NURE] Loaded {len(gdf)} sediment samples in study area")

    # Report coverage
    available = [e for e in TARGET_ELEMENTS if e in gdf.columns]
    missing = [e for e in TARGET_ELEMENTS if e not in gdf.columns]
    print(f"[NURE] Elements available: {available}")
    if missing:
        print(f"[NURE] Elements not found: {missing}")

    return gdf


# ═══════════════════════════════════════════════════════════════════════
#  3. Raster Data — Radiometric & Magnetic Grids
# ═══════════════════════════════════════════════════════════════════════

def load_raster(filepath: str, band: int = 1, clip: bool = True) -> tuple:
    """
    Load a GeoTIFF raster, optionally clip to the study area.

    Returns:
        (data, transform, crs, bounds) where data is a 2D numpy array
    """
    print(f"[Raster] Loading {filepath}...")

    with rasterio.open(filepath) as src:
        if clip:
            # Clip to study area
            study_geom = gpd.GeoDataFrame(
                geometry=[STUDY_AREA_BOX], crs=CRS_WGS84
            )
            # Reproject study area to raster CRS if needed
            if str(src.crs) != CRS_WGS84:
                study_geom = study_geom.to_crs(src.crs)

            out_image, out_transform = mask(
                src, study_geom.geometry, crop=True, nodata=np.nan
            )
            data = out_image[band - 1]  # shape: (height, width)
        else:
            data = src.read(band).astype(np.float32)
            out_transform = src.transform

        crs = src.crs
        bounds = rasterio.transform.array_bounds(
            data.shape[0], data.shape[1], out_transform
        )

    # Replace nodata with NaN
    data = np.where(data < -1e30, np.nan, data)
    data = np.where(data > 1e30, np.nan, data)

    print(f"[Raster] Shape: {data.shape}, range: [{np.nanmin(data):.3f}, {np.nanmax(data):.3f}]")
    return data, out_transform, crs, bounds


def find_raster_files(directory: str, pattern: str = "*.tif") -> list:
    """Find all GeoTIFF files in a directory."""
    path = Path(directory)
    files = list(path.glob(pattern)) + list(path.glob(pattern.upper()))
    return sorted(files)


def load_radiometric_grids(radiometric_dir: str = None) -> dict:
    """
    Load all three radiometric grids (K, eU, eTh).
    Tries to identify which file is which from filenames.

    Returns dict with keys 'K', 'eU', 'eTh', each containing
    (data, transform, crs, bounds).
    """
    if radiometric_dir is None:
        radiometric_dir = RAW_DIR / "radiometric"

    files = find_raster_files(radiometric_dir)
    if not files:
        raise FileNotFoundError(f"No .tif files found in {radiometric_dir}")

    print(f"[Radiometric] Found {len(files)} raster files: {[f.name for f in files]}")

    grids = {}
    for f in files:
        fname = f.stem.lower()
        if any(k in fname for k in ["_k", "potassium", "narad_k", "_k_"]):
            grids["K"] = load_raster(str(f))
        elif any(k in fname for k in ["_eu", "uranium", "narad_eu", "_eu_"]):
            grids["eU"] = load_raster(str(f))
        elif any(k in fname for k in ["_eth", "thorium", "narad_eth", "_eth_"]):
            grids["eTh"] = load_raster(str(f))

    # If auto-detection failed, try alphabetical assignment
    if len(grids) < len(files) and len(files) == 3:
        print("[Radiometric] Auto-detection incomplete — assigning alphabetically (eTh, eU, K)")
        labels = ["eTh", "eU", "K"]
        for label, f in zip(labels, files):
            if label not in grids:
                grids[label] = load_raster(str(f))

    print(f"[Radiometric] Loaded grids: {list(grids.keys())}")
    return grids


def load_magnetic_grid(filepath: str = None) -> tuple:
    """Load the aeromagnetic anomaly grid."""
    if filepath is None:
        # Try to find it
        mag_dir = RAW_DIR / "magnetic"
        files = find_raster_files(mag_dir)
        if files:
            filepath = str(files[0])
        else:
            raise FileNotFoundError(f"No .tif files found in {mag_dir}")

    return load_raster(filepath)


# ═══════════════════════════════════════════════════════════════════════
#  Utilities
# ═══════════════════════════════════════════════════════════════════════

def _find_column(df: pd.DataFrame, candidates: list) -> str | None:
    """Find the first matching column name (case-insensitive)."""
    cols_lower = {c.lower().strip(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in cols_lower:
            return cols_lower[candidate.lower()]
    return None


def _match_element_columns(df: pd.DataFrame, elements: list) -> dict:
    """
    Match element names to actual column names in the dataframe.
    Handles variations like 'U_PPM', 'u', 'URANIUM', 'U (ppm)', etc.
    """
    cols_lower = {c.lower().strip(): c for c in df.columns}
    matched = {}

    for elem in elements:
        elem_lower = elem.lower()
        # Try exact match first
        if elem_lower in cols_lower:
            matched[elem] = cols_lower[elem_lower]
            continue
        # Try with _ppm suffix
        if f"{elem_lower}_ppm" in cols_lower:
            matched[elem] = cols_lower[f"{elem_lower}_ppm"]
            continue
        # Try element name contains
        for col_lower, col_orig in cols_lower.items():
            if col_lower.startswith(elem_lower) and (
                len(col_lower) == len(elem_lower)
                or col_lower[len(elem_lower)] in ["_", " ", "("]
            ):
                matched[elem] = col_orig
                break

    return matched


def summarize_data(mrds_gdf, nure_gdf, radiometric, magnetic):
    """Print a summary of all loaded datasets."""
    print("\n" + "=" * 60)
    print("DATA SUMMARY")
    print("=" * 60)
    print(f"Study area: {BOUNDS}")
    print(f"\nMRDS uranium occurrences: {len(mrds_gdf)} points")
    print(f"NURE sediment samples:    {len(nure_gdf)} points")
    print(f"Radiometric grids:        {list(radiometric.keys())}")
    for key, (data, *_) in radiometric.items():
        print(f"  {key}: {data.shape} cells, range [{np.nanmin(data):.3f}, {np.nanmax(data):.3f}]")
    mag_data = magnetic[0]
    print(f"Magnetic grid:            {mag_data.shape} cells, range [{np.nanmin(mag_data):.3f}, {np.nanmax(mag_data):.3f}]")
    print("=" * 60 + "\n")


# ═══════════════════════════════════════════════════════════════════════
#  Main — run standalone to verify data loading
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    mrds = load_mrds()
    nure = load_nure()
    radiometric = load_radiometric_grids()
    magnetic = load_magnetic_grid()
    summarize_data(mrds, nure, radiometric, magnetic)
    print("All datasets loaded successfully.")

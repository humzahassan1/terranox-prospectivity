"""
feature_engineering.py — Build a regular grid over the study area,
extract features from raster and point data, assign labels.

Pipeline:
  1. Create a regular grid (default ~1km cells) over the Colorado Plateau
  2. Extract radiometric values (K, eU, eTh) + derived ratios at each cell
  3. Extract magnetic anomaly values at each cell
  4. Interpolate NURE geochemical point data to grid cells
  5. Assign binary labels: positive (near MRDS occurrence) vs negative (far from any)
  6. Export a clean feature matrix for modeling
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.transform import rowcol
from scipy.spatial import cKDTree
from scipy.interpolate import griddata
from shapely.geometry import Point
from pathlib import Path
from tqdm import tqdm

from data_acquisition import (
    BOUNDS, STUDY_AREA_BOX, CRS_WGS84, PROCESSED_DIR,
    load_mrds, load_nure, load_radiometric_grids, load_magnetic_grid,
)

# ── Grid Parameters ────────────────────────────────────────────────────
GRID_RESOLUTION_DEG = 0.01  # ~1.1 km at 37°N latitude
POSITIVE_BUFFER_KM = 2.0    # cells within 2km of MRDS point = positive
NEGATIVE_MIN_DIST_KM = 10.0 # cells >10km from any MRDS point = negative candidate


# ═══════════════════════════════════════════════════════════════════════
#  1. Grid Creation
# ═══════════════════════════════════════════════════════════════════════

def create_grid(resolution: float = GRID_RESOLUTION_DEG) -> gpd.GeoDataFrame:
    """
    Create a regular point grid over the study area.
    Each point represents the centroid of a grid cell.
    """
    lons = np.arange(BOUNDS["west"] + resolution / 2,
                     BOUNDS["east"], resolution)
    lats = np.arange(BOUNDS["south"] + resolution / 2,
                     BOUNDS["north"], resolution)

    lon_grid, lat_grid = np.meshgrid(lons, lats)
    lon_flat = lon_grid.ravel()
    lat_flat = lat_grid.ravel()

    grid = gpd.GeoDataFrame(
        {"lon": lon_flat, "lat": lat_flat},
        geometry=[Point(x, y) for x, y in zip(lon_flat, lat_flat)],
        crs=CRS_WGS84,
    )
    print(f"[Grid] Created {len(grid)} cells ({len(lons)}×{len(lats)}) at {resolution}° resolution")
    return grid


# ═══════════════════════════════════════════════════════════════════════
#  2. Raster Feature Extraction
# ═══════════════════════════════════════════════════════════════════════

def extract_raster_values(grid: gpd.GeoDataFrame,
                          data: np.ndarray,
                          transform,
                          feature_name: str) -> pd.Series:
    """
    Sample raster values at grid cell locations.
    Returns a Series of values aligned with the grid index.
    """
    values = np.full(len(grid), np.nan)

    for i, (lon, lat) in enumerate(zip(grid["lon"], grid["lat"])):
        try:
            row, col = rowcol(transform, lon, lat)
            if 0 <= row < data.shape[0] and 0 <= col < data.shape[1]:
                val = data[row, col]
                if np.isfinite(val):
                    values[i] = val
        except Exception:
            continue

    valid = np.sum(np.isfinite(values))
    print(f"[Raster→Grid] {feature_name}: {valid}/{len(grid)} cells with valid values ({100*valid/len(grid):.1f}%)")
    return pd.Series(values, index=grid.index, name=feature_name)


def extract_all_raster_features(grid: gpd.GeoDataFrame,
                                 radiometric: dict,
                                 magnetic: tuple) -> gpd.GeoDataFrame:
    """
    Extract all raster-based features for each grid cell.
    Adds columns directly to the grid GeoDataFrame.
    """
    # Radiometric features
    for key in ["K", "eU", "eTh"]:
        if key in radiometric:
            data, transform, crs, bounds = radiometric[key]
            grid[key] = extract_raster_values(grid, data, transform, key)

    # Derived radiometric ratios
    if "eU" in grid.columns and "eTh" in grid.columns:
        grid["eU_eTh_ratio"] = grid["eU"] / grid["eTh"].replace(0, np.nan)
    if "eU" in grid.columns and "K" in grid.columns:
        grid["eU_K_ratio"] = grid["eU"] / grid["K"].replace(0, np.nan)
    if "eTh" in grid.columns and "K" in grid.columns:
        grid["eTh_K_ratio"] = grid["eTh"] / grid["K"].replace(0, np.nan)

    # Magnetic features
    mag_data, mag_transform, mag_crs, mag_bounds = magnetic
    grid["mag_anomaly"] = extract_raster_values(
        grid, mag_data, mag_transform, "mag_anomaly"
    )

    return grid


# ═══════════════════════════════════════════════════════════════════════
#  3. NURE Geochemical Interpolation
# ═══════════════════════════════════════════════════════════════════════

def interpolate_nure_to_grid(grid: gpd.GeoDataFrame,
                              nure: gpd.GeoDataFrame,
                              elements: list = None,
                              method: str = "nearest") -> gpd.GeoDataFrame:
    """
    Interpolate NURE point geochemistry to grid cells.

    Methods:
      - 'nearest': nearest-neighbor assignment (fast, simple)
      - 'idw': inverse distance weighting (smoother)
      - 'linear': scipy linear interpolation
    """
    if elements is None:
        # Use all numeric element columns present in NURE data
        elements = [c for c in ["U", "TH", "K", "CU", "ZN", "AS", "PB",
                                "FE", "CE", "HF", "NA", "TI"]
                    if c in nure.columns]

    print(f"[NURE→Grid] Interpolating {len(elements)} elements using '{method}' method...")

    nure_coords = np.column_stack([nure.geometry.x, nure.geometry.y])
    grid_coords = np.column_stack([grid["lon"], grid["lat"]])

    if method == "nearest":
        tree = cKDTree(nure_coords)
        distances, indices = tree.query(grid_coords)

        for elem in elements:
            if elem in nure.columns:
                values = nure[elem].values
                col_name = f"nure_{elem}"
                grid[col_name] = values[indices]
                # Set NaN for grid cells too far from any NURE sample (>0.5°)
                grid.loc[distances > 0.5, col_name] = np.nan
                valid = grid[col_name].notna().sum()
                print(f"  {col_name}: {valid}/{len(grid)} valid ({100*valid/len(grid):.1f}%)")

    elif method in ["linear", "cubic"]:
        for elem in elements:
            if elem in nure.columns:
                col_name = f"nure_{elem}"
                vals = nure[elem].values
                mask = np.isfinite(vals)
                if mask.sum() < 10:
                    print(f"  {col_name}: too few valid points ({mask.sum()}), skipping")
                    continue
                grid[col_name] = griddata(
                    nure_coords[mask], vals[mask],
                    grid_coords, method=method
                )
                valid = grid[col_name].notna().sum()
                print(f"  {col_name}: {valid}/{len(grid)} valid ({100*valid/len(grid):.1f}%)")

    elif method == "idw":
        tree = cKDTree(nure_coords)
        k = min(8, len(nure_coords))  # Use 8 nearest neighbors
        distances, indices = tree.query(grid_coords, k=k)
        distances = np.maximum(distances, 1e-10)  # Avoid division by zero

        for elem in elements:
            if elem in nure.columns:
                col_name = f"nure_{elem}"
                vals = nure[elem].values
                neighbor_vals = vals[indices]  # shape: (n_grid, k)
                weights = 1.0 / distances ** 2
                # Handle NaN in neighbor values
                valid_mask = np.isfinite(neighbor_vals)
                weights = weights * valid_mask
                weight_sums = weights.sum(axis=1)
                weighted_vals = np.where(valid_mask, neighbor_vals * weights, 0).sum(axis=1)
                result = np.where(weight_sums > 0, weighted_vals / weight_sums, np.nan)
                grid[col_name] = result
                valid = np.sum(np.isfinite(result))
                print(f"  {col_name}: {valid}/{len(grid)} valid ({100*valid/len(grid):.1f}%)")

    # Derived NURE ratios
    if "nure_U" in grid.columns and "nure_TH" in grid.columns:
        grid["nure_U_TH_ratio"] = grid["nure_U"] / grid["nure_TH"].replace(0, np.nan)
    if "nure_U" in grid.columns and "nure_K" in grid.columns:
        grid["nure_U_K_ratio"] = grid["nure_U"] / grid["nure_K"].replace(0, np.nan)

    return grid


# ═══════════════════════════════════════════════════════════════════════
#  4. Label Assignment
# ═══════════════════════════════════════════════════════════════════════

def assign_labels(grid: gpd.GeoDataFrame,
                  mrds: gpd.GeoDataFrame,
                  pos_buffer_km: float = POSITIVE_BUFFER_KM,
                  neg_min_dist_km: float = NEGATIVE_MIN_DIST_KM) -> gpd.GeoDataFrame:
    """
    Assign binary labels to grid cells based on proximity to
    known uranium occurrences.

    Labels:
      1 = within pos_buffer_km of any MRDS point (positive)
      0 = farther than neg_min_dist_km from all MRDS points (negative)
      NaN = ambiguous zone (excluded from training)
    """
    print(f"[Labels] Assigning labels (positive buffer={pos_buffer_km}km, negative min dist={neg_min_dist_km}km)...")

    # Convert km to approximate degrees (rough, good enough for label assignment)
    # At ~37°N, 1° lat ≈ 111km, 1° lon ≈ 88km
    avg_lat = (BOUNDS["south"] + BOUNDS["north"]) / 2
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(avg_lat))

    mrds_coords = np.column_stack([mrds.geometry.x, mrds.geometry.y])
    grid_coords = np.column_stack([grid["lon"], grid["lat"]])

    # Scale coordinates to km for distance calculation
    mrds_km = mrds_coords.copy()
    mrds_km[:, 0] *= km_per_deg_lon
    mrds_km[:, 1] *= km_per_deg_lat

    grid_km = grid_coords.copy()
    grid_km[:, 0] *= km_per_deg_lon
    grid_km[:, 1] *= km_per_deg_lat

    tree = cKDTree(mrds_km)
    distances, _ = tree.query(grid_km)  # Distance in km

    # Assign labels
    labels = np.full(len(grid), np.nan)
    labels[distances <= pos_buffer_km] = 1
    labels[distances >= neg_min_dist_km] = 0

    grid["label"] = labels
    grid["dist_to_nearest_deposit_km"] = distances

    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    n_ambig = np.isnan(labels).sum()
    print(f"[Labels] Positive: {n_pos} | Negative: {n_neg} | Ambiguous (excluded): {n_ambig}")
    print(f"[Labels] Class ratio: 1:{n_neg/max(n_pos,1):.1f}")

    return grid


# ═══════════════════════════════════════════════════════════════════════
#  5. Feature Matrix Assembly
# ═══════════════════════════════════════════════════════════════════════

def get_feature_columns(grid: gpd.GeoDataFrame) -> list:
    """Return list of feature column names (exclude metadata, labels, geometry)."""
    exclude = {"lon", "lat", "geometry", "label", "dist_to_nearest_deposit_km"}
    return [c for c in grid.columns if c not in exclude and grid[c].dtype in [np.float64, np.float32, np.int64]]


def build_feature_matrix(grid: gpd.GeoDataFrame,
                          drop_na_threshold: float = 0.5) -> tuple:
    """
    Build the final feature matrix for modeling.

    Returns:
        (X, y, feature_names, grid_labeled) where:
        - X: feature matrix (numpy array)
        - y: labels (numpy array)
        - feature_names: list of feature column names
        - grid_labeled: the subset of grid with valid labels and features
    """
    feature_cols = get_feature_columns(grid)
    print(f"\n[Features] {len(feature_cols)} features available: {feature_cols}")

    # Drop features with too many NaN values
    valid_features = []
    for col in feature_cols:
        frac_valid = grid[col].notna().mean()
        if frac_valid >= drop_na_threshold:
            valid_features.append(col)
        else:
            print(f"  Dropping '{col}': only {100*frac_valid:.1f}% valid (threshold: {100*drop_na_threshold:.0f}%)")

    print(f"[Features] Keeping {len(valid_features)} features after NaN filtering")

    # Filter to labeled cells only
    grid_labeled = grid[grid["label"].notna()].copy()
    print(f"[Features] {len(grid_labeled)} labeled cells")

    # Drop rows with any NaN in features
    grid_clean = grid_labeled.dropna(subset=valid_features).copy()
    print(f"[Features] {len(grid_clean)} cells after dropping rows with NaN features")

    X = grid_clean[valid_features].values
    y = grid_clean["label"].values

    print(f"[Features] Final matrix: X={X.shape}, y={y.shape}")
    print(f"[Features] Positive: {(y==1).sum()} | Negative: {(y==0).sum()}")

    return X, y, valid_features, grid_clean


# ═══════════════════════════════════════════════════════════════════════
#  Full Pipeline
# ═══════════════════════════════════════════════════════════════════════

def run_feature_pipeline(nure_method: str = "idw") -> tuple:
    """
    Run the complete feature engineering pipeline.

    Returns:
        (grid, X, y, feature_names, grid_labeled)
    """
    # Load raw data
    mrds = load_mrds()
    nure = load_nure()
    radiometric = load_radiometric_grids()
    magnetic = load_magnetic_grid()

    # Create grid
    grid = create_grid()

    # Extract raster features
    grid = extract_all_raster_features(grid, radiometric, magnetic)

    # Interpolate NURE geochemistry
    grid = interpolate_nure_to_grid(grid, nure, method=nure_method)

    # Assign labels
    grid = assign_labels(grid, mrds)

    # Build feature matrix
    X, y, feature_names, grid_labeled = build_feature_matrix(grid)

    # Save processed grid
    output_path = PROCESSED_DIR / "grid_features.parquet"
    grid.drop(columns=["geometry"]).to_parquet(output_path)
    print(f"\n[Pipeline] Saved processed grid to {output_path}")

    return grid, X, y, feature_names, grid_labeled


if __name__ == "__main__":
    grid, X, y, feature_names, grid_labeled = run_feature_pipeline()
    print("\nFeature engineering complete.")

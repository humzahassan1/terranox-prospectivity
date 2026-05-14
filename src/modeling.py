"""
modeling.py — Train, evaluate, and interpret ML models for
uranium prospectivity mapping.

Models:
  - Random Forest Classifier (industry standard for MPM)
  - XGBoost Gradient Boosted Trees (typically better on tabular data)

Evaluation:
  - Spatial cross-validation (leave-one-block-out) to avoid data leakage
  - AUC-ROC, Precision-Recall, Confusion Matrix
  - Feature importance (MDI + SHAP)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    average_precision_score, confusion_matrix, classification_report,
    f1_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
from pathlib import Path
import warnings
import json

warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS_DIR = Path("data/results")
FIGURES_DIR = Path("figures")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
#  1. Spatial Cross-Validation
# ═══════════════════════════════════════════════════════════════════════

def spatial_block_split(grid_labeled: gpd.GeoDataFrame,
                         n_blocks_x: int = 4,
                         n_blocks_y: int = 4) -> np.ndarray:
    """
    Assign each grid cell to a spatial block for leave-one-block-out CV.

    This prevents spatial autocorrelation from inflating metrics —
    a critical issue in geospatial ML that most practitioners miss.

    Returns:
        block_ids: array of block assignments (0 to n_blocks-1)
    """
    lons = grid_labeled["lon"].values
    lats = grid_labeled["lat"].values

    lon_bins = np.linspace(lons.min(), lons.max() + 1e-10, n_blocks_x + 1)
    lat_bins = np.linspace(lats.min(), lats.max() + 1e-10, n_blocks_y + 1)

    lon_idx = np.digitize(lons, lon_bins) - 1
    lat_idx = np.digitize(lats, lat_bins) - 1

    block_ids = lat_idx * n_blocks_x + lon_idx

    n_blocks = len(np.unique(block_ids))
    print(f"[Spatial CV] Created {n_blocks} spatial blocks")
    for bid in sorted(np.unique(block_ids)):
        mask = block_ids == bid
        n = mask.sum()
        n_pos = (grid_labeled["label"].values[mask] == 1).sum()
        print(f"  Block {bid}: {n} cells ({n_pos} positive)")

    return block_ids


def spatial_cross_validate(model_class, params: dict,
                            X: np.ndarray, y: np.ndarray,
                            block_ids: np.ndarray,
                            model_name: str = "Model") -> dict:
    """
    Leave-one-block-out spatial cross-validation.

    Returns dict with per-fold and aggregate metrics.
    """
    unique_blocks = np.unique(block_ids)
    fold_results = []

    print(f"\n[Spatial CV] {model_name}: {len(unique_blocks)}-fold spatial CV")

    all_y_true = []
    all_y_prob = []

    for i, hold_block in enumerate(unique_blocks):
        test_mask = block_ids == hold_block
        train_mask = ~test_mask

        if y[test_mask].sum() == 0 or y[train_mask].sum() == 0:
            continue  # Skip folds with no positive samples

        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]

        model = model_class(**params)
        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_test)[:, 1]

        try:
            auc = roc_auc_score(y_test, y_prob)
        except ValueError:
            auc = np.nan

        fold_results.append({
            "fold": i,
            "block": hold_block,
            "n_test": len(y_test),
            "n_pos": int(y_test.sum()),
            "auc": auc,
        })

        all_y_true.extend(y_test)
        all_y_prob.extend(y_prob)

    all_y_true = np.array(all_y_true)
    all_y_prob = np.array(all_y_prob)

    overall_auc = roc_auc_score(all_y_true, all_y_prob)
    overall_ap = average_precision_score(all_y_true, all_y_prob)

    fold_aucs = [f["auc"] for f in fold_results if np.isfinite(f["auc"])]
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)

    print(f"[Spatial CV] {model_name} Results:")
    print(f"  Overall AUC-ROC:  {overall_auc:.4f}")
    print(f"  Overall AP:       {overall_ap:.4f}")
    print(f"  Mean fold AUC:    {mean_auc:.4f} ± {std_auc:.4f}")

    return {
        "model_name": model_name,
        "folds": fold_results,
        "overall_auc": overall_auc,
        "overall_ap": overall_ap,
        "mean_auc": mean_auc,
        "std_auc": std_auc,
        "y_true": all_y_true,
        "y_prob": all_y_prob,
    }


# ═══════════════════════════════════════════════════════════════════════
#  2. Model Training
# ═══════════════════════════════════════════════════════════════════════

def train_random_forest(X: np.ndarray, y: np.ndarray,
                         feature_names: list = None,
                         tune: bool = True) -> tuple:
    """
    Train a Random Forest classifier with optional hyperparameter tuning.
    """
    print("\n" + "=" * 60)
    print("RANDOM FOREST")
    print("=" * 60)

    if tune:
        param_grid = {
            "n_estimators": [200, 500],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [5, 10, 20],
            "class_weight": ["balanced"],
        }
        rf = RandomForestClassifier(random_state=42, n_jobs=-1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(
            rf, param_grid, cv=cv, scoring="roc_auc",
            n_jobs=-1, verbose=0, refit=True,
        )
        search.fit(X, y)
        best_model = search.best_estimator_
        print(f"[RF] Best params: {search.best_params_}")
        print(f"[RF] Best CV AUC: {search.best_score_:.4f}")
    else:
        best_model = RandomForestClassifier(
            n_estimators=500, max_depth=20, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1,
        )
        best_model.fit(X, y)

    # Feature importance
    if feature_names:
        importances = best_model.feature_importances_
        feat_imp = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)
        print(f"\n[RF] Top 10 features:")
        for _, row in feat_imp.head(10).iterrows():
            print(f"  {row['feature']:25s} {row['importance']:.4f}")

    return best_model, feat_imp if feature_names else None


def train_xgboost(X: np.ndarray, y: np.ndarray,
                   feature_names: list = None,
                   tune: bool = True) -> tuple:
    """
    Train an XGBoost classifier with optional hyperparameter tuning.
    """
    print("\n" + "=" * 60)
    print("XGBOOST")
    print("=" * 60)

    # Calculate scale_pos_weight for class imbalance
    n_neg = (y == 0).sum()
    n_pos = (y == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)

    if tune:
        param_grid = {
            "n_estimators": [200, 500],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
            "scale_pos_weight": [scale_pos_weight],
        }
        xgb_model = xgb.XGBClassifier(
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", n_jobs=-1,
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        search = GridSearchCV(
            xgb_model, param_grid, cv=cv, scoring="roc_auc",
            n_jobs=-1, verbose=0, refit=True,
        )
        search.fit(X, y)
        best_model = search.best_estimator_
        print(f"[XGB] Best params: {search.best_params_}")
        print(f"[XGB] Best CV AUC: {search.best_score_:.4f}")
    else:
        best_model = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42, use_label_encoder=False,
            eval_metric="logloss", n_jobs=-1,
        )
        best_model.fit(X, y)

    # Feature importance
    if feature_names:
        importances = best_model.feature_importances_
        feat_imp = pd.DataFrame({
            "feature": feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)
        print(f"\n[XGB] Top 10 features:")
        for _, row in feat_imp.head(10).iterrows():
            print(f"  {row['feature']:25s} {row['importance']:.4f}")

    return best_model, feat_imp if feature_names else None


# ═══════════════════════════════════════════════════════════════════════
#  3. SHAP Analysis
# ═══════════════════════════════════════════════════════════════════════

def compute_shap_values(model, X: np.ndarray, feature_names: list,
                         max_samples: int = 2000) -> tuple:
    """
    Compute SHAP values for model interpretation.
    Returns (shap_values, explainer).
    """
    print("\n[SHAP] Computing SHAP values...")

    # Subsample for speed if needed
    if len(X) > max_samples:
        idx = np.random.RandomState(42).choice(len(X), max_samples, replace=False)
        X_sample = X[idx]
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # For binary classification, shap_values might be a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # Use positive class

    print(f"[SHAP] Computed for {X_sample.shape[0]} samples, {X_sample.shape[1]} features")
    return shap_values, explainer, X_sample


# ═══════════════════════════════════════════════════════════════════════
#  4. Full-Grid Prediction
# ═══════════════════════════════════════════════════════════════════════

def predict_full_grid(model, grid: gpd.GeoDataFrame,
                       feature_names: list) -> gpd.GeoDataFrame:
    """
    Apply trained model to ALL grid cells (not just labeled ones)
    to generate a continuous probability surface.
    """
    print("\n[Predict] Generating prospectivity predictions for full grid...")

    # Get features for all grid cells
    grid_features = grid[feature_names].copy()

    # Track which cells have complete features
    valid_mask = grid_features.notna().all(axis=1)
    n_valid = valid_mask.sum()
    print(f"[Predict] {n_valid}/{len(grid)} cells have complete features")

    # Predict
    probabilities = np.full(len(grid), np.nan)
    if n_valid > 0:
        X_pred = grid_features[valid_mask].values
        probs = model.predict_proba(X_pred)[:, 1]
        probabilities[valid_mask.values] = probs

    grid["probability"] = probabilities

    print(f"[Predict] Probability range: [{np.nanmin(probabilities):.4f}, {np.nanmax(probabilities):.4f}]")
    print(f"[Predict] Mean probability: {np.nanmean(probabilities):.4f}")

    return grid


# ═══════════════════════════════════════════════════════════════════════
#  5. Results Export
# ═══════════════════════════════════════════════════════════════════════

def save_results(rf_results: dict, xgb_results: dict,
                  rf_feat_imp: pd.DataFrame, xgb_feat_imp: pd.DataFrame):
    """Save model evaluation results to disk."""

    results_summary = {
        "random_forest": {
            "overall_auc": rf_results["overall_auc"],
            "overall_ap": rf_results["overall_ap"],
            "mean_cv_auc": rf_results["mean_auc"],
            "std_cv_auc": rf_results["std_auc"],
        },
        "xgboost": {
            "overall_auc": xgb_results["overall_auc"],
            "overall_ap": xgb_results["overall_ap"],
            "mean_cv_auc": xgb_results["mean_auc"],
            "std_cv_auc": xgb_results["std_auc"],
        },
    }

    with open(RESULTS_DIR / "model_results.json", "w") as f:
        json.dump(results_summary, f, indent=2)

    rf_feat_imp.to_csv(RESULTS_DIR / "rf_feature_importance.csv", index=False)
    xgb_feat_imp.to_csv(RESULTS_DIR / "xgb_feature_importance.csv", index=False)

    print(f"\n[Results] Saved to {RESULTS_DIR}/")

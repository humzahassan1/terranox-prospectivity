"""
visualization.py — Generate publication-quality figures for the
uranium prospectivity mapping project.

Outputs:
  - Prospectivity heatmap overlaid on the Colorado Plateau
  - Feature importance comparison (RF vs XGBoost)
  - ROC and Precision-Recall curves
  - SHAP summary plot
  - Data overview map (deposit locations + sample coverage)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import seaborn as sns
from pathlib import Path
import contextily as cx

from data_acquisition import BOUNDS

FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox_inches": "tight",
})

# Custom colormap: cool (low probability) → warm (high probability)
PROSPECTIVITY_CMAP = plt.cm.RdYlGn_r  # Red = high, green = low


# ═══════════════════════════════════════════════════════════════════════
#  1. Data Overview Map
# ═══════════════════════════════════════════════════════════════════════

def plot_data_overview(mrds: gpd.GeoDataFrame,
                        nure: gpd.GeoDataFrame = None,
                        save: bool = True) -> plt.Figure:
    """
    Map showing MRDS uranium occurrences and NURE sample locations.
    """
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot NURE samples if available
    if nure is not None and len(nure) > 0:
        nure.plot(ax=ax, color="#3498db", markersize=1, alpha=0.3,
                  label=f"NURE sediment samples (n={len(nure):,})")

    # Plot MRDS deposits
    mrds.plot(ax=ax, color="#e74c3c", markersize=8, alpha=0.6,
              edgecolor="darkred", linewidth=0.3,
              label=f"Known uranium occurrences (n={len(mrds):,})")

    # Study area boundary
    from shapely.geometry import box as shapely_box
    study_box = gpd.GeoDataFrame(
        geometry=[shapely_box(BOUNDS["west"], BOUNDS["south"],
                              BOUNDS["east"], BOUNDS["north"])],
        crs="EPSG:4326"
    )
    study_box.boundary.plot(ax=ax, color="black", linewidth=2, linestyle="--")

    ax.set_xlim(BOUNDS["west"] - 0.5, BOUNDS["east"] + 0.5)
    ax.set_ylim(BOUNDS["south"] - 0.5, BOUNDS["north"] + 0.5)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Colorado Plateau — Uranium Occurrences & Geochemical Samples")
    ax.legend(loc="lower left", fontsize=10)

    # Try to add basemap
    try:
        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.Esri.WorldTerrain,
                       alpha=0.3, zoom=7)
    except Exception:
        ax.set_facecolor("#f0f0f0")

    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "data_overview.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  2. Prospectivity Heatmap (THE main figure)
# ═══════════════════════════════════════════════════════════════════════

def plot_prospectivity_map(grid: gpd.GeoDataFrame,
                            mrds: gpd.GeoDataFrame = None,
                            model_name: str = "XGBoost",
                            save: bool = True) -> plt.Figure:
    """
    The main deliverable — a probability heatmap showing predicted
    uranium prospectivity across the Colorado Plateau.
    """
    fig, ax = plt.subplots(figsize=(14, 11))

    # Filter to cells with predictions
    grid_valid = grid[grid["probability"].notna()].copy()

    if len(grid_valid) == 0:
        print("[Viz] No predictions to plot!")
        return fig

    # Create the heatmap using scatter
    sc = ax.scatter(
        grid_valid["lon"], grid_valid["lat"],
        c=grid_valid["probability"],
        cmap=PROSPECTIVITY_CMAP,
        s=2, alpha=0.8,
        vmin=0, vmax=1,
        edgecolors="none",
    )

    # Overlay known deposits
    if mrds is not None:
        mrds.plot(ax=ax, color="black", markersize=5, alpha=0.5,
                  marker="x", linewidth=0.5,
                  label=f"Known deposits (n={len(mrds):,})")

    # Colorbar
    cbar = plt.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Uranium Deposit Probability", fontsize=12)

    # Labels
    ax.set_xlim(BOUNDS["west"], BOUNDS["east"])
    ax.set_ylim(BOUNDS["south"], BOUNDS["north"])
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(
        f"Uranium Prospectivity Map — Colorado Plateau\n"
        f"Model: {model_name} | Grid: {len(grid_valid):,} cells",
        fontsize=14, fontweight="bold",
    )

    if mrds is not None:
        ax.legend(loc="lower left", fontsize=10)

    # Try basemap
    try:
        cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.Esri.WorldTerrain,
                       alpha=0.2, zoom=7)
    except Exception:
        pass

    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "prospectivity_map.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  3. Feature Importance
# ═══════════════════════════════════════════════════════════════════════

def plot_feature_importance(rf_imp: pd.DataFrame,
                             xgb_imp: pd.DataFrame,
                             top_n: int = 15,
                             save: bool = True) -> plt.Figure:
    """
    Side-by-side feature importance for RF and XGBoost.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    for ax, imp, title, color in zip(
        axes,
        [rf_imp, xgb_imp],
        ["Random Forest", "XGBoost"],
        ["#2ecc71", "#e67e22"],
    ):
        top = imp.head(top_n).sort_values("importance")
        ax.barh(top["feature"], top["importance"], color=color, edgecolor="white")
        ax.set_xlabel("Feature Importance")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.tick_params(axis="y", labelsize=10)

    plt.suptitle("Feature Importance Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "feature_importance.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  4. ROC and Precision-Recall Curves
# ═══════════════════════════════════════════════════════════════════════

def plot_evaluation_curves(results_list: list,
                            save: bool = True) -> plt.Figure:
    """
    ROC and Precision-Recall curves for all models.

    results_list: list of dicts from spatial_cross_validate(),
                  each with 'y_true', 'y_prob', 'model_name', 'overall_auc'
    """
    from sklearn.metrics import roc_curve, precision_recall_curve

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#2ecc71", "#e67e22", "#3498db", "#e74c3c"]

    # ROC
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3, label="Random (AUC=0.5)")
    for i, res in enumerate(results_list):
        fpr, tpr, _ = roc_curve(res["y_true"], res["y_prob"])
        ax.plot(fpr, tpr, color=colors[i % len(colors)], linewidth=2,
                label=f"{res['model_name']} (AUC={res['overall_auc']:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve (Spatial CV)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # Precision-Recall
    ax = axes[1]
    for i, res in enumerate(results_list):
        prec, rec, _ = precision_recall_curve(res["y_true"], res["y_prob"])
        ap = res.get("overall_ap", average_precision_score(res["y_true"], res["y_prob"]))
        ax.plot(rec, prec, color=colors[i % len(colors)], linewidth=2,
                label=f"{res['model_name']} (AP={ap:.3f})")
    baseline = res["y_true"].mean()
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.3,
               label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Spatial CV)", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "roc_curve.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  5. SHAP Summary Plot
# ═══════════════════════════════════════════════════════════════════════

def plot_shap_summary(shap_values: np.ndarray,
                       X_sample: np.ndarray,
                       feature_names: list,
                       model_name: str = "XGBoost",
                       save: bool = True) -> plt.Figure:
    """
    SHAP summary (beeswarm) plot showing feature effects.
    """
    import shap as shap_lib

    fig = plt.figure(figsize=(10, 8))
    shap_lib.summary_plot(
        shap_values, X_sample,
        feature_names=feature_names,
        show=False,
        max_display=15,
    )
    plt.title(f"SHAP Feature Effects — {model_name}", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "shap_summary.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig


# ═══════════════════════════════════════════════════════════════════════
#  6. Correlation Matrix
# ═══════════════════════════════════════════════════════════════════════

def plot_correlation_matrix(X: np.ndarray, feature_names: list,
                             save: bool = True) -> plt.Figure:
    """Feature correlation heatmap."""
    df = pd.DataFrame(X, columns=feature_names)
    corr = df.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, ax=ax,
                square=True, linewidths=0.5,
                annot_kws={"size": 8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save:
        path = FIGURES_DIR / "correlation_matrix.png"
        fig.savefig(path)
        print(f"[Viz] Saved {path}")

    return fig

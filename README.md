# Uranium Prospectivity Mapping — Colorado Plateau

A machine learning pipeline that predicts where undiscovered uranium deposits are likely to be found in the Colorado Plateau region (Utah, Arizona, Colorado, New Mexico) using publicly available geoscience data.

![Prospectivity Map](figures/prospectivity_map.png)

## Key Results

- **Spatial CV AUC-ROC:** 0.813 (Random Forest) / 0.804 (XGBoost) — evaluated with leave-one-block-out spatial cross-validation to prevent data leakage from spatial autocorrelation
- **Top predictive features:** Stream sediment iron (Fe%), sodium (Na%), uranium concentration (U ppm), cerium (Ce ppm), and airborne equivalent uranium (eU)
- **Coverage:** 269,962 grid cells at ~1km resolution across the 360,000 km² study area
- **Training data:** 6,873 known uranium occurrences (MRDS) used to generate 16,429 positive and 165,782 negative labeled grid cells

## What This Does

1. **Gathers** public geological data — uranium occurrence records (USGS MRDS), stream sediment geochemistry (NURE-HSSR), airborne radiometric surveys (K, eU, eTh), and aeromagnetic anomaly grids
2. **Engineers 20 features** on a ~1km grid covering the Colorado Plateau — radiometric concentrations, element ratios (eU/eTh, eU/K), IDW-interpolated geochemistry, and magnetic anomalies
3. **Trains** Random Forest and XGBoost classifiers to learn the geological "signature" of known uranium deposits
4. **Generates** a continuous probability heatmap showing where the model predicts undiscovered deposits might exist
5. **Evaluates** with spatial block cross-validation — the only honest way to evaluate geospatial ML

### Why Spatial Cross-Validation Matters

Standard random train/test splits cause data leakage in geospatial ML because nearby grid cells are spatially autocorrelated — they share similar geology and thus similar features. This inflates evaluation metrics and gives a false sense of model quality.

This project uses **leave-one-block-out spatial cross-validation** (3x3 grid = 9 geographic blocks), holding out entire subregions during evaluation. This provides a realistic estimate of how well the model generalizes to truly unseen areas — which is exactly what matters for mineral exploration.

### Feature Importance

Both models agree that stream sediment geochemistry (NURE data) dominates over airborne geophysics for predicting uranium occurrence at this scale. Iron and sodium concentrations are the strongest predictors — consistent with the reducing environments and sodium-metasomatic alteration halos associated with Colorado Plateau sandstone-hosted uranium deposits.

![Feature Importance](figures/feature_importance.png)

![ROC Curves](figures/roc_pr_curves.png)

## Data Sources

All data is publicly available from the USGS:

| Dataset | Source | Records | Type |
|---------|--------|---------|------|
| Uranium occurrences | [MRDS](https://mrdata.usgs.gov/mrds/) | 6,873 | Point labels |
| Stream sediment geochemistry | [NURE-HSSR](https://mrdata.usgs.gov/nure/sediment/) | 34,609 | Point features (11 elements) |
| Airborne radiometrics (K, eU, eTh) | [Radiometric surveys](https://mrdata.usgs.gov/radiometric/) | Continental grids | Raster features |
| Aeromagnetic anomalies | [Magnetic anomaly map](https://mrdata.usgs.gov/magnetic/) | Continental grid | Raster features |

## Setup

```bash
git clone https://github.com/amansoory/terranox-prospectivity.git
cd terranox-prospectivity
pip install -r requirements.txt
```

### Data Download

See [DATA_ACQUISITION.md](DATA_ACQUISITION.md) for step-by-step instructions to download each dataset from USGS.

## Project Structure

```
terranox-prospectivity/
├── README.md
├── DATA_ACQUISITION.md          # Data download instructions
├── requirements.txt
├── src/
│   ├── data_acquisition.py      # Load and preprocess raw data
│   ├── feature_engineering.py   # Grid creation, feature extraction, labels
│   ├── modeling.py              # RF + XGBoost training, spatial CV, SHAP
│   └── visualization.py         # Heatmaps, feature importance, ROC curves
├── data/
│   ├── raw/                     # Downloaded source data (gitignored)
│   ├── processed/               # Gridded features + predictions
│   └── results/                 # Model metrics + feature importance
└── figures/                     # Generated plots
```

## Future Improvements

- Incorporate geological map data (SGMC) — host rock lithology (Morrison/Chinle formations) is one of the strongest predictors for sandstone-hosted U
- Add terrain derivatives (slope, aspect, topographic wetness index) from DEM data
- Experiment with Positive-Unlabeled (PU) learning — "no known deposit" does not equal "no deposit," and PU methods handle this more principally than the buffer-based negative sampling used here
- Try deep learning on raw raster grids (multi-channel geophysical imagery)
- Add SHAP dependence plots to understand non-linear feature interactions
- Expand to other uranium-prospective regions (Athabasca Basin, Karoo)

## References

1. USGS Mineral Resources Data System (MRDS) — https://mrdata.usgs.gov/mrds/
2. USGS NURE-HSSR Program — https://mrdata.usgs.gov/nure/sediment/
3. Duval et al. (2005), Terrestrial Radioactivity and Gamma-ray Exposure in the US and Canada — USGS OFR 2005-1413
4. Bankey et al. (2002), Digital data grids for the magnetic anomaly map of North America — USGS OFR 2002-414

---

*Built as a demonstration project for [Terranox AI](https://www.terranox.ai/) — the first AI-powered uranium discovery company.*

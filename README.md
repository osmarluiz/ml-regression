# ML-Regression Framework

A modular, configurable machine learning framework for regression tasks.

## Features

- **Nested Cross-Validation**: Proper train/validation/test splits with hyperparameter tuning
- **14+ ML Models**: From linear regression to XGBoost, LightGBM, and CatBoost
- **6 Feature Selection Methods**: Forward, backward, RFE, exhaustive, and hybrid
- **Configurable Pipeline**: YAML-based configuration for easy customization
- **Optional Modules**: Enable/disable coordinates, categories, and spatial predictions

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Configuration

Copy the example configuration and customize it:

```bash
cp config.example.yaml config.yaml
```

Edit `config.yaml`:

```yaml
# Required: Set your target column
target_column: "my_target"

# Required: Define your datasets
datasets:
  main:
    path: "data/my_data.xlsx"
    expected_samples: 500

# Optional: Enable coordinates for spatial analysis
coordinates:
  enabled: true
  columns: ["lat", "long"]

# Optional: Enable category-based analysis
categories:
  enabled: true
  column: "region"
  labels: ["North", "South", "East", "West"]
```

### 3. Prepare Your Data

Place your data files in the `data/` directory. Supported formats:
- Excel (`.xlsx`, `.xls`)
- CSV (`.csv`)
- Parquet (`.parquet`)

Your data should have:
- A **target column** (the variable to predict)
- **Feature columns** (predictors)
- Optionally: coordinate columns and category columns

### 4. Run the Pipeline

```python
from src.config import get_config
from src.data import get_dataset, create_folds
from src.models import get_model, get_param_grid
from src.cv import run_nested_cv

# Load configuration
config = get_config()

# Load data
X, y, coords = get_dataset("main")

# Create CV folds
fold_ids, splits = create_folds(y)

# Run nested CV for a model
results = run_nested_cv(
    X, y,
    features=list(X.columns),
    fold_ids=fold_ids,
    model_name="random_forest",
    verbose=1
)

print(results)
```

## Project Structure

```
ml-regression/
├── config.yaml              # Your configuration (create from example)
├── config.example.yaml      # Example configuration
├── requirements.txt         # Dependencies
├── README.md
│
├── src/
│   ├── config.py           # Configuration loader
│   ├── data/               # Data loading and folds
│   ├── preprocessing/      # Pipeline and VIF
│   ├── models/             # Model registry
│   ├── params/             # Hyperparameter grids (YAML)
│   ├── cv/                 # Nested cross-validation
│   ├── feature_selection/  # Selection algorithms
│   ├── analysis/           # Predictions, residuals, PDP
│   ├── spatial/            # Raster predictions (optional)
│   ├── visualization/      # Plots
│   └── utils/              # Utilities
│
├── data/                   # Your datasets
├── results/                # Output files
└── notebooks/              # Analysis notebooks
```

## Analysis Notebooks

The framework includes a complete set of Jupyter notebooks for analysis:

| Notebook | Description |
|----------|-------------|
| `1_data_preparation.ipynb` | Load data, explore statistics, create CV folds |
| `2_feature_selection.ipynb` | Compare 6 feature selection methods |
| `3_benchmark.ipynb` | Run nested CV and compare models |
| `4_residuals.ipynb` | Analyze prediction residuals |
| `5_predictions.ipynb` | Generate spatial predictions (optional) |
| `6_pdp.ipynb` | Partial dependence plots for interpretation |
| `7_boxplots.ipynb` | Category-based analysis (optional) |

## Available Models

| Model | Aliases |
|-------|---------|
| `linear_regression` | `lr`, `linear`, `ols` |
| `ridge` | `ridge_regression` |
| `lasso` | `lasso_regression` |
| `elastic_net` | `elasticnet`, `enet` |
| `bayesian_ridge` | `bayesian` |
| `decision_tree` | `dt`, `tree` |
| `random_forest` | `rf`, `forest` |
| `extra_trees` | `et`, `extra` |
| `gradient_boosting` | `gb`, `gbr` |
| `hist_gradient_boosting` | `hgb`, `hist_gb` |
| `xgboost`* | `xgb` |
| `lightgbm`* | `lgbm`, `lgb` |
| `catboost`* | `cb`, `cat` |
| `svr` | `svm`, `support_vector` |
| `knn` | `kneighbors`, `k_neighbors` |
| `mlp` | `neural_network`, `nn` |

*Requires optional dependencies

## Feature Selection Methods

```python
from src.feature_selection import (
    forward_selection,
    backward_elimination,
    recursive_feature_elimination,
    exhaustive_search,
    hybrid_selection
)

# Example: Forward selection
from src.models import get_model

estimator = get_model("random_forest")
selected = forward_selection(X, y, estimator, cv=5, verbose=True)
```

## Optional Features

### Categories (e.g., biomes, regions, classes)

Enable in `config.yaml`:

```yaml
categories:
  enabled: true
  column: "region"
  labels: ["North", "South", "East", "West"]  # Optional
```

Then use:

```python
from src.analysis import compute_category_summary
from src.visualization import plot_category_boxplots

summary = compute_category_summary(df)
fig = plot_category_boxplots(df)
```

### Coordinates (for spatial analysis)

Enable in `config.yaml`:

```yaml
coordinates:
  enabled: true
  columns: ["lat", "long"]
```

Then use:

```python
from src.visualization import plot_residual_map

fig = plot_residual_map(residuals_df)
```

### Spatial Predictions (rasters)

Enable in `config.yaml`:

```yaml
spatial:
  enabled: true
  raster_dir: "data/raster"
  tile_size: 1024
```

Then use:

```python
from src.spatial import predict_raster

predict_raster(model, features, output_path="results/prediction.tif")
```

## Customizing Hyperparameters

Edit YAML files in `src/params/`:

```yaml
# src/params/random_forest.yaml
n_estimators:
  - 100
  - 200
  - 500
max_depth:
  - 5
  - 10
  - 15
  - null
```

## Example Workflow

```python
# 1. Load and prepare data
from src.data import get_dataset, create_folds, save_folds

X, y, coords = get_dataset("main")
fold_ids, splits = create_folds(y)
save_folds(fold_ids, "main")

# 2. Feature selection
from src.feature_selection import forward_selection
from src.models import get_model
from src.utils import save_features

estimator = get_model("random_forest")
features = forward_selection(X, y, estimator, cv=5)
save_features(features, "main", method="forward")

# 3. Model benchmarking
from src.cv import run_nested_cv

for model_name in ["ridge", "random_forest", "xgboost"]:
    results = run_nested_cv(X, y, features, fold_ids, model_name)
    print(f"{model_name}: R²={results['r2'].mean():.4f}")

# 4. Final model and analysis
from src.analysis import train_full_model, get_oof_predictions, generate_residuals

model = train_full_model(X, y, features, get_model("random_forest"))
oof_preds = get_oof_predictions(X, y, features, fold_ids, get_model("random_forest"))
residuals = generate_residuals(y.values, oof_preds, coords)

# 5. Visualization
from src.visualization import plot_residuals, plot_pdp_summary
from src.analysis import compute_pdp_summary

plot_residuals(residuals, save_path="results/residuals.png")

pdp_results = compute_pdp_summary(model, X, features)
plot_pdp_summary(pdp_results, save_path="results/pdp.png")
```

## Contributors

- **Osmar Luiz Ferreira de Carvalho**
- **Osmar Abílio de Carvalho Junior**

## Acknowledgments

This work was supported by the **Fundação de Apoio à Pesquisa do Distrito Federal (FAPDF)**.

## License

MIT License

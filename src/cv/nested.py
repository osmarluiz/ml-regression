"""Nested cross-validation implementation."""

from typing import Dict, List, Any, Optional, Tuple
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..config import get_config
from ..preprocessing import create_pipeline
from ..data.folds import get_fold_splits


def nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    features: List[str],
    fold_ids: np.ndarray,
    estimator: BaseEstimator,
    param_grid: Dict[str, List[Any]],
    use_yeo_johnson: bool = True,
    use_scaler: bool = True,
    scoring: str = None,
    n_jobs: int = None,
    verbose: int = 0
) -> pd.DataFrame:
    """
    Perform nested cross-validation with hyperparameter tuning.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    features : list
        List of feature names to use.
    fold_ids : np.ndarray
        Outer fold assignments for each sample.
    estimator : BaseEstimator
        Base model to tune and evaluate.
    param_grid : dict
        Hyperparameter grid for GridSearchCV.
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler.
    scoring : str, optional
        Scoring metric. Defaults to config value.
    n_jobs : int, optional
        Number of parallel jobs. Defaults to config value.
    verbose : int, default=0
        Verbosity level.

    Returns
    -------
    pd.DataFrame
        Results for each fold with metrics and best parameters.
    """
    config = get_config()
    scoring = scoring or config.cross_validation.scoring
    n_jobs = n_jobs if n_jobs is not None else config.cross_validation.n_jobs

    X_subset = X[features].values
    y_values = y.values

    outer_splits = get_fold_splits(fold_ids)
    results = []

    for fold_idx, (train_idx, test_idx) in enumerate(outer_splits):
        start_time = time.time()

        if verbose > 0:
            print(f"Fold {fold_idx + 1}/{len(outer_splits)}")

        X_train, X_test = X_subset[train_idx], X_subset[test_idx]
        y_train, y_test = y_values[train_idx], y_values[test_idx]

        # Create pipeline
        pipeline = create_pipeline(
            clone(estimator),
            use_yeo_johnson=use_yeo_johnson,
            use_scaler=use_scaler
        )

        # Prepare inner CV
        inner_fold_ids = fold_ids[train_idx]
        inner_split = PredefinedSplit(inner_fold_ids)

        # Adjust param grid keys for pipeline
        if param_grid:
            pipeline_param_grid = {
                f"estimator__{k}": v for k, v in param_grid.items()
            }
        else:
            pipeline_param_grid = {}

        # Grid search on inner folds
        if pipeline_param_grid:
            grid_search = GridSearchCV(
                pipeline,
                pipeline_param_grid,
                cv=inner_split,
                scoring=scoring,
                n_jobs=n_jobs,
                refit=True
            )
            grid_search.fit(X_train, y_train)
            best_pipeline = grid_search.best_estimator_
            best_params = {
                k.replace("estimator__", ""): v
                for k, v in grid_search.best_params_.items()
            }
            best_score = grid_search.best_score_
        else:
            pipeline.fit(X_train, y_train)
            best_pipeline = pipeline
            best_params = {}
            best_score = None

        # Evaluate on test fold
        y_pred = best_pipeline.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

        elapsed = time.time() - start_time

        results.append({
            "fold": fold_idx,
            "r2": r2,
            "mae": mae,
            "rmse": rmse,
            "best_params": best_params,
            "best_inner_score": best_score,
            "elapsed_seconds": elapsed
        })

        if verbose > 0:
            print(f"  R²={r2:.4f}, MAE={mae:.4f}, RMSE={rmse:.4f}")

    return pd.DataFrame(results)


def run_nested_cv(
    X: pd.DataFrame,
    y: pd.Series,
    features: List[str],
    fold_ids: np.ndarray,
    model_name: str,
    use_yeo_johnson: bool = True,
    use_scaler: bool = True,
    verbose: int = 0
) -> pd.DataFrame:
    """
    Run nested CV for a named model.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    features : list
        List of feature names to use.
    fold_ids : np.ndarray
        Outer fold assignments.
    model_name : str
        Name of the model (from registry).
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler.
    verbose : int, default=0
        Verbosity level.

    Returns
    -------
    pd.DataFrame
        Results for each fold.
    """
    from ..models import get_model, get_param_grid

    estimator = get_model(model_name)
    param_grid = get_param_grid(model_name)

    results = nested_cv(
        X=X,
        y=y,
        features=features,
        fold_ids=fold_ids,
        estimator=estimator,
        param_grid=param_grid,
        use_yeo_johnson=use_yeo_johnson,
        use_scaler=use_scaler,
        verbose=verbose
    )

    results["model"] = model_name
    return results

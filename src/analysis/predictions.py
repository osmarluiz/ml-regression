"""Model training and prediction utilities."""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
import joblib
from pathlib import Path

from ..config import get_config
from ..preprocessing import create_pipeline
from ..data.folds import get_fold_splits


def train_full_model(
    X: pd.DataFrame,
    y: pd.Series,
    features: List[str],
    estimator: BaseEstimator,
    use_yeo_johnson: bool = True,
    use_scaler: bool = True
) -> BaseEstimator:
    """
    Train a model on the full dataset.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    features : list
        Feature names to use.
    estimator : BaseEstimator
        Model to train.
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler.

    Returns
    -------
    BaseEstimator
        Trained pipeline.
    """
    pipeline = create_pipeline(
        clone(estimator),
        use_yeo_johnson=use_yeo_johnson,
        use_scaler=use_scaler
    )

    X_subset = X[features].values
    pipeline.fit(X_subset, y.values)

    return pipeline


def train_per_fold_models(
    X: pd.DataFrame,
    y: pd.Series,
    features: List[str],
    fold_ids: np.ndarray,
    estimator: BaseEstimator,
    use_yeo_johnson: bool = True,
    use_scaler: bool = True
) -> List[BaseEstimator]:
    """
    Train a model for each CV fold.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    features : list
        Feature names to use.
    fold_ids : np.ndarray
        Fold assignments.
    estimator : BaseEstimator
        Model to train.
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler.

    Returns
    -------
    list
        List of trained pipelines, one per fold.
    """
    splits = get_fold_splits(fold_ids)
    models = []

    X_subset = X[features].values
    y_values = y.values

    for train_idx, _ in splits:
        pipeline = create_pipeline(
            clone(estimator),
            use_yeo_johnson=use_yeo_johnson,
            use_scaler=use_scaler
        )
        pipeline.fit(X_subset[train_idx], y_values[train_idx])
        models.append(pipeline)

    return models


def get_oof_predictions(
    X: pd.DataFrame,
    y: pd.Series,
    features: List[str],
    fold_ids: np.ndarray,
    estimator: BaseEstimator,
    use_yeo_johnson: bool = True,
    use_scaler: bool = True
) -> np.ndarray:
    """
    Get out-of-fold predictions.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    features : list
        Feature names to use.
    fold_ids : np.ndarray
        Fold assignments.
    estimator : BaseEstimator
        Model to train.
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler.

    Returns
    -------
    np.ndarray
        Out-of-fold predictions for each sample.
    """
    splits = get_fold_splits(fold_ids)
    oof_preds = np.zeros(len(y))

    X_subset = X[features].values
    y_values = y.values

    for train_idx, test_idx in splits:
        pipeline = create_pipeline(
            clone(estimator),
            use_yeo_johnson=use_yeo_johnson,
            use_scaler=use_scaler
        )
        pipeline.fit(X_subset[train_idx], y_values[train_idx])
        oof_preds[test_idx] = pipeline.predict(X_subset[test_idx])

    return oof_preds


def save_model(
    model: BaseEstimator,
    name: str,
    output_dir: Path = None
) -> Path:
    """
    Save a trained model to disk.

    Parameters
    ----------
    model : BaseEstimator
        Trained model.
    name : str
        Model name for the file.
    output_dir : Path, optional
        Output directory. Defaults to results/models.

    Returns
    -------
    Path
        Path to saved model.
    """
    config = get_config()
    output_dir = output_dir or config.results_path / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{name}.joblib"
    joblib.dump(model, output_path)

    return output_path


def load_model(name: str, models_dir: Path = None) -> BaseEstimator:
    """
    Load a saved model.

    Parameters
    ----------
    name : str
        Model name.
    models_dir : Path, optional
        Directory containing models. Defaults to results/models.

    Returns
    -------
    BaseEstimator
        Loaded model.
    """
    config = get_config()
    models_dir = models_dir or config.results_path / "models"

    model_path = models_dir / f"{name}.joblib"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    return joblib.load(model_path)

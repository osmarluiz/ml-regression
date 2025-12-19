"""Cross-validation fold creation and management."""

from pathlib import Path
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..config import get_config


def create_folds(
    y: pd.Series,
    n_folds: int = None,
    bin_count: int = None,
    random_state: int = None
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """
    Create stratified cross-validation folds.

    Stratification is based on quantile bins of the target variable,
    ensuring similar target distribution across all folds.

    Parameters
    ----------
    y : pd.Series
        Target variable values.
    n_folds : int, optional
        Number of folds. Defaults to config value.
    bin_count : int, optional
        Number of quantile bins for stratification. Defaults to config value.
    random_state : int, optional
        Random seed for reproducibility. Defaults to config value.

    Returns
    -------
    fold_ids : np.ndarray
        Array of fold assignments (0 to n_folds-1) for each sample.
    splits : list of tuples
        List of (train_indices, test_indices) for each fold.
    """
    config = get_config()

    n_folds = n_folds or config.cross_validation.n_outer_folds
    bin_count = bin_count or config.cross_validation.bin_count
    random_state = random_state or config.random_state

    # Create quantile bins for stratification
    y_binned = pd.qcut(y, q=bin_count, labels=False, duplicates='drop')

    # Create stratified folds
    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=random_state
    )

    fold_ids = np.zeros(len(y), dtype=int)
    splits = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(y, y_binned)):
        fold_ids[test_idx] = fold_idx
        splits.append((train_idx, test_idx))

    return fold_ids, splits


def save_folds(
    fold_ids: np.ndarray,
    dataset_name: str,
    output_dir: Path = None
) -> Path:
    """
    Save fold assignments to file.

    Parameters
    ----------
    fold_ids : np.ndarray
        Array of fold assignments.
    dataset_name : str
        Name of the dataset.
    output_dir : Path, optional
        Output directory. Defaults to results/folds.

    Returns
    -------
    Path
        Path to saved file.
    """
    config = get_config()
    output_dir = output_dir or config.results_path / "folds"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{dataset_name}_folds.npy"
    np.save(output_path, fold_ids)

    return output_path


def load_folds(dataset_name: str, folds_dir: Path = None) -> np.ndarray:
    """
    Load saved fold assignments.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset.
    folds_dir : Path, optional
        Directory containing fold files. Defaults to results/folds.

    Returns
    -------
    np.ndarray
        Array of fold assignments.
    """
    config = get_config()
    folds_dir = folds_dir or config.results_path / "folds"

    folds_path = folds_dir / f"{dataset_name}_folds.npy"

    if not folds_path.exists():
        raise FileNotFoundError(
            f"Folds file not found: {folds_path}. "
            f"Run create_folds() first."
        )

    return np.load(folds_path)


def get_fold_splits(
    fold_ids: np.ndarray
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Convert fold IDs to train/test split indices.

    Parameters
    ----------
    fold_ids : np.ndarray
        Array of fold assignments.

    Returns
    -------
    list of tuples
        List of (train_indices, test_indices) for each fold.
    """
    n_folds = len(np.unique(fold_ids))
    splits = []

    for fold_idx in range(n_folds):
        test_idx = np.where(fold_ids == fold_idx)[0]
        train_idx = np.where(fold_ids != fold_idx)[0]
        splits.append((train_idx, test_idx))

    return splits

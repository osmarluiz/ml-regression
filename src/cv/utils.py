"""Cross-validation utility functions."""

from typing import Tuple, List
import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..config import get_config


def get_inner_split(
    y_train: np.ndarray,
    n_splits: int = None,
    random_state: int = None
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create inner CV splits for hyperparameter tuning.

    Parameters
    ----------
    y_train : np.ndarray
        Training target values.
    n_splits : int, optional
        Number of splits. Defaults to config value.
    random_state : int, optional
        Random seed. Defaults to config value.

    Returns
    -------
    list of tuples
        List of (train_indices, val_indices) for each inner fold.
    """
    config = get_config()
    n_splits = n_splits or config.cross_validation.n_inner_folds
    random_state = random_state or config.random_state
    bin_count = config.cross_validation.bin_count

    # Bin target for stratification
    y_binned = np.digitize(
        y_train,
        np.percentile(y_train, np.linspace(0, 100, bin_count + 1)[1:-1])
    )

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    return list(skf.split(y_train, y_binned))


def get_outer_split(
    fold_ids: np.ndarray,
    fold_idx: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get train/test indices for a specific outer fold.

    Parameters
    ----------
    fold_ids : np.ndarray
        Fold assignments for each sample.
    fold_idx : int
        Index of the fold to use as test set.

    Returns
    -------
    train_idx : np.ndarray
        Training sample indices.
    test_idx : np.ndarray
        Test sample indices.
    """
    test_idx = np.where(fold_ids == fold_idx)[0]
    train_idx = np.where(fold_ids != fold_idx)[0]

    return train_idx, test_idx


def compute_cv_summary(results_df) -> dict:
    """
    Compute summary statistics from CV results.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with columns ['r2', 'mae', 'rmse'].

    Returns
    -------
    dict
        Summary statistics with mean and std for each metric.
    """
    summary = {}

    for metric in ["r2", "mae", "rmse"]:
        if metric in results_df.columns:
            summary[f"{metric}_mean"] = results_df[metric].mean()
            summary[f"{metric}_std"] = results_df[metric].std()

    return summary

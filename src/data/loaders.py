"""Data loading utilities."""

from pathlib import Path
from typing import Tuple, Optional, List
import pandas as pd
import numpy as np

from ..config import get_config


def read_tabular(file_path: Path) -> pd.DataFrame:
    """
    Read tabular data from various formats.

    Supports: Excel (.xlsx, .xls), CSV (.csv), Parquet (.parquet)

    Parameters
    ----------
    file_path : Path
        Path to the data file.

    Returns
    -------
    pd.DataFrame
        Loaded data.
    """
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    elif suffix == ".csv":
        return pd.read_csv(file_path)
    elif suffix == ".parquet":
        return pd.read_parquet(file_path)
    else:
        # Try Excel first, then CSV as fallback
        try:
            return pd.read_excel(file_path)
        except Exception:
            return pd.read_csv(file_path)


def get_dataset(
    dataset_name: str,
    drop_na: bool = True
) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.DataFrame]]:
    """
    Load a dataset by name from configuration.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset as defined in config.yaml.
    drop_na : bool, default=True
        Whether to drop rows with NaN values.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    coords : pd.DataFrame or None
        Coordinate columns if enabled in config, else None.
    """
    config = get_config()

    if dataset_name not in config.datasets:
        available = list(config.datasets.keys())
        raise ValueError(
            f"Dataset '{dataset_name}' not found in config. "
            f"Available datasets: {available}"
        )

    dataset_info = config.datasets[dataset_name]
    file_path = config.project_root / dataset_info.path

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = read_tabular(file_path)

    if drop_na:
        df = df.dropna()

    # Validate expected samples
    expected = dataset_info.expected_samples
    if expected > 0 and len(df) != expected:
        print(f"Warning: Expected {expected} samples, got {len(df)}")

    return get_features_and_target(df)


def get_features_and_target(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series, Optional[pd.DataFrame]]:
    """
    Extract features, target, and coordinates from a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (excludes target and coordinate columns).
    y : pd.Series
        Target variable.
    coords : pd.DataFrame or None
        Coordinate columns if enabled in config, else None.
    """
    config = get_config()

    # Validate target column exists
    if config.target_column not in df.columns:
        raise ValueError(
            f"Target column '{config.target_column}' not found in data. "
            f"Available columns: {list(df.columns)}"
        )

    # Extract target
    y = df[config.target_column].copy()

    # Extract coordinates if enabled
    coords = None
    if config.coordinates.enabled:
        coord_cols = config.coordinates.columns
        missing_coords = [c for c in coord_cols if c not in df.columns]
        if missing_coords:
            print(f"Warning: Coordinate columns not found: {missing_coords}")
        else:
            coords = df[coord_cols].copy()

    # Extract features (exclude target and coordinates)
    exclude_cols = config.exclude_from_features
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    X = df[feature_cols].copy()

    return X, y, coords


def list_datasets() -> List[str]:
    """List available dataset names from configuration."""
    config = get_config()
    return list(config.datasets.keys())

"""Category-based analysis utilities (optional feature)."""

from typing import Optional, List, Dict
import numpy as np
import pandas as pd

from ..config import get_config


def check_categories_enabled():
    """Check if categories feature is enabled."""
    config = get_config()
    if not config.categories.enabled:
        raise RuntimeError(
            "Category analysis is not enabled. "
            "Set 'categories.enabled: true' in config.yaml"
        )


def get_category_labels(df: pd.DataFrame) -> List[str]:
    """
    Get category labels from data or config.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing category column.

    Returns
    -------
    list
        List of category labels.
    """
    config = get_config()

    if config.categories.labels:
        return config.categories.labels

    # Auto-detect from data
    cat_col = config.categories.column
    if cat_col in df.columns:
        return sorted(df[cat_col].unique().tolist())

    return []


def add_category_labels(
    df: pd.DataFrame,
    category_data: pd.DataFrame
) -> pd.DataFrame:
    """
    Add category labels to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to add categories to.
    category_data : pd.DataFrame
        DataFrame containing the category column.

    Returns
    -------
    pd.DataFrame
        DataFrame with category column added.
    """
    config = get_config()
    check_categories_enabled()

    cat_col = config.categories.column

    if cat_col not in category_data.columns:
        raise ValueError(f"Category column '{cat_col}' not found in data")

    df = df.copy()
    df[cat_col] = category_data[cat_col].values

    return df


def compute_category_summary(
    df: pd.DataFrame,
    value_column: str = None
) -> pd.DataFrame:
    """
    Compute summary statistics grouped by category.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with category column and values.
    value_column : str, optional
        Column to summarize. Defaults to target column from config.

    Returns
    -------
    pd.DataFrame
        Summary statistics (count, mean, std, min, max, median) per category.
    """
    config = get_config()
    check_categories_enabled()

    cat_col = config.categories.column
    value_column = value_column or config.target_column

    if cat_col not in df.columns:
        raise ValueError(f"Category column '{cat_col}' not found")

    if value_column not in df.columns:
        raise ValueError(f"Value column '{value_column}' not found")

    summary = df.groupby(cat_col)[value_column].agg([
        "count", "mean", "std", "min", "max", "median"
    ]).round(4)

    # Reorder by config labels if provided
    labels = config.categories.labels
    if labels:
        available = [l for l in labels if l in summary.index]
        summary = summary.loc[available]

    return summary


def compute_category_residual_stats(
    residuals_df: pd.DataFrame,
    category_data: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute residual statistics grouped by category.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        DataFrame from generate_residuals.
    category_data : pd.DataFrame
        DataFrame containing category column.

    Returns
    -------
    pd.DataFrame
        Residual statistics per category.
    """
    config = get_config()
    check_categories_enabled()

    df = add_category_labels(residuals_df, category_data)
    cat_col = config.categories.column

    stats = df.groupby(cat_col).agg({
        "residual": ["mean", "std", "min", "max"],
        "abs_residual": ["mean", "median"]
    }).round(4)

    # Flatten column names
    stats.columns = [f"{a}_{b}" for a, b in stats.columns]

    return stats

"""Category boxplot visualization (optional feature)."""

from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..config import get_config
from ..analysis.category_stats import check_categories_enabled, get_category_labels


def plot_category_boxplots(
    df: pd.DataFrame,
    value_column: str = None,
    figsize: Tuple[int, int] = (10, 6),
    colors: Optional[List[str]] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot boxplots of values grouped by category.

    Requires categories.enabled: true in config.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing category column and values.
    value_column : str, optional
        Column to plot. Defaults to target column from config.
    figsize : tuple, default=(10, 6)
        Figure size.
    colors : list, optional
        Colors for each category. Auto-generated if None.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    check_categories_enabled()
    config = get_config()

    cat_col = config.categories.column
    value_column = value_column or config.target_column

    if cat_col not in df.columns:
        raise ValueError(f"Category column '{cat_col}' not found in DataFrame")

    if value_column not in df.columns:
        raise ValueError(f"Value column '{value_column}' not found in DataFrame")

    # Get labels
    labels = get_category_labels(df)

    # Prepare data for boxplot
    data = [df[df[cat_col] == label][value_column].values for label in labels]

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Generate colors if not provided
    if colors is None:
        cmap = plt.cm.get_cmap("tab10")
        colors = [cmap(i) for i in range(len(labels))]

    # Create boxplot
    bp = ax.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        widths=0.6
    )

    # Color the boxes
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Labels
    ax.set_xlabel(cat_col)
    ax.set_ylabel(value_column)
    ax.set_title(f"Distribution of {value_column} by {cat_col}")

    # Rotate x labels if many categories
    if len(labels) > 5:
        plt.xticks(rotation=45, ha="right")

    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_residual_boxplots(
    residuals_df: pd.DataFrame,
    category_data: pd.DataFrame,
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot residual boxplots by category.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        DataFrame from generate_residuals.
    category_data : pd.DataFrame
        DataFrame containing category column.
    figsize : tuple, default=(10, 6)
        Figure size.
    save_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    check_categories_enabled()
    config = get_config()

    from ..analysis.category_stats import add_category_labels

    df = add_category_labels(residuals_df, category_data)

    return plot_category_boxplots(
        df,
        value_column="residual",
        figsize=figsize,
        save_path=save_path
    )

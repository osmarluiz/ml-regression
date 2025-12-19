"""Partial Dependence Plot visualization."""

from typing import Dict, Tuple, List, Optional
import numpy as np
import matplotlib.pyplot as plt

from ..config import get_config


def plot_pdp(
    grid_values: np.ndarray,
    pdp_values: np.ndarray,
    feature_name: str,
    ax: Optional[plt.Axes] = None,
    color: str = "steelblue",
    fill_alpha: float = 0.2
) -> plt.Axes:
    """
    Plot partial dependence for a single feature.

    Parameters
    ----------
    grid_values : np.ndarray
        Feature values on the grid.
    pdp_values : np.ndarray
        Partial dependence values.
    feature_name : str
        Name of the feature.
    ax : plt.Axes, optional
        Matplotlib axes. Creates new figure if None.
    color : str, default="steelblue"
        Line color.
    fill_alpha : float, default=0.2
        Alpha for fill under curve.

    Returns
    -------
    plt.Axes
        Matplotlib axes.
    """
    config = get_config()

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    ax.plot(grid_values, pdp_values, color=color, linewidth=2)
    ax.fill_between(grid_values, pdp_values, alpha=fill_alpha, color=color)

    ax.set_xlabel(feature_name)
    ax.set_ylabel(f"Partial Dependence ({config.target_column})")
    ax.set_title(f"PDP: {feature_name}")

    ax.grid(True, alpha=0.3)

    return ax


def plot_pdp_summary(
    pdp_results: Dict[str, Tuple[np.ndarray, np.ndarray]],
    n_cols: int = 3,
    figsize: Tuple[int, int] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot PDPs for multiple features in a grid.

    Parameters
    ----------
    pdp_results : dict
        Dictionary mapping feature name to (grid_values, pdp_values).
    n_cols : int, default=3
        Number of columns in the grid.
    figsize : tuple, optional
        Figure size. Auto-calculated if None.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    config = get_config()
    n_features = len(pdp_results)
    n_rows = (n_features + n_cols - 1) // n_cols

    if figsize is None:
        figsize = (4 * n_cols, 3 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    axes = np.atleast_2d(axes)

    for idx, (feature, (grid_values, pdp_values)) in enumerate(pdp_results.items()):
        row = idx // n_cols
        col = idx % n_cols
        ax = axes[row, col]

        plot_pdp(grid_values, pdp_values, feature, ax=ax)

    # Hide empty subplots
    for idx in range(n_features, n_rows * n_cols):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].set_visible(False)

    fig.suptitle(f"Partial Dependence Plots - {config.target_column}", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig

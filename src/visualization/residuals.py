"""Residual visualization utilities."""

from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..config import get_config


def plot_residuals(
    residuals_df: pd.DataFrame,
    figsize: Tuple[int, int] = (12, 4),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot residual analysis: observed vs predicted, residual distribution, residual vs predicted.

    Parameters
    ----------
    residuals_df : pd.DataFrame
        DataFrame from generate_residuals.
    figsize : tuple, default=(12, 4)
        Figure size.
    save_path : str, optional
        Path to save the figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    config = get_config()
    target = config.target_column

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    observed = residuals_df["observed"]
    predicted = residuals_df["predicted"]
    residuals = residuals_df["residual"]

    # Plot 1: Observed vs Predicted
    ax1 = axes[0]
    ax1.scatter(observed, predicted, alpha=0.5, s=20)

    # Add 1:1 line
    lims = [
        min(observed.min(), predicted.min()),
        max(observed.max(), predicted.max())
    ]
    ax1.plot(lims, lims, "r--", linewidth=1, label="1:1 line")

    ax1.set_xlabel(f"Observed {target}")
    ax1.set_ylabel(f"Predicted {target}")
    ax1.set_title("Observed vs Predicted")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Residual histogram
    ax2 = axes[1]
    ax2.hist(residuals, bins=30, edgecolor="black", alpha=0.7)
    ax2.axvline(0, color="red", linestyle="--", linewidth=1)

    ax2.set_xlabel("Residual")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution")
    ax2.grid(True, alpha=0.3)

    # Plot 3: Residuals vs Predicted
    ax3 = axes[2]
    ax3.scatter(predicted, residuals, alpha=0.5, s=20)
    ax3.axhline(0, color="red", linestyle="--", linewidth=1)

    ax3.set_xlabel(f"Predicted {target}")
    ax3.set_ylabel("Residual")
    ax3.set_title("Residuals vs Predicted")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_residual_map(
    residuals_df: pd.DataFrame,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = "RdYlBu_r",
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot spatial map of residuals (requires coordinates).

    Parameters
    ----------
    residuals_df : pd.DataFrame
        DataFrame from generate_residuals (must include coordinate columns).
    figsize : tuple, default=(10, 8)
        Figure size.
    cmap : str, default="RdYlBu_r"
        Colormap for residuals.
    save_path : str, optional
        Path to save figure.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    config = get_config()

    if not config.coordinates.enabled:
        raise RuntimeError(
            "Coordinate columns not enabled. "
            "Set 'coordinates.enabled: true' in config.yaml"
        )

    coord_cols = config.coordinates.columns
    missing = [c for c in coord_cols if c not in residuals_df.columns]
    if missing:
        raise ValueError(f"Coordinate columns not found: {missing}")

    fig, ax = plt.subplots(figsize=figsize)

    x_col, y_col = coord_cols[1], coord_cols[0]  # long, lat typically

    scatter = ax.scatter(
        residuals_df[x_col],
        residuals_df[y_col],
        c=residuals_df["residual"],
        cmap=cmap,
        s=30,
        alpha=0.7,
        edgecolors="black",
        linewidth=0.3
    )

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Residual")

    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title("Spatial Distribution of Residuals")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig

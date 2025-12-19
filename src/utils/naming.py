"""Naming and sanitization utilities."""

import re


def sanitize_name(name: str) -> str:
    """
    Sanitize a name for use in file paths.

    Replaces special characters with underscores for Windows compatibility.

    Parameters
    ----------
    name : str
        Original name.

    Returns
    -------
    str
        Sanitized name safe for file systems.
    """
    # Replace common problematic characters
    sanitized = re.sub(r'[<>:"/\\|?*]', '_', name)

    # Replace multiple underscores with single
    sanitized = re.sub(r'_+', '_', sanitized)

    # Remove leading/trailing underscores
    sanitized = sanitized.strip('_')

    return sanitized


def format_metric(value: float, decimals: int = 4) -> str:
    """
    Format a metric value for display.

    Parameters
    ----------
    value : float
        Metric value.
    decimals : int, default=4
        Number of decimal places.

    Returns
    -------
    str
        Formatted string.
    """
    return f"{value:.{decimals}f}"


def format_feature_list(features: list, max_display: int = 5) -> str:
    """
    Format a feature list for display.

    Parameters
    ----------
    features : list
        List of feature names.
    max_display : int, default=5
        Maximum features to show before truncating.

    Returns
    -------
    str
        Formatted string.
    """
    if len(features) <= max_display:
        return ", ".join(features)

    shown = features[:max_display]
    remaining = len(features) - max_display

    return f"{', '.join(shown)}, ... (+{remaining} more)"

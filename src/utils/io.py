"""Input/output utilities."""

from pathlib import Path
from typing import Any, Dict
import json

from ..config import get_config


def ensure_dir(path: Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Parameters
    ----------
    path : Path
        Directory path.

    Returns
    -------
    Path
        The same path (for chaining).
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: Any, path: Path) -> Path:
    """
    Save data to a JSON file.

    Parameters
    ----------
    data : any
        Data to save (must be JSON-serializable).
    path : Path
        Output path.

    Returns
    -------
    Path
        Path to saved file.
    """
    path = Path(path)
    ensure_dir(path.parent)

    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)

    return path


def load_json(path: Path) -> Any:
    """
    Load data from a JSON file.

    Parameters
    ----------
    path : Path
        Path to JSON file.

    Returns
    -------
    any
        Loaded data.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r") as f:
        return json.load(f)


def save_features(
    features: list,
    name: str,
    method: str = None,
    output_dir: Path = None
) -> Path:
    """
    Save selected features to JSON.

    Parameters
    ----------
    features : list
        List of selected feature names.
    name : str
        Name for the file (e.g., dataset name).
    method : str, optional
        Feature selection method used.
    output_dir : Path, optional
        Output directory. Defaults to results/feature_selection.

    Returns
    -------
    Path
        Path to saved file.
    """
    config = get_config()
    output_dir = output_dir or config.results_path / "feature_selection"

    data = {
        "features": features,
        "n_features": len(features),
        "method": method
    }

    filename = f"{name}_features.json"
    if method:
        filename = f"{name}_{method}_features.json"

    return save_json(data, output_dir / filename)


def load_features(
    name: str,
    method: str = None,
    features_dir: Path = None
) -> list:
    """
    Load saved features from JSON.

    Parameters
    ----------
    name : str
        Name used when saving.
    method : str, optional
        Feature selection method.
    features_dir : Path, optional
        Directory containing feature files.

    Returns
    -------
    list
        List of feature names.
    """
    config = get_config()
    features_dir = features_dir or config.results_path / "feature_selection"

    filename = f"{name}_features.json"
    if method:
        filename = f"{name}_{method}_features.json"

    data = load_json(features_dir / filename)
    return data["features"]

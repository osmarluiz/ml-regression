"""Model registry and factory functions."""

from pathlib import Path
from typing import Dict, Any, List, Optional
import yaml

from sklearn.base import BaseEstimator
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, HistGradientBoostingRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from ..config import get_config

# Optional imports
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False


# Model registry: name -> (class, aliases)
MODEL_REGISTRY: Dict[str, tuple] = {
    "linear_regression": (LinearRegression, ["lr", "linear", "ols"]),
    "ridge": (Ridge, ["ridge_regression"]),
    "lasso": (Lasso, ["lasso_regression"]),
    "elastic_net": (ElasticNet, ["elasticnet", "enet"]),
    "bayesian_ridge": (BayesianRidge, ["bayesian"]),
    "decision_tree": (DecisionTreeRegressor, ["dt", "tree"]),
    "random_forest": (RandomForestRegressor, ["rf", "forest"]),
    "extra_trees": (ExtraTreesRegressor, ["et", "extra"]),
    "gradient_boosting": (GradientBoostingRegressor, ["gb", "gbr"]),
    "hist_gradient_boosting": (HistGradientBoostingRegressor, ["hgb", "hist_gb"]),
    "svr": (SVR, ["svm", "support_vector"]),
    "knn": (KNeighborsRegressor, ["kneighbors", "k_neighbors"]),
    "mlp": (MLPRegressor, ["neural_network", "nn"]),
}

# Add optional models if available
if XGBOOST_AVAILABLE:
    MODEL_REGISTRY["xgboost"] = (XGBRegressor, ["xgb"])

if LIGHTGBM_AVAILABLE:
    MODEL_REGISTRY["lightgbm"] = (LGBMRegressor, ["lgbm", "lgb"])

if CATBOOST_AVAILABLE:
    MODEL_REGISTRY["catboost"] = (CatBoostRegressor, ["cb", "cat"])


def _resolve_model_name(name: str) -> str:
    """Resolve alias to canonical model name."""
    name_lower = name.lower()

    # Check if it's already a canonical name
    if name_lower in MODEL_REGISTRY:
        return name_lower

    # Check aliases
    for canonical, (_, aliases) in MODEL_REGISTRY.items():
        if name_lower in aliases:
            return canonical

    raise ValueError(
        f"Unknown model: '{name}'. "
        f"Available models: {list(MODEL_REGISTRY.keys())}"
    )


def get_model(
    name: str,
    random_state: int = None,
    **kwargs
) -> BaseEstimator:
    """
    Get a model instance by name.

    Parameters
    ----------
    name : str
        Model name or alias.
    random_state : int, optional
        Random seed. Defaults to config value.
    **kwargs
        Additional parameters passed to the model.

    Returns
    -------
    BaseEstimator
        Instantiated model.
    """
    config = get_config()
    random_state = random_state or config.random_state

    canonical_name = _resolve_model_name(name)
    model_class, _ = MODEL_REGISTRY[canonical_name]

    # Add random_state if supported
    model_params = kwargs.copy()
    if hasattr(model_class, "random_state") or "random_state" in model_class.__init__.__code__.co_varnames:
        model_params.setdefault("random_state", random_state)

    # Special handling for certain models
    if canonical_name == "xgboost":
        model_params.setdefault("verbosity", 0)
        model_params.setdefault("n_jobs", -1)
    elif canonical_name == "lightgbm":
        model_params.setdefault("verbose", -1)
        model_params.setdefault("n_jobs", -1)
    elif canonical_name == "catboost":
        model_params.setdefault("verbose", False)

    return model_class(**model_params)


def get_param_grid(name: str) -> Dict[str, List[Any]]:
    """
    Get hyperparameter grid for a model.

    Parameters
    ----------
    name : str
        Model name or alias.

    Returns
    -------
    dict
        Parameter grid for GridSearchCV.
    """
    canonical_name = _resolve_model_name(name)

    params_dir = Path(__file__).parent.parent / "params"
    yaml_path = params_dir / f"{canonical_name}.yaml"

    if not yaml_path.exists():
        return {}

    with open(yaml_path, "r") as f:
        params = yaml.safe_load(f)

    return params or {}


def list_models() -> List[str]:
    """List all available model names."""
    return list(MODEL_REGISTRY.keys())


def get_model_info(name: str) -> Dict[str, Any]:
    """
    Get information about a model.

    Parameters
    ----------
    name : str
        Model name or alias.

    Returns
    -------
    dict
        Model information including name, class, and aliases.
    """
    canonical_name = _resolve_model_name(name)
    model_class, aliases = MODEL_REGISTRY[canonical_name]

    return {
        "name": canonical_name,
        "class": model_class.__name__,
        "aliases": aliases,
        "module": model_class.__module__
    }

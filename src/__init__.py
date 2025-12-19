"""
ML-Regression Framework

A modular machine learning framework for regression tasks featuring:
- Nested cross-validation with stratification
- Multiple feature selection methods (forward, backward, RFE, exhaustive, hybrid)
- Model benchmarking (14+ ML models)
- Residual analysis
- Partial dependence plots
- Optional: category-based analysis and spatial predictions

Usage:
    from src.config import get_config
    config = get_config()
"""

__version__ = "1.0.0"
__author__ = "ML-Regression Framework"

from .config import get_config, load_config, reload_config

__all__ = [
    "get_config",
    "load_config",
    "reload_config",
]

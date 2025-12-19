"""Preprocessing pipeline utilities."""

from typing import Optional
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


class IdentityTransformer(BaseEstimator, TransformerMixin):
    """A transformer that returns the input unchanged."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def get_preprocessor(
    use_yeo_johnson: bool = True,
    use_scaler: bool = True
) -> Pipeline:
    """
    Create a preprocessing pipeline.

    Parameters
    ----------
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson power transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler normalization.

    Returns
    -------
    Pipeline
        Sklearn pipeline with preprocessing steps.
    """
    steps = []

    if use_yeo_johnson:
        steps.append((
            "yeo_johnson",
            PowerTransformer(method="yeo-johnson", standardize=False)
        ))
    else:
        steps.append(("yeo_johnson", IdentityTransformer()))

    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    else:
        steps.append(("scaler", IdentityTransformer()))

    return Pipeline(steps)


def create_pipeline(
    estimator: BaseEstimator,
    use_yeo_johnson: bool = True,
    use_scaler: bool = True
) -> Pipeline:
    """
    Create a full pipeline with preprocessing and estimator.

    Parameters
    ----------
    estimator : BaseEstimator
        The ML model to use.
    use_yeo_johnson : bool, default=True
        Whether to apply Yeo-Johnson power transformation.
    use_scaler : bool, default=True
        Whether to apply StandardScaler normalization.

    Returns
    -------
    Pipeline
        Full sklearn pipeline.
    """
    preprocessor = get_preprocessor(use_yeo_johnson, use_scaler)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("estimator", estimator)
    ])

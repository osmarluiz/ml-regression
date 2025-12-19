"""
Configuration loader for ML-Regression Framework.

Loads settings from config.yaml and provides a unified interface
for accessing configuration throughout the codebase.
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import yaml


@dataclass
class CoordinatesConfig:
    """Configuration for coordinate columns."""
    enabled: bool = False
    columns: List[str] = field(default_factory=lambda: ["lat", "long"])


@dataclass
class CategoriesConfig:
    """Configuration for category-based analysis."""
    enabled: bool = False
    column: str = "category"
    labels: List[str] = field(default_factory=list)


@dataclass
class SpatialConfig:
    """Configuration for spatial/raster predictions."""
    enabled: bool = False
    raster_dir: str = "data/raster"
    tile_size: int = 1024
    band_names: Dict[str, str] = field(default_factory=dict)


@dataclass
class CrossValidationConfig:
    """Configuration for cross-validation."""
    n_outer_folds: int = 5
    n_inner_folds: int = 4
    bin_count: int = 5
    scoring: str = "neg_mean_absolute_error"
    n_jobs: int = -1


@dataclass
class FeatureSelectionConfig:
    """Configuration for feature selection."""
    vif_threshold: float = 10.0


@dataclass
class DatasetInfo:
    """Information about a dataset."""
    path: str
    expected_samples: int


@dataclass
class Config:
    """Main configuration class."""

    # Required
    target_column: str = "target"
    datasets: Dict[str, DatasetInfo] = field(default_factory=dict)

    # Optional features
    coordinates: CoordinatesConfig = field(default_factory=CoordinatesConfig)
    categories: CategoriesConfig = field(default_factory=CategoriesConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)

    # ML settings
    random_state: int = 42
    cross_validation: CrossValidationConfig = field(default_factory=CrossValidationConfig)
    feature_selection: FeatureSelectionConfig = field(default_factory=FeatureSelectionConfig)

    # Paths
    results_dir: str = "results"

    # Computed properties
    _project_root: Path = field(default=None, repr=False)

    def __post_init__(self):
        if self._project_root is None:
            self._project_root = Path(__file__).parent.parent

    @property
    def project_root(self) -> Path:
        return self._project_root

    @property
    def data_dir(self) -> Path:
        return self._project_root / "data"

    @property
    def results_path(self) -> Path:
        return self._project_root / self.results_dir

    @property
    def exclude_from_features(self) -> set:
        """Columns to exclude from features (target + coordinates if enabled)."""
        excluded = {self.target_column}
        if self.coordinates.enabled:
            excluded.update(self.coordinates.columns)
        return excluded

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "Config":
        """Load configuration from a YAML file."""
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)

        return cls._from_dict(data, yaml_path.parent)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any], project_root: Path) -> "Config":
        """Create Config from dictionary."""

        # Parse datasets
        datasets = {}
        for name, info in data.get("datasets", {}).items():
            datasets[name] = DatasetInfo(
                path=info["path"],
                expected_samples=info.get("expected_samples", 0)
            )

        # Parse nested configs
        coords_data = data.get("coordinates", {})
        coordinates = CoordinatesConfig(
            enabled=coords_data.get("enabled", False),
            columns=coords_data.get("columns", ["lat", "long"])
        )

        cats_data = data.get("categories", {})
        categories = CategoriesConfig(
            enabled=cats_data.get("enabled", False),
            column=cats_data.get("column", "category"),
            labels=cats_data.get("labels", [])
        )

        spatial_data = data.get("spatial", {})
        spatial = SpatialConfig(
            enabled=spatial_data.get("enabled", False),
            raster_dir=spatial_data.get("raster_dir", "data/raster"),
            tile_size=spatial_data.get("tile_size", 1024),
            band_names=spatial_data.get("band_names", {})
        )

        cv_data = data.get("cross_validation", {})
        cross_validation = CrossValidationConfig(
            n_outer_folds=cv_data.get("n_outer_folds", 5),
            n_inner_folds=cv_data.get("n_inner_folds", 4),
            bin_count=cv_data.get("bin_count", 5),
            scoring=cv_data.get("scoring", "neg_mean_absolute_error"),
            n_jobs=cv_data.get("n_jobs", -1)
        )

        fs_data = data.get("feature_selection", {})
        feature_selection = FeatureSelectionConfig(
            vif_threshold=fs_data.get("vif_threshold", 10.0)
        )

        return cls(
            target_column=data.get("target_column", "target"),
            datasets=datasets,
            coordinates=coordinates,
            categories=categories,
            spatial=spatial,
            random_state=data.get("random_state", 42),
            cross_validation=cross_validation,
            feature_selection=feature_selection,
            results_dir=data.get("results_dir", "results"),
            _project_root=project_root
        )


def load_config() -> Config:
    """Load configuration from config.yaml in project root."""
    project_root = Path(__file__).parent.parent
    config_path = project_root / "config.yaml"

    if not config_path.exists():
        example_path = project_root / "config.example.yaml"
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            f"Please copy '{example_path}' to '{config_path}' and customize it."
        )

    return Config.from_yaml(config_path)


# Global config instance (lazy loaded)
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def reload_config() -> Config:
    """Reload configuration from file."""
    global _config
    _config = load_config()
    return _config

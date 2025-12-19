"""Spatial raster prediction utilities (optional feature)."""

from typing import List, Optional, Tuple
from pathlib import Path
import numpy as np

from ..config import get_config


def check_spatial_enabled():
    """Check if spatial feature is enabled."""
    config = get_config()
    if not config.spatial.enabled:
        raise RuntimeError(
            "Spatial prediction is not enabled. "
            "Set 'spatial.enabled: true' in config.yaml"
        )


def predict_raster(
    model,
    features: List[str],
    output_path: Path,
    raster_dir: Path = None,
    tile_size: int = None,
    nodata: float = -9999,
    verbose: bool = True
) -> Path:
    """
    Generate spatial predictions from raster inputs.

    Requires rasterio library and spatial.enabled: true in config.

    Parameters
    ----------
    model : BaseEstimator
        Trained model or pipeline.
    features : list
        Feature names (must match raster file names).
    output_path : Path
        Output path for the prediction raster.
    raster_dir : Path, optional
        Directory containing input rasters. Defaults to config value.
    tile_size : int, optional
        Processing tile size. Defaults to config value.
    nodata : float, default=-9999
        NoData value for output.
    verbose : bool, default=True
        Whether to print progress.

    Returns
    -------
    Path
        Path to output raster.
    """
    check_spatial_enabled()

    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError:
        raise ImportError(
            "rasterio is required for spatial predictions. "
            "Install with: pip install rasterio"
        )

    config = get_config()
    raster_dir = Path(raster_dir or config.spatial.raster_dir)
    tile_size = tile_size or config.spatial.tile_size

    # Find raster files
    raster_paths = {}
    for feature in features:
        candidates = [
            raster_dir / f"{feature}.tif",
            raster_dir / f"{feature}.tiff",
            raster_dir / feature
        ]
        found = None
        for candidate in candidates:
            if candidate.exists():
                found = candidate
                break

        if found is None:
            raise FileNotFoundError(
                f"Raster for feature '{feature}' not found in {raster_dir}"
            )
        raster_paths[feature] = found

    # Get raster metadata from first file
    first_raster = raster_paths[features[0]]
    with rasterio.open(first_raster) as src:
        profile = src.profile.copy()
        height = src.height
        width = src.width

    profile.update(
        dtype=rasterio.float32,
        count=1,
        nodata=nodata
    )

    # Process in tiles
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        n_tiles_y = (height + tile_size - 1) // tile_size
        n_tiles_x = (width + tile_size - 1) // tile_size
        total_tiles = n_tiles_y * n_tiles_x

        tile_count = 0
        for row_off in range(0, height, tile_size):
            for col_off in range(0, width, tile_size):
                tile_count += 1

                # Calculate actual tile size (edge tiles may be smaller)
                tile_height = min(tile_size, height - row_off)
                tile_width = min(tile_size, width - col_off)
                window = Window(col_off, row_off, tile_width, tile_height)

                # Read all features for this tile
                feature_data = []
                valid_mask = None

                for feature in features:
                    with rasterio.open(raster_paths[feature]) as src:
                        data = src.read(1, window=window)
                        feature_data.append(data)

                        # Build valid mask
                        if valid_mask is None:
                            valid_mask = ~np.isnan(data) & (data != src.nodata)
                        else:
                            valid_mask &= ~np.isnan(data) & (data != src.nodata)

                # Stack features
                feature_stack = np.stack(feature_data, axis=-1)

                # Create output tile
                output_tile = np.full((tile_height, tile_width), nodata, dtype=np.float32)

                # Predict for valid pixels
                if valid_mask.sum() > 0:
                    valid_pixels = feature_stack[valid_mask]
                    predictions = model.predict(valid_pixels)
                    output_tile[valid_mask] = predictions

                # Write tile
                dst.write(output_tile, 1, window=window)

                if verbose and tile_count % 10 == 0:
                    print(f"Progress: {tile_count}/{total_tiles} tiles")

    if verbose:
        print(f"Saved prediction raster to: {output_path}")

    return output_path


def get_raster_bounds(raster_path: Path) -> Tuple[float, float, float, float]:
    """
    Get bounds of a raster file.

    Parameters
    ----------
    raster_path : Path
        Path to raster file.

    Returns
    -------
    tuple
        (left, bottom, right, top) bounds.
    """
    try:
        import rasterio
    except ImportError:
        raise ImportError("rasterio is required")

    with rasterio.open(raster_path) as src:
        return src.bounds

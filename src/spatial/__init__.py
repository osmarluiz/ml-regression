"""Spatial prediction utilities (optional feature)."""

from .raster_prediction import predict_raster, check_spatial_enabled

__all__ = [
    "predict_raster",
    "check_spatial_enabled",
]

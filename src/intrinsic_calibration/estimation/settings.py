from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lens_model import LensModel


@dataclass(frozen=True)
class IntrinsicCalibrationSettings:
    """
    What to estimate, and how to search for it.

    The focal length is first searched on a logarithmic grid without distortion;
    the defaults cover fisheye to telephoto lenses.

    Parameters
    ----------
    lens_model : LensModel, default LensModel.BROWN_CONRADY
        Lens distortion to estimate.
    is_pixel_square : bool, default False
        Estimate one focal length, ``fx = fy``.
    is_principal_point_fixed : bool, default False
        Keep the principal point at the image center.
    min_focal_ratio : float, default 0.15
        Shortest focal length searched, relative to the longer image side.
    max_focal_ratio : float, default 15.0
        Longest focal length searched, relative to the longer image side.
    focal_candidate_count : int, default 64
        Focal lengths tried.
    max_iterations : int, default 200
        Most iterations of the refinement.
    function_tolerance : float, default 1e-10
        Relative change of the squared error at which the refinement stops.

    Raises
    ------
    ValueError
        If the focal ratios are not positive, finite, and increasing, fewer than
        two focal lengths are tried, the iterations are not positive, or the
        tolerance is negative or not finite.
    """

    lens_model: LensModel = LensModel.BROWN_CONRADY
    is_pixel_square: bool = False
    is_principal_point_fixed: bool = False
    min_focal_ratio: float = 0.15
    max_focal_ratio: float = 15.0
    focal_candidate_count: int = 64
    max_iterations: int = 200
    function_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 < self.min_focal_ratio < self.max_focal_ratio < np.inf:
            raise ValueError(
                f"Invalid focal ratios: must be positive, finite, and increasing, got {self.min_focal_ratio} and {self.max_focal_ratio}."
            )
        if self.focal_candidate_count < 2:
            raise ValueError(
                f"Invalid focal candidate count: must be at least 2, got {self.focal_candidate_count}."
            )
        if self.max_iterations <= 0:
            raise ValueError(
                f"Invalid max iterations: must be positive, got {self.max_iterations}."
            )
        if not 0.0 <= self.function_tolerance < np.inf:
            raise ValueError(
                f"Invalid function tolerance: must be non-negative and finite, got {self.function_tolerance}."
            )

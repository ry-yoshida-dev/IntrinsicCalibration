from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import FloatArray, IntegerArray
from camera_parameter import CameraModel, SingleExtrinsic, SingleIntrinsic
from rotation import RotationMatrix


@dataclass(frozen=True, eq=False)
class CalibratedIntrinsic:
    """
    Estimated intrinsics with what is needed to judge them.

    Parameters
    ----------
    intrinsic : SingleIntrinsic
        Camera model, image size, and pixel origin (the pixel center).
    covariance : FloatArray
        Covariance of the camera model parameters, scaled by the corner noise seen
        in the residuals, zero for parameters not estimated, with shape (P, P).
    board_extrinsics : Sequence[SingleExtrinsic]
        Board-to-camera pose of each of the N views.
    view_indices : IntegerArray
        View of each corner, with shape (O,).
    pixels : FloatArray
        Detected corners of all views, with shape (O, 2).
    residuals : FloatArray
        Projected minus detected corners in pixels, with shape (O, 2).
    is_converged : bool
        Whether the refinement converged before its iteration limit.
    """

    intrinsic: SingleIntrinsic[CameraModel]
    covariance: FloatArray
    board_extrinsics: Sequence[SingleExtrinsic[RotationMatrix]]
    view_indices: IntegerArray
    pixels: FloatArray
    residuals: FloatArray
    is_converged: bool

    @property
    def standard_deviations(self) -> dict[str, float]:
        """
        Return the standard deviation of each camera model parameter by name.

        Large values reveal views that do not determine a parameter, such as a
        focal length from boards that all face the camera squarely.
        """
        deviations: FloatArray = np.sqrt(np.diagonal(self.covariance))
        names = self.intrinsic.camera_model.parameter_names()
        return dict(zip(names, cast(list[float], deviations.tolist()), strict=True))

    @property
    def reprojection_error(self) -> float:
        """Return the root mean square distance of projected from detected corners, as OpenCV does."""
        squared: FloatArray = np.sum(self.residuals**2, axis=-1)
        return math.sqrt(float(squared.mean()))

    @property
    def view_reprojection_errors(self) -> FloatArray:
        """Return the reprojection error of each view, with shape (N,), to find bad images."""
        squared = np.sum(self.residuals**2, axis=-1)
        return np.sqrt(
            np.bincount(self.view_indices, weights=squared)
            / np.bincount(self.view_indices)
        )

    def image_coverage(self, columns: int = 8, rows: int = 6) -> float:
        """
        Return the share of image cells that contain a corner of any view.

        Distortion is only reliable where corners were seen, so a low value asks
        for more views near the image border.

        Parameters
        ----------
        columns : int, default 8
            Cells along the image width.
        rows : int, default 6
            Cells along the image height.

        Raises
        ------
        ValueError
            If a number of cells is not positive.
        """
        if columns <= 0 or rows <= 0:
            raise ValueError(
                f"Invalid cells: must be positive, got {columns} × {rows}."
            )
        shape = np.array([columns, rows])
        positions = self.pixels - self.intrinsic.pixel_origin.corner_offset
        cells = np.floor(positions / self.intrinsic.image_size * shape).astype(np.int64)
        cells = np.clip(cells, 0, shape - 1)
        return len(np.unique(cells, axis=0)) / (columns * rows)

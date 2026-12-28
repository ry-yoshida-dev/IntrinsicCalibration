from __future__ import annotations

from enum import Enum

import numpy as np
from array_type import FloatArray
from camera_parameter import (
    CameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
)


class LensModel(Enum):
    """Lens distortion to estimate, from the fewest coefficients to the most."""

    PINHOLE = "pinhole"
    """No distortion, such as for images that are already undistorted."""

    BROWN_CONRADY = "brown_conrady"
    """k1, k2, p1, p2, k3: OpenCV's default, for ordinary lenses."""

    FISHEYE = "fisheye"
    """Kannala-Brandt k1 to k4: OpenCV's fisheye model."""

    @property
    def camera_model_type(self) -> type[CameraModel]:
        """Return the camera model that holds the parameters."""
        match self:
            case LensModel.PINHOLE:
                return PinholeCameraModel
            case LensModel.BROWN_CONRADY:
                return RadialTangentialCameraModel
            case LensModel.FISHEYE:
                return KannalaBrandtCameraModel

    @property
    def distortion_names(self) -> tuple[str, ...]:
        """Return the names of the estimated distortion coefficients."""
        match self:
            case LensModel.PINHOLE:
                return ()
            case LensModel.BROWN_CONRADY:
                return ("k1", "k2", "p1", "p2", "k3")
            case LensModel.FISHEYE:
                return ("k1", "k2", "k3", "k4")

    def undistorted(
        self, focal_lengths: FloatArray, principal_point: FloatArray
    ) -> CameraModel:
        """
        Return camera models without distortion.

        Parameters
        ----------
        focal_lengths : FloatArray
            Focal length in pixels of each model, with shape (...).
        principal_point : FloatArray
            Principal point in pixels, with shape (2,).
        """
        model_type = self.camera_model_type
        parameters = np.zeros(
            (*focal_lengths.shape, len(model_type.parameter_names())), dtype=np.float64
        )
        parameters[..., 0] = focal_lengths
        parameters[..., 1] = focal_lengths
        parameters[..., 2:4] = principal_point
        return model_type(parameters=parameters)

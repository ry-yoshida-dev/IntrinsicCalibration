from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import cast

import numpy as np
from array_type import FloatArray
from bundle_adjustment import (
    BundleAdjuster,
    InvalidObservationPolicy,
    Observations,
    ParameterMask,
    Reconstruction,
)
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PixelOrigin,
    SingleExtrinsic,
    SingleIntrinsic,
)
from rotation import RotationMatrix

from ..target import CalibrationBoard, DetectedCorners
from .calibrated_intrinsic import CalibratedIntrinsic
from .initial_cameras import InitialCameras
from .settings import IntrinsicCalibrationSettings

_DEFAULT_SETTINGS = IntrinsicCalibrationSettings()


class IntrinsicCalibrator:
    """
    Estimates the intrinsics of one camera from views of a calibration board.

    It minimizes the reprojection errors of all corners over the intrinsics and the
    board pose of every view, by bundle adjustment with the board points fixed.

    Parameters
    ----------
    settings : IntrinsicCalibrationSettings, default IntrinsicCalibrationSettings()
        What to estimate.
    """

    def __init__(
        self, settings: IntrinsicCalibrationSettings = _DEFAULT_SETTINGS
    ) -> None:
        self._settings: IntrinsicCalibrationSettings = settings
        self._adjuster: BundleAdjuster = BundleAdjuster(
            max_iterations=settings.max_iterations,
            function_tolerance=settings.function_tolerance,
            invalid_observation_policy=InvalidObservationPolicy.REJECT_STEP,
        )

    def calibrate(
        self,
        board: CalibrationBoard,
        views: Sequence[DetectedCorners],
        image_size: tuple[int, int],
    ) -> CalibratedIntrinsic:
        """
        Estimate the intrinsics.

        Take 10 to 20 views with fixed focus and zoom, tilt the board in different
        directions, and cover the image up to its border.

        Parameters
        ----------
        board : CalibrationBoard
            Board seen in the views.
        views : Sequence[DetectedCorners]
            Corners of each view.
        image_size : tuple[int, int]
            Width and height of the images in pixels.

        Raises
        ------
        ValueError
            If there is no view, the image size is not positive, a view has corners
            that are not on the board or do not determine its pose, or there are
            too few corners for the parameters.
        numpy.linalg.LinAlgError
            If the views do not determine the parameters, such as when the board
            faces the camera squarely in all of them.
        """
        if not views:
            raise ValueError("Invalid views: must not be empty.")
        if min(image_size) <= 0:
            raise ValueError(f"Invalid image size: must be positive, got {image_size}.")
        for index, view in enumerate(views):
            if np.any(view.corner_indices >= board.corner_count):
                raise ValueError(
                    f"Invalid view {index}: has corners that are not on the board."
                )
            if not board.is_pose_determined(view.corner_indices):
                raise ValueError(
                    f"Invalid view {index}: needs two corners in each of two rows."
                )
        initial = InitialCameras.search(board, views, image_size, self._settings)
        scene = self._scene(board, initial, image_size)
        observations = Observations(
            image_indices=np.repeat(np.arange(len(views)), [v.count for v in views]),
            point_indices=np.concatenate([v.corner_indices for v in views]),
            pixels=np.concatenate([v.pixels for v in views]),
        )
        mask = self._mask(scene, initial.camera_model)
        adjusted = self._adjuster.adjust(scene, observations, mask)
        covariances = self._adjuster.covariances(
            adjusted.reconstruction, observations, mask, use_variance_factor=True
        )
        return CalibratedIntrinsic(
            intrinsic=adjusted.reconstruction.intrinsics[0],
            covariance=covariances.intrinsics[0],
            board_extrinsics=adjusted.reconstruction.extrinsics,
            view_indices=observations.image_indices,
            pixels=observations.pixels,
            residuals=adjusted.residuals,
            is_converged=adjusted.termination_reason.is_converged,
        )

    @staticmethod
    def _scene(
        board: CalibrationBoard, initial: InitialCameras, image_size: tuple[int, int]
    ) -> Reconstruction[RotationMatrix]:
        """Return the scene whose world is the board, with one image per view."""
        intrinsic: SingleIntrinsic[CameraModel] = SingleIntrinsic(
            camera_model=initial.camera_model,
            image_size=np.array(image_size),
            pixel_origin=PixelOrigin.CENTER,
        )
        return Reconstruction(
            intrinsics=[intrinsic],
            extrinsics=[
                SingleExtrinsic.from_matrix(
                    pose, RotationMatrix, CoordinateHandedness.RIGHT
                )
                for pose in cast(Iterable[FloatArray], initial.poses)
            ],
            intrinsic_indices=np.zeros(len(initial.poses), dtype=np.int64),
            points=board.points,
        )

    def _mask(
        self, scene: Reconstruction[RotationMatrix], camera_model: CameraModel
    ) -> ParameterMask:
        """Return the mask that frees the poses and the parameters to estimate."""
        estimated = {"fx", "fy", *self._settings.lens_model.distortion_names}
        if not self._settings.is_principal_point_fixed:
            estimated |= {"cx", "cy"}
        return ParameterMask.create(
            scene,
            fixed_points=range(scene.point_count),
            fixed_intrinsic_parameters={
                0: [n for n in camera_model.parameter_names() if n not in estimated]
            },
            tied_intrinsic_parameters=(
                {0: [("fx", "fy")]} if self._settings.is_pixel_square else None
            ),
        )

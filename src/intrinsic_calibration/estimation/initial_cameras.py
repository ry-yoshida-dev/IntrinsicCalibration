from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self, cast

import numpy as np
from array_type import FloatArray
from camera_parameter import CameraModel, PixelOrigin

from ..target import CalibrationBoard, DetectedCorners
from .planar_pose_solver import PlanarPoseSolver
from .settings import IntrinsicCalibrationSettings


@dataclass(frozen=True, eq=False)
class InitialCameras:
    """
    Camera without distortion and board poses from which the refinement starts.

    Parameters
    ----------
    camera_model : CameraModel
        Model with the principal point at the image center.
    poses : FloatArray
        Board-to-camera pose ``[R | t]`` of each of the N views, with shape (N, 3, 4).
    """

    camera_model: CameraModel
    poses: FloatArray

    @classmethod
    def search(
        cls,
        board: CalibrationBoard,
        views: Sequence[DetectedCorners],
        image_size: tuple[int, int],
        settings: IntrinsicCalibrationSettings,
    ) -> Self:
        """
        Try focal lengths and keep the one that reprojects the corners best.

        For each focal length, the pose of every view follows linearly, so the
        same search serves perspective and fisheye lenses.

        Parameters
        ----------
        board : CalibrationBoard
            Board seen in the views.
        views : Sequence[DetectedCorners]
            Corners of each view, enough to determine its pose.
        image_size : tuple[int, int]
            Width and height in pixels.
        settings : IntrinsicCalibrationSettings
            Lens model and focal lengths to try.

        Raises
        ------
        ValueError
            If no focal length projects every corner.
        """
        focal_lengths: FloatArray = max(image_size) * np.geomspace(
            settings.min_focal_ratio,
            settings.max_focal_ratio,
            settings.focal_candidate_count,
        )
        principal_point: FloatArray = (
            PixelOrigin.CENTER.corner_offset
            + np.asarray(image_size, dtype=np.float64) / 2.0
        )
        candidates = settings.lens_model.undistorted(focal_lengths, principal_point)
        board_points = board.points
        poses = np.empty((len(focal_lengths), len(views), 3, 4), dtype=np.float64)
        squared_errors = np.zeros(len(focal_lengths), dtype=np.float64)
        for index, view in enumerate(views):
            points = board_points[view.corner_indices]
            rays = candidates.unproject(view.pixels)
            is_valid = np.all(rays.is_valid, axis=-1)
            directions = np.where(
                is_valid[:, np.newaxis, np.newaxis], rays.directions, 1.0
            )
            view_poses = PlanarPoseSolver(points).solve(directions)
            projected = candidates.project(
                points @ view_poses[..., :3].swapaxes(-2, -1)
                + view_poses[:, np.newaxis, :, 3]
            )
            is_valid &= np.all(projected.is_valid, axis=-1)
            errors: FloatArray = np.sum(
                (projected.pixels - view.pixels) ** 2, axis=(-2, -1)
            )
            squared_errors += np.where(is_valid, errors, np.inf)
            poses[:, index] = view_poses
        best = int(np.argmin(squared_errors))
        if not np.any(np.isfinite(squared_errors)):
            raise ValueError(
                "Invalid views: no focal length in the searched range projects every corner."
            )
        return cls(
            camera_model=settings.lens_model.undistorted(
                cast(FloatArray, focal_lengths[best]), principal_point
            ),
            poses=cast(FloatArray, poses[best]),
        )

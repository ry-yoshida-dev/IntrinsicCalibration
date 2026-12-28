from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt
from array_type import FloatArray
from camera_parameter import CameraModel

from intrinsic_calibration import CalibrationBoard, DetectedCorners

IMAGE_SIZE = (1280, 960)


@dataclass(frozen=True)
class SyntheticViews:
    """Views of a board by a known camera, with the board tilted and spread over the image."""

    camera_model: CameraModel
    board: CalibrationBoard
    reach: float
    """Angle in radians between the optical axis and the farthest board centers."""
    distance: float
    """Distance of the board centers in board diagonals."""

    def poses(self, count: int, seed: int = 0) -> list[FloatArray]:
        generator = np.random.default_rng(seed)
        points = self.board.points
        center = points.mean(axis=0)
        diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
        poses: list[FloatArray] = []
        for index in range(count):
            azimuth = 2.399963 * index
            angle = self.reach * math.sqrt(index / max(count - 1, 1))
            axis = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
            toward = self._rotation(angle * axis)
            tilt = self._rotation(
                np.append(generator.uniform(-0.6, 0.6, 2), generator.uniform(-0.3, 0.3))
            )
            rotation = toward @ tilt
            position = self.distance * diagonal * toward[:, 2]
            poses.append(np.column_stack([rotation, position - rotation @ center]))
        return poses

    def corners(self, count: int, noise: float, seed: int = 0) -> list[DetectedCorners]:
        generator = np.random.default_rng(seed + 1)
        views: list[DetectedCorners] = []
        for pose in self.poses(count, seed):
            projected = self.camera_model.project(
                self.board.points @ pose[:, :3].T + pose[:, 3]
            )
            is_seen = (
                projected.is_valid
                & np.all(projected.pixels > 0.0, axis=-1)
                & np.all(projected.pixels < np.array(IMAGE_SIZE) - 1, axis=-1)
            )
            indices = np.flatnonzero(is_seen)
            if self.board.is_pose_determined(indices):
                pixels = projected.pixels[indices]
                views.append(
                    DetectedCorners(
                        corner_indices=indices,
                        pixels=pixels + generator.normal(0.0, noise, pixels.shape),
                    )
                )
        return views

    def render(
        self, pose: FloatArray, texture: npt.NDArray[np.uint8], square_pixels: int
    ) -> npt.NDArray[np.uint8]:
        """Render a board whose texture has its first inner corner one square from its corner."""
        factor = 3
        width, height = IMAGE_SIZE
        columns, rows = np.meshgrid(
            np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64)
        )
        pixels = np.stack([columns.ravel(), rows.ravel()], axis=-1)
        directions = self.camera_model.unproject(pixels).directions @ pose[:, :3]
        origin = -pose[:, :3].T @ pose[:, 3]
        depths = np.divide(-origin[2:], directions[:, 2])
        plane: FloatArray = origin[:2] + depths[:, np.newaxis] * directions[:, :2]
        texture_pixels: FloatArray = (
            plane / self.board.square_size + 1.0
        ) * square_pixels - 0.5
        texture_pixels[depths <= 0.0] = -1e6
        maps: npt.NDArray[np.float32] = np.reshape(
            np.asarray(texture_pixels, dtype=np.float32),
            (height, width, 2),
        )
        # The map is smooth, so it is computed per pixel and interpolated for antialiasing.
        maps = np.asarray(
            cv2.resize(maps, (width * factor, height * factor)), dtype=np.float32
        )
        large = cv2.remap(
            texture,
            maps[..., 0],
            maps[..., 1],
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255.0,),
        )
        image = cv2.resize(large, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        return np.asarray(image, dtype=np.uint8)

    @staticmethod
    def _rotation(vector: FloatArray) -> FloatArray:
        return np.asarray(cv2.Rodrigues(vector)[0], dtype=np.float64)

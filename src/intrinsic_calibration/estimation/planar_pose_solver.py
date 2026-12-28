from __future__ import annotations

import math

import numpy as np
from array_type import FloatArray


class PlanarPoseSolver:
    """
    Linear pose of a flat board from rays, for many cameras at once.

    The homography from the board plane to the rays is fitted by least squares on
    ``ray × H (x, y, 1) = 0``, which also holds beyond 90 degrees from the optical
    axis, and its first two columns are replaced by the nearest orthonormal pair.

    Parameters
    ----------
    points : FloatArray
        Points in the plane z = 0 of the board, not on one line, with shape (K, 3).
    """

    def __init__(self, points: FloatArray) -> None:
        self._center: FloatArray = points.mean(axis=0)
        offsets = points - self._center
        squared: FloatArray = np.sum(offsets**2, axis=-1)
        self._scale: float = 1.0 / math.sqrt(float(squared.mean()))
        self._plane_points: FloatArray = self._scale * offsets
        self._plane_points[:, 2] = 1.0

    def solve(self, rays: FloatArray) -> FloatArray:
        """
        Return the board-to-camera poses ``[R | t]``.

        Parameters
        ----------
        rays : FloatArray
            Unit ray of each point in C candidate cameras, with shape (C, K, 3).

        Returns
        -------
        FloatArray
            Poses with shape (C, 3, 4).
        """
        x, y, z = (
            rays[..., axis, np.newaxis] * self._plane_points for axis in range(3)
        )
        zero = np.zeros_like(x)
        equations = np.concatenate(
            [
                np.concatenate([zero, -z, y], axis=-1),
                np.concatenate([z, zero, -x], axis=-1),
                np.concatenate([-y, x, zero], axis=-1),
            ],
            axis=-2,
        )
        _, _, right = np.linalg.svd(equations, full_matrices=False)
        homographies = right[..., -1, :].reshape(-1, 3, 3)
        # The sign puts the board in front of the camera, along its rays.
        mapped = self._plane_points @ homographies.swapaxes(-2, -1)
        depths = np.sum(rays * mapped, axis=(-2, -1))
        homographies = (
            homographies * np.where(depths < 0.0, -1.0, 1.0)[:, np.newaxis, np.newaxis]
        )
        left, stretches, axes = np.linalg.svd(
            homographies[..., :2], full_matrices=False
        )
        columns = left @ axes
        rotations = np.concatenate(
            [columns, np.cross(columns[..., 0], columns[..., 1])[..., np.newaxis]],
            axis=-1,
        )
        translations = homographies[..., 2] / (
            self._scale * stretches.mean(axis=-1, keepdims=True)
        )
        translations = translations - rotations @ self._center
        return np.concatenate([rotations, translations[..., np.newaxis]], axis=-1)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray


@dataclass(frozen=True)
class CalibrationBoard(ABC):
    """
    Flat board of squares whose inner corners are the calibration points.

    Corners are numbered row by row. They lie in the plane z = 0 with x along the
    columns and y along the rows, starting at (0, 0).

    Parameters
    ----------
    square_size : float
        Side of one square. Its unit becomes the unit of the board poses; the
        intrinsics do not depend on it.

    Raises
    ------
    ValueError
        If the size is not positive and finite, or the board has fewer than two
        corners along a side.
    """

    square_size: float

    def __post_init__(self) -> None:
        """Validate the board."""
        if not (np.isfinite(self.square_size) and self.square_size > 0.0):
            raise ValueError(
                f"Invalid square size: must be positive and finite, got {self.square_size}."
            )
        if min(self.corner_shape) < 2:
            raise ValueError(
                f"Invalid board: must have at least 2 × 2 inner corners, got {self.corner_shape}."
            )

    @property
    @abstractmethod
    def corner_shape(self) -> tuple[int, int]:
        """Return the number of inner corners along a row and along a column."""

    @property
    def corner_count(self) -> int:
        """Return the number of inner corners M."""
        columns, rows = self.corner_shape
        return columns * rows

    @property
    def points(self) -> FloatArray:
        """Return the corners in the board frame, with shape (M, 3)."""
        columns, rows = self.corner_shape
        y, x = np.divmod(np.arange(rows * columns), columns)
        return self.square_size * np.stack([x, y, np.zeros_like(x)], axis=-1).astype(
            np.float64
        )

    def is_pose_determined(self, corner_indices: IntegerArray) -> bool:
        """
        Return whether the corners fix the pose of the board in a view.

        Two corners in each of two rows form four points of which no three lie on
        one line, which is what a homography needs.

        Parameters
        ----------
        corner_indices : IntegerArray
            Distinct corners seen in the view, with shape (K,).
        """
        columns, rows = self.corner_shape
        row_counts = np.bincount(corner_indices // columns, minlength=rows)
        return int(np.count_nonzero(row_counts >= 2)) >= 2

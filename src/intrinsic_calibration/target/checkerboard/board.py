from __future__ import annotations

from dataclasses import dataclass
from typing import override

from ..board import CalibrationBoard


@dataclass(frozen=True)
class Checkerboard(CalibrationBoard):
    """
    Plain checkerboard, which must be entirely visible to be detected.

    Parameters
    ----------
    square_size : float
        Side of one square.
    corner_columns : int
        Inner corners along a row, one less than the squares.
    corner_rows : int
        Inner corners along a column, one less than the squares.
    """

    corner_columns: int
    corner_rows: int

    @property
    @override
    def corner_shape(self) -> tuple[int, int]:
        return self.corner_columns, self.corner_rows

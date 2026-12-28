from __future__ import annotations

from dataclasses import dataclass
from typing import override

import cv2

from ..board import CalibrationBoard
from .marker_dictionary import MarkerDictionary


@dataclass(frozen=True)
class CharucoBoard(CalibrationBoard):
    """
    Checkerboard with an ArUco marker in every white square.

    The markers identify each corner, so a board that is partly hidden or outside
    the image still gives points, also near the image border.

    Parameters
    ----------
    square_size : float
        Side of one square.
    square_columns : int
        Squares along a row, one more than the inner corners.
    square_rows : int
        Squares along a column, one more than the inner corners.
    marker_size : float
        Side of one marker, in the unit of ``square_size``.
    dictionary : MarkerDictionary
        Dictionary of the markers.
    is_legacy_pattern : bool, default False
        Whether the board was made by OpenCV before 4.6, whose boards with an even
        number of rows start with a white square.

    Raises
    ------
    ValueError
        If the marker does not fit into a square, the dictionary has too few
        markers, or as ``CalibrationBoard``.
    """

    square_columns: int
    square_rows: int
    marker_size: float
    dictionary: MarkerDictionary
    is_legacy_pattern: bool = False

    @override
    def __post_init__(self) -> None:
        """Validate the board."""
        super().__post_init__()
        if not 0.0 < self.marker_size < self.square_size:
            raise ValueError(
                f"Invalid marker size: must lie in (0, {self.square_size}), got {self.marker_size}."
            )
        marker_count = self.square_columns * self.square_rows // 2
        available = len(self.dictionary.load().bytesList)
        if marker_count > available:
            raise ValueError(
                f"Invalid dictionary: the board needs {marker_count} markers, {self.dictionary.name} has {available}."
            )

    @property
    @override
    def corner_shape(self) -> tuple[int, int]:
        return self.square_columns - 1, self.square_rows - 1

    def to_opencv(self) -> cv2.aruco.CharucoBoard:
        """Return the board as OpenCV's object, which can also draw it for printing."""
        board = cv2.aruco.CharucoBoard(
            (self.square_columns, self.square_rows),
            self.square_size,
            self.marker_size,
            self.dictionary.load(),
        )
        board.setLegacyPattern(self.is_legacy_pattern)
        return board

from __future__ import annotations

from typing import override

import cv2
import numpy as np
import numpy.typing as npt

from ..corner_detector import CornerDetector
from ..detected_corners import DetectedCorners
from .board import Checkerboard
from .detection_settings import CheckerboardDetectionSettings

_DEFAULT_SETTINGS = CheckerboardDetectionSettings()


class CheckerboardCornerDetector(CornerDetector):
    """
    Detector of checkerboards by ``cv2.findChessboardCornersSB``.

    A normalized search first stretches the contrast linearly to the full range
    and equalizes the histogram only when that finds no board: equalization finds
    boards in uneven light, but amplifies the noise of large plain areas, which
    hides blurred boards and moves single corners by several pixels.

    Parameters
    ----------
    board : Checkerboard
        Board to find.
    settings : CheckerboardDetectionSettings, default CheckerboardDetectionSettings()
        Options of the detector.
    """

    def __init__(
        self,
        board: Checkerboard,
        settings: CheckerboardDetectionSettings = _DEFAULT_SETTINGS,
    ) -> None:
        self._board: Checkerboard = board
        self._is_normalized: bool = settings.is_normalized
        self._flags: int = (
            cv2.CALIB_CB_EXHAUSTIVE if settings.is_exhaustive else 0
        ) | (cv2.CALIB_CB_ACCURACY if settings.is_upsampled else 0)

    @override
    def _detect_in_gray(self, image: npt.NDArray[np.uint8]) -> DetectedCorners | None:
        if not self._is_normalized:
            return self._search(image, self._flags)
        stretched = np.empty_like(image)
        _ = cv2.normalize(image, stretched, 0, 255, cv2.NORM_MINMAX)
        corners = self._search(stretched, self._flags)
        if corners is not None:
            return corners
        return self._search(image, self._flags | cv2.CALIB_CB_NORMALIZE_IMAGE)

    def _search(
        self, image: npt.NDArray[np.uint8], flags: int
    ) -> DetectedCorners | None:
        """Return the corners that OpenCV finds with the flags, if any."""
        is_found, corners = cv2.findChessboardCornersSB(
            image, self._board.corner_shape, flags=flags
        )
        if not is_found:
            return None
        return DetectedCorners(
            corner_indices=np.arange(self._board.corner_count),
            pixels=np.asarray(corners, dtype=np.float64).reshape(-1, 2),
        )

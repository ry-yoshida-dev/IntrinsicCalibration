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
        self._flags: int = (
            (cv2.CALIB_CB_NORMALIZE_IMAGE if settings.is_normalized else 0)
            | (cv2.CALIB_CB_EXHAUSTIVE if settings.is_exhaustive else 0)
            | (cv2.CALIB_CB_ACCURACY if settings.is_upsampled else 0)
        )

    @override
    def _detect_in_gray(self, image: npt.NDArray[np.uint8]) -> DetectedCorners | None:
        is_found, corners = cv2.findChessboardCornersSB(
            image, self._board.corner_shape, flags=self._flags
        )
        if not is_found:
            return None
        return DetectedCorners(
            corner_indices=np.arange(self._board.corner_count),
            pixels=np.asarray(corners, dtype=np.float64).reshape(-1, 2),
        )

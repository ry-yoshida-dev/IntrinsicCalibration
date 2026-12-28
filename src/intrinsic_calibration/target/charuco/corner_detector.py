from __future__ import annotations

from typing import cast, override

import cv2
import numpy as np
import numpy.typing as npt

from ..corner_detector import CornerDetector
from ..detected_corners import DetectedCorners
from .board import CharucoBoard
from .detection_settings import CharucoDetectionSettings

_DEFAULT_SETTINGS = CharucoDetectionSettings()


class CharucoCornerDetector(CornerDetector):
    """
    Detector of ChArUco boards by ``cv2.aruco.CharucoDetector``.

    Parameters
    ----------
    board : CharucoBoard
        Board to find.
    settings : CharucoDetectionSettings, default CharucoDetectionSettings()
        Options of the detector.
    """

    def __init__(
        self,
        board: CharucoBoard,
        settings: CharucoDetectionSettings = _DEFAULT_SETTINGS,
    ) -> None:
        self._board: CharucoBoard = board
        parameters = cv2.aruco.CharucoParameters()
        parameters.minMarkers = settings.min_adjacent_markers
        parameters.tryRefineMarkers = settings.is_marker_search_repeated
        self._detector: cv2.aruco.CharucoDetector = cv2.aruco.CharucoDetector(
            board.to_opencv(), parameters
        )

    @override
    def _detect_in_gray(self, image: npt.NDArray[np.uint8]) -> DetectedCorners | None:
        corners, identifiers, _, _ = self._detector.detectBoard(image)
        # OpenCV returns None, against its type stubs, when it finds no corner.
        found = cast(npt.NDArray[np.int32] | None, identifiers)
        if found is None:
            return None
        indices = found.reshape(-1).astype(np.int64)
        if not self._board.is_pose_determined(indices):
            return None
        return DetectedCorners(
            corner_indices=indices,
            pixels=np.asarray(corners, dtype=np.float64).reshape(-1, 2),
        )

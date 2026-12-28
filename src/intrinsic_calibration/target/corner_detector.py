from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np
import numpy.typing as npt

from .detected_corners import DetectedCorners


class CornerDetector(ABC):
    """Finds the corners of one calibration board in images, to a fraction of a pixel."""

    def detect(self, image: npt.NDArray[np.uint8]) -> DetectedCorners | None:
        """
        Find the board in an image.

        Parameters
        ----------
        image : ndarray
            8-bit image, gray with shape (H, W) or BGR with shape (H, W, 3).

        Returns
        -------
        DetectedCorners or None
            The corners, or ``None`` when the image does not show enough of the
            board to determine its pose.

        Raises
        ------
        ValueError
            If the image is not 8-bit or its shape is invalid.
        """
        if image.dtype != np.uint8:
            raise ValueError(f"Invalid image: must be uint8, got {image.dtype}.")
        if image.ndim == 3 and image.shape[-1] == 3:
            gray = np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        elif image.ndim == 2:
            gray = image
        else:
            raise ValueError(
                f"Invalid image: must have shape (H, W) or (H, W, 3), got shape {image.shape}."
            )
        return self._detect_in_gray(gray)

    @abstractmethod
    def _detect_in_gray(self, image: npt.NDArray[np.uint8]) -> DetectedCorners | None:
        """Find the board in a gray image with shape (H, W)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CheckerboardDetectionSettings:
    """
    Options of OpenCV's sector-based checkerboard detector.

    Parameters
    ----------
    is_normalized : bool, default True
        Stretch the contrast first, and equalize the histogram when no board is
        found, against dark images and uneven lighting.
    is_exhaustive : bool, default True
        Search longer, which finds the board in more images.
    is_upsampled : bool, default True
        Enlarge the image for more accurate corners.
    """

    is_normalized: bool = True
    is_exhaustive: bool = True
    is_upsampled: bool = True

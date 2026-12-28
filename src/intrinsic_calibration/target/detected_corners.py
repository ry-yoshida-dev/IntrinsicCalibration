from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import FloatArray, IntegerArray


@dataclass(frozen=True, eq=False)
class DetectedCorners:
    """
    Corners of a calibration board found in one image.

    Parameters
    ----------
    corner_indices : array_like
        Number of each corner on the board, distinct, with shape (K,).
    pixels : array_like
        Pixel coordinates with shape (K, 2). The center of the top left pixel is
        (0, 0), as in OpenCV.

    Raises
    ------
    ValueError
        If the shapes do not match, an index is negative, repeated, or not an
        integer, or a pixel is not finite.
    """

    corner_indices: IntegerArray
    pixels: FloatArray

    def __post_init__(self) -> None:
        """Validate the corners and store read-only array copies."""
        indices = np.array(self.corner_indices, copy=True)
        pixels = np.array(self.pixels, dtype=np.float64, copy=True)
        if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Invalid corner indices: must be integers of shape (K,).")
        if np.any(indices < 0) or len(np.unique(indices)) != len(indices):
            raise ValueError(
                "Invalid corner indices: must be distinct and not negative."
            )
        if pixels.shape != (len(indices), 2):
            raise ValueError(
                f"Invalid pixels: must have shape ({len(indices)}, 2), got shape {pixels.shape}."
            )
        if not np.all(np.isfinite(pixels)):
            raise ValueError("Invalid pixels: must be finite.")
        indices.setflags(write=False)
        pixels.setflags(write=False)
        object.__setattr__(self, "corner_indices", indices)
        object.__setattr__(self, "pixels", pixels)

    @property
    def count(self) -> int:
        """Return the number of corners K."""
        return len(self.pixels)

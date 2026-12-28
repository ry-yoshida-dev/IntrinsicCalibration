from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CharucoDetectionSettings:
    """
    Options of OpenCV's ChArUco detector.

    Parameters
    ----------
    min_adjacent_markers : int, default 2
        Markers next to a corner that must be found to accept it: 1 or 2.
    is_marker_search_repeated : bool, default True
        Search again for missed markers where the board predicts them.

    Raises
    ------
    ValueError
        If the number of markers is not 1 or 2.
    """

    min_adjacent_markers: int = 2
    is_marker_search_repeated: bool = True

    def __post_init__(self) -> None:
        """Validate the options."""
        if self.min_adjacent_markers not in (1, 2):
            raise ValueError(
                f"Invalid min adjacent markers: must be 1 or 2, got {self.min_adjacent_markers}."
            )

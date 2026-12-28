# target

## Overview

Calibration boards and the detection of their corners in images.

## Components

| Component | Description |
|---|---|
| [board.py](board.py) | `CalibrationBoard`: the base class of boards, with the positions of their corners |
| [corner_detector.py](corner_detector.py) | `CornerDetector`: the base class that finds a board in an image |
| [detected_corners.py](detected_corners.py) | `DetectedCorners`: the corners found in one image |
| [checkerboard/](checkerboard/README.md) | Plain checkerboards |
| [charuco/](charuco/README.md) | Checkerboards with ArUco markers |

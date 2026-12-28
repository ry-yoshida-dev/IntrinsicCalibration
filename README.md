# IntrinsicCalibration

## Overview

`intrinsic_calibration` estimates the intrinsics and lens distortion of a camera from images of a calibration board. It finds the corners of the board, estimates the parameters by [bundle adjustment](https://github.com/ry-yoshida-dev/BundleAdjustment), and returns a [camera-parameter](https://github.com/ry-yoshida-dev/CameraParameter) intrinsic with the standard deviation of every parameter.

| Board | Visible part needed |
|---|---|
| `Checkerboard` | The whole board |
| `CharucoBoard` | Any part with two corners in each of two rows, so corners reach the image border more easily |

| `LensModel` | Distortion coefficients | Lens |
|---|---|---|
| `PINHOLE` | None | Already undistorted images |
| `BROWN_CONRADY` (default) | k1, k2, p1, p2, k3 | Ordinary |
| `FISHEYE` | k1, k2, k3, k4 (Kannala-Brandt) | Fisheye |

## Installation

Python 3.12 or newer.

```bash
uv pip install . --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

## Usage

```python
from pathlib import Path

import cv2

from intrinsic_calibration import (
    Checkerboard,
    CheckerboardCornerDetector,
    IntrinsicCalibrationSettings,
    IntrinsicCalibrator,
    LensModel,
)

board = Checkerboard(square_size=0.025, corner_columns=9, corner_rows=6)
detector = CheckerboardCornerDetector(board)
images = [cv2.imread(str(path)) for path in sorted(Path("images").glob("*.jpg"))]
views = [corners for image in images if (corners := detector.detect(image)) is not None]

height, width = images[0].shape[:2]
settings = IntrinsicCalibrationSettings(lens_model=LensModel.BROWN_CONRADY)
calibrated = IntrinsicCalibrator(settings).calibrate(board, views, (width, height))

calibrated.intrinsic.camera_model.matrix  # K
calibrated.standard_deviations["fx"]  # in pixels
calibrated.reprojection_error  # root mean square, in pixels
calibrated.view_reprojection_errors  # per view, to find bad images
calibrated.image_coverage()  # share of the image where corners were seen
```

Take 10 to 20 images with fixed focus and zoom, tilt the board in different directions, and cover the image up to its border.

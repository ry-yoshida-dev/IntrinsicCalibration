# tests

## Overview

Pytest suite for the `intrinsic_calibration` package, on synthetic views of cameras with known intrinsics.

## Components

| Component | Description |
|---|---|
| [synthetic_views.py](synthetic_views.py) | Board poses, projected corners with noise, and rendered images |
| [test_target.py](test_target.py) | Boards, detection in rendered images, and validation |
| [test_estimation.py](test_estimation.py) | Recovery of every lens model, comparison with OpenCV, uncertainty, and validation |

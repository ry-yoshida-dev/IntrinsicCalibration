# estimation

## Overview

Intrinsics of one camera from the corners detected in several views of a board.

## Components

| Component | Description |
|---|---|
| [intrinsic_calibrator.py](intrinsic_calibrator.py) | `IntrinsicCalibrator`: the estimation from start to end |
| [settings.py](settings.py) | `IntrinsicCalibrationSettings`: what to estimate |
| [lens_model.py](lens_model.py) | `LensModel`: the lens distortions that can be estimated |
| [initial_cameras.py](initial_cameras.py) | `InitialCameras`: focal length and board poses to start from |
| [planar_pose_solver.py](planar_pose_solver.py) | `PlanarPoseSolver`: linear pose of a board from rays |
| [calibrated_intrinsic.py](calibrated_intrinsic.py) | `CalibratedIntrinsic`: the intrinsics with their covariance and residuals |

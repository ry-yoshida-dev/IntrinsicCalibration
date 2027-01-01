from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from array_type import FloatArray, IntegerArray
from camera_parameter import (
    CameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleIntrinsic,
)
from dataclass_initializer import DataclassInitializer

from intrinsic_calibration import (
    CalibratedIntrinsic,
    Checkerboard,
    DetectedCorners,
    IntrinsicCalibrationSettings,
    IntrinsicCalibrator,
    LensModel,
)
from intrinsic_calibration.estimation.planar_pose_solver import PlanarPoseSolver

from .synthetic_views import IMAGE_SIZE, SyntheticViews

BOARD = Checkerboard(square_size=0.03, corner_columns=9, corner_rows=6)
BROWN_CONRADY = RadialTangentialCameraModel.create(
    fx=1000.0, fy=1005.0, cx=645.0, cy=470.0, k1=-0.2, k2=0.05, p1=0.001, p2=-0.0005
)
CAMERAS: list[tuple[LensModel, CameraModel, float]] = [
    (
        LensModel.PINHOLE,
        PinholeCameraModel.create(fx=5000.0, fy=5010.0, cx=650.0, cy=475.0),
        0.08,
    ),
    (LensModel.BROWN_CONRADY, BROWN_CONRADY, 0.45),
    (
        LensModel.FISHEYE,
        KannalaBrandtCameraModel.create(
            fx=400.0, fy=401.0, cx=645.0, cy=475.0, k1=-0.03, k2=0.004
        ),
        1.3,
    ),
]


def synthetic_views(camera: CameraModel, reach: float) -> SyntheticViews:
    distance = 5.0 if reach < 0.1 else 1.5
    return SyntheticViews(camera, BOARD, reach=reach, distance=distance)


@pytest.mark.parametrize(
    ("lens_model", "camera", "reach"), CAMERAS, ids=[c[0].value for c in CAMERAS]
)
def test_exact_corners_give_the_true_camera(
    lens_model: LensModel, camera: CameraModel, reach: float
) -> None:
    views = synthetic_views(camera, reach).corners(20, noise=0.0)
    calibrator = IntrinsicCalibrator(
        IntrinsicCalibrationSettings(lens_model=lens_model, function_tolerance=1e-14)
    )
    calibrated = calibrator.calibrate(BOARD, views, IMAGE_SIZE)
    estimated = calibrated.intrinsic.camera_model
    assert type(estimated) is type(camera)
    assert calibrated.reprojection_error < 1e-3
    np.testing.assert_allclose(
        estimated.parameters[:4], camera.parameters[:4], atol=0.05
    )


@pytest.mark.parametrize(
    ("lens_model", "camera", "reach"), CAMERAS, ids=[c[0].value for c in CAMERAS]
)
def test_errors_match_the_standard_deviations(
    lens_model: LensModel, camera: CameraModel, reach: float
) -> None:
    calibrator = IntrinsicCalibrator(
        IntrinsicCalibrationSettings(lens_model=lens_model)
    )
    normalized_errors: list[float] = []
    for seed in range(8):
        views = synthetic_views(camera, reach).corners(20, noise=0.2, seed=seed)
        calibrated = calibrator.calibrate(BOARD, views, IMAGE_SIZE)
        assert calibrated.is_converged
        deviations = calibrated.standard_deviations
        assert deviations["skew"] == 0.0
        for name in ("fx", "fy", "cx", "cy"):
            error = calibrated.intrinsic.camera_model.parameter(name)
            error = error - camera.parameter(name)
            normalized_errors.append(float(error) / deviations[name])
    mean_square = sum(error**2 for error in normalized_errors) / len(normalized_errors)
    assert 0.6 < math.sqrt(mean_square) < 1.5


def test_opencv_finds_the_same_camera() -> None:
    views = synthetic_views(BROWN_CONRADY, 0.45).corners(20, noise=0.2)
    calibrated = IntrinsicCalibrator().calibrate(BOARD, views, IMAGE_SIZE)
    error, matrix, distortion, _, _ = cv2.calibrateCamera(
        [BOARD.points[view.corner_indices].astype(np.float32) for view in views],
        [view.pixels.astype(np.float32) for view in views],
        IMAGE_SIZE,
        np.eye(3),
        np.zeros(5),
        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12),
    )
    model = calibrated.intrinsic.camera_model
    np.testing.assert_allclose(model.matrix, matrix, atol=0.05)
    np.testing.assert_allclose(
        model.extra_parameters[:5], np.ravel(distortion)[:5], atol=2e-3
    )
    assert calibrated.reprojection_error == pytest.approx(error, abs=1e-4)


def test_square_views_do_not_determine_the_focal_length() -> None:
    camera = PinholeCameraModel.create(fx=1000.0, fy=1000.0, cx=639.5, cy=479.5)
    views = [
        DetectedCorners(
            np.arange(BOARD.corner_count),
            camera.project(BOARD.points + [-0.12, -0.075, distance]).pixels,
        )
        for distance in (0.4, 0.5, 0.6)
    ]
    settings = IntrinsicCalibrationSettings(lens_model=LensModel.PINHOLE)
    with pytest.raises(np.linalg.LinAlgError):
        _ = IntrinsicCalibrator(settings).calibrate(BOARD, views, IMAGE_SIZE)


def test_constraints_hold() -> None:
    views = synthetic_views(BROWN_CONRADY, 0.45).corners(12, noise=0.2)
    settings = IntrinsicCalibrationSettings(
        is_pixel_square=True, is_principal_point_fixed=True
    )
    calibrated = IntrinsicCalibrator(settings).calibrate(BOARD, views, IMAGE_SIZE)
    model = calibrated.intrinsic.camera_model
    assert model.fx == model.fy
    np.testing.assert_array_equal([model.cx, model.cy], [639.5, 479.5])


def test_bad_view_stands_out() -> None:
    views = synthetic_views(BROWN_CONRADY, 0.45).corners(15, noise=0.1)
    noise = np.random.default_rng(0).normal(0.0, 3.0, views[4].pixels.shape)
    views[4] = DetectedCorners(views[4].corner_indices, views[4].pixels + noise)
    calibrated = IntrinsicCalibrator().calibrate(BOARD, views, IMAGE_SIZE)
    assert int(np.argmax(calibrated.view_reprojection_errors)) == 4


def test_coverage_grows_with_the_spread() -> None:
    synthetic = synthetic_views(BROWN_CONRADY, 0.45)
    calibrator = IntrinsicCalibrator()
    few = calibrator.calibrate(BOARD, synthetic.corners(20, 0.1)[:4], IMAGE_SIZE)
    many = calibrator.calibrate(BOARD, synthetic.corners(20, 0.1), IMAGE_SIZE)
    assert 0.0 < few.image_coverage() < many.image_coverage() <= 1.0
    with pytest.raises(ValueError, match="cells"):
        _ = many.image_coverage(columns=0)


def test_invalid_views_are_rejected() -> None:
    calibrator = IntrinsicCalibrator()
    with pytest.raises(ValueError, match="empty"):
        _ = calibrator.calibrate(BOARD, [], IMAGE_SIZE)
    line = DetectedCorners(np.arange(9), np.zeros((9, 2)))
    with pytest.raises(ValueError, match="view 0: needs"):
        _ = calibrator.calibrate(BOARD, [line], IMAGE_SIZE)
    outside = DetectedCorners(np.array([54]), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="not on the board"):
        _ = calibrator.calibrate(BOARD, [outside], IMAGE_SIZE)


def test_settings_are_built_from_a_config_section() -> None:
    settings = DataclassInitializer.build(
        IntrinsicCalibrationSettings, {"lens_model": "fisheye", "is_pixel_square": True}
    )
    assert settings == IntrinsicCalibrationSettings(
        lens_model=LensModel.FISHEYE, is_pixel_square=True
    )


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="focal ratios"):
        _ = IntrinsicCalibrationSettings(min_focal_ratio=2.0, max_focal_ratio=1.0)
    with pytest.raises(ValueError, match="tolerance"):
        _ = IntrinsicCalibrationSettings(function_tolerance=-1.0)


def test_invalid_image_sizes_are_rejected() -> None:
    views = synthetic_views(BROWN_CONRADY, 0.45).corners(4, noise=0.0)
    for image_size in ((0, 960), (1280, 0)):
        with pytest.raises(ValueError, match="image size"):
            _ = IntrinsicCalibrator().calibrate(BOARD, views, image_size)


def test_views_outside_the_searched_focal_lengths_are_rejected() -> None:
    corners = np.array([0, 1, 9, 10])
    far = DetectedCorners(corners, 1e6 * np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]]))
    settings = IntrinsicCalibrationSettings(
        lens_model=LensModel.FISHEYE, min_focal_ratio=0.01, max_focal_ratio=0.02
    )
    with pytest.raises(ValueError, match="no focal length"):
        _ = IntrinsicCalibrator(settings).calibrate(BOARD, [far], IMAGE_SIZE)


def test_settings_are_accepted_up_to_their_limits() -> None:
    _ = IntrinsicCalibrationSettings(
        focal_candidate_count=2, max_iterations=1, function_tolerance=0.0
    )
    with pytest.raises(ValueError, match="candidate count"):
        _ = IntrinsicCalibrationSettings(focal_candidate_count=1)
    with pytest.raises(ValueError, match="max iterations"):
        _ = IntrinsicCalibrationSettings(max_iterations=0)


def test_planar_poses_are_exact_for_exact_rays() -> None:
    synthetic = synthetic_views(BROWN_CONRADY, 0.45)
    # A board far from its own origin, as the corners of a partly seen board are.
    points = BOARD.points[30:] + [0.4, -0.2, 0.0]
    for expected in synthetic.poses(5):
        rays = points @ expected[:, :3].T + expected[:, 3]
        # Only the direction of a ray counts, not its length.
        rays = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        found = PlanarPoseSolver(points).solve(np.stack([rays, 3.0 * rays]))
        np.testing.assert_allclose(found, [expected, expected], atol=1e-9)


def make_calibrated(
    pixels: FloatArray, residuals: FloatArray, view_indices: IntegerArray
) -> CalibratedIntrinsic:
    return CalibratedIntrinsic(
        intrinsic=SingleIntrinsic(
            camera_model=PinholeCameraModel.create(fx=9.0, fy=9.0, cx=9.5, cy=4.5),
            image_size=np.array([20, 10]),
            pixel_origin=PixelOrigin.CENTER,
        ),
        covariance=np.diag([4.0, 9.0, 16.0, 25.0, 0.0]),
        board_extrinsics=[],
        view_indices=view_indices,
        pixels=pixels,
        residuals=residuals,
        is_converged=True,
    )


def test_statistics_follow_their_definitions() -> None:
    calibrated = make_calibrated(
        pixels=np.zeros((3, 2)),
        residuals=np.array([[3.0, 4.0], [0.0, 1.0], [0.0, 2.0]]),
        view_indices=np.array([0, 1, 1]),
    )
    # Squared lengths 25, 1 and 4.
    assert calibrated.reprojection_error == pytest.approx(math.sqrt(10.0))
    np.testing.assert_allclose(
        calibrated.view_reprojection_errors, [5.0, math.sqrt(2.5)]
    )
    deviations = calibrated.standard_deviations
    assert [deviations[name] for name in ("fx", "fy", "cx", "cy")] == [2, 3, 4, 5]


@pytest.mark.parametrize(
    ("pixels", "columns", "rows", "expected"),
    [
        # Pixel centers lie at integers, so the middle of 20 columns is at 9.5.
        ([[-0.5, 0.0], [9.4, 0.0]], 2, 1, 0.5),
        ([[9.4, 0.0], [9.6, 0.0]], 2, 1, 1.0),
        ([[0.0, 4.4], [0.0, 4.6]], 1, 2, 1.0),
        ([[19.5, 9.5], [0.0, 0.0]], 4, 2, 0.25),
    ],
)
def test_coverage_counts_the_cells_that_hold_a_corner(
    pixels: list[list[float]], columns: int, rows: int, expected: float
) -> None:
    calibrated = make_calibrated(np.array(pixels), np.zeros((2, 2)), np.array([0, 0]))
    assert calibrated.image_coverage(columns=columns, rows=rows) == expected

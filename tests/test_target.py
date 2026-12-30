from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from camera_parameter import RadialTangentialCameraModel
from dataclass_initializer import DataclassInitializer

from intrinsic_calibration import (
    CharucoBoard,
    CharucoCornerDetector,
    CharucoDetectionSettings,
    Checkerboard,
    CheckerboardCornerDetector,
    CornerDetector,
    DetectedCorners,
    IntrinsicCalibrator,
    MarkerDictionary,
)

from .synthetic_views import IMAGE_SIZE, SyntheticViews

SQUARE_PIXELS = 80
CHECKERBOARD = Checkerboard(square_size=0.03, corner_columns=9, corner_rows=6)
CHARUCO = CharucoBoard(
    square_size=0.03,
    square_columns=10,
    square_rows=7,
    marker_size=0.022,
    dictionary=MarkerDictionary.DICT_5X5_100,
)
CAMERA = RadialTangentialCameraModel.create(
    fx=1000.0, fy=1005.0, cx=645.0, cy=470.0, k1=-0.15, k2=0.03, p1=0.001
)


def checkerboard_texture() -> npt.NDArray[np.uint8]:
    columns, rows = CHECKERBOARD.corner_shape
    is_white = np.add.outer(np.arange(rows + 1), np.arange(columns + 1)) % 2
    return np.kron(
        is_white.astype(np.uint8) * 255,
        np.ones((SQUARE_PIXELS, SQUARE_PIXELS), dtype=np.uint8),
    )


def charuco_texture() -> npt.NDArray[np.uint8]:
    size = (CHARUCO.square_columns * SQUARE_PIXELS, CHARUCO.square_rows * SQUARE_PIXELS)
    return np.asarray(CHARUCO.to_opencv().generateImage(size), dtype=np.uint8)


@pytest.mark.parametrize(
    ("board", "detector", "texture"),
    [
        (
            CHECKERBOARD,
            CheckerboardCornerDetector(CHECKERBOARD),
            checkerboard_texture(),
        ),
        (CHARUCO, CharucoCornerDetector(CHARUCO), charuco_texture()),
    ],
    ids=["checkerboard", "charuco"],
)
def test_images_give_the_true_intrinsics(
    board: Checkerboard | CharucoBoard,
    detector: CornerDetector,
    texture: npt.NDArray[np.uint8],
) -> None:
    synthetic = SyntheticViews(CAMERA, board, reach=0.3, distance=1.6)
    views: list[DetectedCorners] = []
    for pose in synthetic.poses(12):
        corners = detector.detect(synthetic.render(pose, texture, SQUARE_PIXELS))
        if corners is not None:
            views.append(corners)
    assert len(views) >= 8
    calibrated = IntrinsicCalibrator().calibrate(board, views, IMAGE_SIZE)
    assert calibrated.is_converged
    assert calibrated.reprojection_error < 0.3
    np.testing.assert_allclose(
        calibrated.intrinsic.camera_model.parameters[:4],
        CAMERA.parameters[:4],
        atol=2.0,
    )


@pytest.mark.parametrize(
    ("blur", "contrast", "offset"),
    [(0.8, 0.6, 40.0), (3.0, 0.6, 40.0), (0.8, 0.08, 3.0)],
    ids=["sharp", "blurred", "dark"],
)
def test_checkerboard_corners_are_exact_on_a_plain_background(
    blur: float, contrast: float, offset: float
) -> None:
    # Equalizing the histogram of a mostly white image amplifies its noise: it
    # moved single corners by up to 10 pixels and hid every blurred board.
    synthetic = SyntheticViews(CAMERA, CHECKERBOARD, reach=0.3, distance=1.6)
    detector = CheckerboardCornerDetector(CHECKERBOARD)
    generator = np.random.default_rng(0)
    for pose in synthetic.poses(6):
        image = synthetic.render(pose, checkerboard_texture(), SQUARE_PIXELS)
        soft = cv2.GaussianBlur(image, (0, 0), blur) * contrast + offset
        noisy = np.clip(soft + generator.normal(0.0, 2.0, image.shape), 0.0, 255.0)
        corners = detector.detect(noisy.astype(np.uint8))
        assert corners is not None
        expected = CAMERA.project(
            CHECKERBOARD.points @ pose[:, :3].T + pose[:, 3]
        ).pixels
        # The detector may count the corners from either end.
        error = min(
            float(np.max(np.linalg.norm(corners.pixels - pixels, axis=-1)))
            for pixels in (expected, expected[::-1])
        )
        assert error < 0.7


def test_charuco_is_found_when_partly_hidden() -> None:
    synthetic = SyntheticViews(CAMERA, CHARUCO, reach=0.0, distance=1.6)
    image = synthetic.render(synthetic.poses(1)[0], charuco_texture(), SQUARE_PIXELS)
    image[:, : IMAGE_SIZE[0] // 2] = 255
    corners = CharucoCornerDetector(CHARUCO).detect(image)
    assert corners is not None
    assert 0 < corners.count < CHARUCO.corner_count


@pytest.mark.parametrize(
    "detector",
    [CheckerboardCornerDetector(CHECKERBOARD), CharucoCornerDetector(CHARUCO)],
)
def test_blank_image_has_no_board(detector: CornerDetector) -> None:
    assert detector.detect(np.full((480, 640, 3), 255, dtype=np.uint8)) is None


def test_detector_rejects_other_images() -> None:
    detector = CheckerboardCornerDetector(CHECKERBOARD)
    with pytest.raises(ValueError, match="shape"):
        _ = detector.detect(np.zeros((4, 4, 4), dtype=np.uint8))


def test_points_run_along_rows() -> None:
    points = Checkerboard(square_size=2.0, corner_columns=3, corner_rows=2).points
    np.testing.assert_array_equal(points[[1, 3]], [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])


def test_pose_needs_two_rows() -> None:
    assert not CHECKERBOARD.is_pose_determined(np.arange(9))
    assert not CHECKERBOARD.is_pose_determined(np.array([0, 1, 2, 9]))
    assert CHECKERBOARD.is_pose_determined(np.array([0, 1, 9, 10]))


def test_board_is_built_from_a_config_section() -> None:
    board = DataclassInitializer.build(
        CharucoBoard,
        {
            "square_size": 0.03,
            "square_columns": 10,
            "square_rows": 7,
            "marker_size": 0.022,
            "dictionary": "DICT_5X5_100",
        },
    )
    assert board == CHARUCO


def test_invalid_boards_are_rejected() -> None:
    with pytest.raises(ValueError, match="square size"):
        _ = Checkerboard(square_size=0.0, corner_columns=9, corner_rows=6)
    with pytest.raises(ValueError, match="inner corners"):
        _ = Checkerboard(square_size=1.0, corner_columns=1, corner_rows=6)
    with pytest.raises(ValueError, match="marker size"):
        _ = CharucoBoard(1.0, 5, 5, 1.0, MarkerDictionary.DICT_4X4_50)
    with pytest.raises(ValueError, match="dictionary"):
        _ = CharucoBoard(1.0, 20, 20, 0.5, MarkerDictionary.DICT_4X4_50)
    with pytest.raises(ValueError, match="adjacent"):
        _ = CharucoDetectionSettings(min_adjacent_markers=3)


def test_invalid_corners_are_rejected() -> None:
    with pytest.raises(ValueError, match="distinct"):
        _ = DetectedCorners(np.array([1, 1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        _ = DetectedCorners(np.array([0, 1]), np.zeros((3, 2)))

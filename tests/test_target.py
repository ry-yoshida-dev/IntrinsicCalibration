from __future__ import annotations

from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import pytest
from array_type import IntegerArray
from camera_parameter import RadialTangentialCameraModel
from dataclass_initializer import DataclassInitializer

from intrinsic_calibration import (
    CharucoBoard,
    CharucoCornerDetector,
    CharucoDetectionSettings,
    Checkerboard,
    CheckerboardCornerDetector,
    CheckerboardDetectionSettings,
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


def test_one_adjacent_marker_is_enough_for_more_corners() -> None:
    image = charuco_texture()
    image[: image.shape[0] // 2, : image.shape[1] // 2] = 255
    two, one = (
        CharucoCornerDetector(CHARUCO, CharucoDetectionSettings(count)).detect(image)
        for count in (2, 1)
    )
    assert two is not None and one is not None
    assert one.count > two.count
    assert np.all(np.isin(two.corner_indices, one.corner_indices))


def test_invalid_corners_are_rejected() -> None:
    with pytest.raises(ValueError, match="distinct"):
        _ = DetectedCorners(np.array([1, 1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="shape"):
        _ = DetectedCorners(np.array([0, 1]), np.zeros((3, 2)))


def test_corners_do_not_follow_the_arrays_they_were_made_from() -> None:
    indices, pixels = np.array([0, 1]), np.array([[1.0, 2.0], [3.0, 4.0]])
    corners = DetectedCorners(indices, pixels)
    indices[0], pixels[0, 0] = 5, 9.0
    assert corners.corner_indices.tolist() == [0, 1]
    assert corners.pixels.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="read-only"):
        corners.corner_indices[0] = 5
    with pytest.raises(ValueError, match="read-only"):
        corners.pixels[0, 0] = 9.0


def test_corners_need_integers_and_finite_pixels() -> None:
    with pytest.raises(ValueError, match="integers of shape"):
        _ = DetectedCorners(cast(IntegerArray, np.zeros(2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="integers of shape"):
        _ = DetectedCorners(np.array([[0, 1]]), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="not negative"):
        _ = DetectedCorners(np.array([0, -1]), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="finite"):
        _ = DetectedCorners(np.array([0]), np.array([[0.0, np.nan]]))


def test_a_board_of_an_odd_number_of_squares_needs_half_of_them_rounded_down() -> None:
    # 201 squares hold 100 markers, as many as the dictionary has.
    board = CharucoBoard(1.0, 3, 67, 0.5, MarkerDictionary.DICT_4X4_100)
    assert len(board.to_opencv().getIds()) == 100
    with pytest.raises(ValueError, match="needs 102 markers"):
        _ = CharucoBoard(1.0, 3, 68, 0.5, MarkerDictionary.DICT_4X4_100)


@pytest.mark.parametrize("is_legacy_pattern", [False, True])
def test_charuco_finds_boards_of_its_own_pattern_only(is_legacy_pattern: bool) -> None:
    # The two patterns differ for an even number of rows.
    boards = [
        CharucoBoard(0.03, 8, 6, 0.022, MarkerDictionary.DICT_5X5_100, is_legacy)
        for is_legacy in (is_legacy_pattern, not is_legacy_pattern)
    ]
    texture = boards[0].to_opencv().generateImage((640, 480), marginSize=20)
    image = np.asarray(texture, dtype=np.uint8)
    corners = CharucoCornerDetector(boards[0]).detect(image)
    assert corners is not None
    assert corners.count == boards[0].corner_count
    assert CharucoCornerDetector(boards[1]).detect(image) is None


def test_charuco_corners_in_one_row_are_no_board() -> None:
    image = np.full((600, 800), 255, dtype=np.uint8)
    image[:160] = charuco_texture()[:160]
    assert CharucoCornerDetector(CHARUCO).detect(image) is None


@pytest.mark.parametrize("is_normalized", [False, True])
@pytest.mark.parametrize("is_color", [False, True])
def test_checkerboard_settings_find_the_corners_between_the_squares(
    is_normalized: bool, is_color: bool
) -> None:
    margin = 60
    image = np.pad(checkerboard_texture(), margin, constant_values=255)
    settings = CheckerboardDetectionSettings(is_normalized=is_normalized)
    detector = CheckerboardCornerDetector(CHECKERBOARD, settings)
    corners = detector.detect(np.dstack([image] * 3) if is_color else image)
    assert corners is not None
    # Squares meet on the edge between two pixels.
    expected = CHECKERBOARD.points[:, :2] / CHECKERBOARD.square_size + 1.0
    expected = expected * SQUARE_PIXELS + margin - 0.5
    ends = (expected, expected[::-1])
    assert any(np.allclose(corners.pixels, end, rtol=0.0, atol=0.1) for end in ends)


def test_detector_rejects_other_dtypes() -> None:
    image = cast(npt.NDArray[np.uint8], np.zeros((4, 4)))
    with pytest.raises(ValueError, match="uint8"):
        _ = CheckerboardCornerDetector(CHECKERBOARD).detect(image)

"""Tests of vision.py on drawn camera images (synthetic.py). No ROS or Gazebo needed.

    cd ros2_ws/src/tictactoe && python3 -m pytest test
"""

import math

import numpy as np
import pytest

import synthetic
from tictactoe import vision

# Board poses (x, y, yaw) across the area the launch places the board in, including yaws close to +-45 degrees
POSES = [
    (0.30, 0.00, 0.0),
    (0.27, -0.19, 0.3),
    (0.38, 0.19, -0.6),
    (0.33, 0.10, math.radians(44.0)),
    (0.33, -0.10, math.radians(-44.0)),
    (0.36, 0.05, math.radians(20.0)),
]
# Boards with marks: full, mixed, and with marks in the corner cells, closest to the board's edge
MARKED = ["OOOOOOOOO", "XXXXXXXXX", "XOXOXOOXO", "X.O...O.X"]

CORNER_TOLERANCE_PX = 2.0        # about 2.7 mm on the table
CELL_TOLERANCE_M = 0.002


def corner_errors(quad_px, x, y, yaw):
    """Distance in pixels from each true corner to the nearest detected one."""
    truth = synthetic.board_corners_px(x, y, yaw)
    return np.linalg.norm(quad_px[:, None, :] - truth[None, :, :], axis=2).min(axis=0)


@pytest.mark.parametrize("pose", POSES)
def test_finds_the_empty_board(pose):
    quad = vision.find_board_quad(synthetic.render(*pose))
    assert quad is not None
    assert corner_errors(quad, *pose).max() < CORNER_TOLERANCE_PX


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("marks", MARKED)
def test_marks_do_not_move_the_board(pose, marks):
    """The board is found in the same place whatever is drawn on it."""
    empty = vision.find_board_quad(synthetic.render(*pose))
    marked = vision.find_board_quad(synthetic.render(*pose, marks))
    assert marked is not None
    assert np.abs(np.sort(marked, axis=0) - np.sort(empty, axis=0)).max() < 0.5


@pytest.mark.parametrize("pose", POSES)
def test_cells_are_numbered_from_the_far_left(pose):
    """From image to cell centers in base_link, as board_detector does it, on a full board."""
    quad_px = vision.find_board_quad(synthetic.render(*pose, "XOXOXOOXO"))
    corners = synthetic.to_base(quad_px)
    order, yaw = vision.order_corners(corners)
    assert abs(vision.wrap_quarter_turn(yaw - pose[2])) < math.radians(1.0)
    # Every cell center must be where that cell really is
    for cell in range(9):
        truth = synthetic.board_to_base(synthetic.cell_local(cell), pose[0], pose[1],
                                        synthetic.wrap_quarter_turn(pose[2]))
        assert np.linalg.norm(vision.cell_center(corners[order], cell) - truth) < CELL_TOLERANCE_M


def detected_corners_px(image):
    """The board's pixel corners in far-left, far-right, near-right, near-left order, as board_detector gets them."""
    quad_px = vision.find_board_quad(image)
    order, _ = vision.order_corners(synthetic.to_base(quad_px))
    return quad_px[order]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("marks", MARKED + [".........", "O........", "........X", ".X.O.O.X."])
def test_reads_the_board(pose, marks):
    image = synthetic.render(*pose, marks)
    assert vision.read_board(image, detected_corners_px(image)) == marks


@pytest.mark.parametrize("pose", POSES)
def test_reads_the_board_with_corners_off_by_two_pixels(pose):
    """A small error in the board's corners does not change what is read."""
    marks = "XO.OX.O.X"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    # Push every corner 2 pixels outward, then 2 pixels inward
    for shift in (2.0, -2.0):
        shifted = corners + shift * np.sign(corners - corners.mean(axis=0))
        assert vision.read_board(image, shifted) == marks


@pytest.mark.parametrize("brightness", [0.6, 0.8])
def test_reads_the_board_in_shadow(brightness):
    """Marks keep their hue in a darker image, so they are still read (given the board's corners)."""
    pose, marks = POSES[1], "XOXOXOOXO"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    darker = (image * brightness).astype(np.uint8)
    assert vision.read_board(darker, corners) == marks


def test_a_cell_takes_the_color_it_has_more_of():
    assert vision.classify_cells([(0.0, 0.0), (0.3, 0.0), (0.0, 0.3), (0.05, 0.05), (0.2, 0.3)] + [(0.0, 0.0)] * 4) \
        == ".OX.X...."


def test_no_board_in_view():
    """A board off the edge of the image is not reported."""
    assert vision.find_board_quad(synthetic.render(2.0, 0.0, 0.0)) is None

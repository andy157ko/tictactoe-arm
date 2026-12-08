"""Tests of vision.py on drawn camera images (synthetic.py). No ROS or Gazebo needed.

    cd ros2_ws/src/tictactoe && python3 -m pytest test

Needs only NumPy, OpenCV, and pytest, so it also runs outside the container.
"""

import math

import cv2
import numpy as np
import pytest

import synthetic
from tictactoe import strokes, vision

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


def board_detection(x, y, yaw, start=0):
    """Corners of a board as find_board_quad would give them: around the board, starting anywhere. (base_link, pixels)"""
    half = synthetic.BOARD_SIZE / 2
    local = np.roll([(half, half), (half, -half), (-half, -half), (-half, half)], start, axis=0)
    corners = synthetic.board_to_base(local, x, y, yaw)
    return corners, synthetic.to_pixels(corners)


def test_lock_keeps_the_average_of_agreeing_detections():
    lock = vision.BoardLock(frames=3)
    # The same board seen three times, 1 mm apart, with its corners listed from a different start each time
    for i, shift in enumerate((-0.001, 0.0, 0.001)):
        assert not lock.locked
        lock.add(*board_detection(0.30 + shift, 0.05, 0.2, start=i))
    assert lock.locked
    truth, truth_px = board_detection(0.30, 0.05, 0.2)
    assert np.allclose(lock.corners_base, truth, atol=1e-9)        # far-left first: already in order
    assert np.allclose(lock.corners_px, truth_px, atol=1e-6)
    assert abs(vision.board_yaw(lock.corners_base) - 0.2) < 1e-9


def test_lock_keeps_the_numbering_of_a_board_near_45_degrees():
    """Either side of 45 degrees order_corners numbers the cells differently; the lock keeps the first numbering."""
    below, above = math.radians(44.9), math.radians(45.1)
    first, _ = vision.order_corners(board_detection(0.32, 0.0, below)[0])
    second, _ = vision.order_corners(board_detection(0.32, 0.0, above)[0])
    assert first != second
    lock = vision.BoardLock(frames=4)
    for yaw in (below, above, below, above):
        lock.add(*board_detection(0.32, 0.0, yaw))
    assert lock.locked
    expected = board_detection(0.32, 0.0, math.radians(45.0))[0][first]
    assert np.allclose(lock.corners_base, expected, atol=1e-9)


def test_lock_starts_again_when_the_board_is_somewhere_else():
    lock = vision.BoardLock(frames=3)
    lock.add(*board_detection(0.30, 0.0, 0.0))
    lock.add(*board_detection(0.30, 0.0, 0.0))
    lock.add(*board_detection(0.35, 0.0, 0.0))          # moved 5 cm: not the same board position
    assert not lock.locked and lock.count == 1
    lock.add(*board_detection(0.35, 0.0, 0.0))
    lock.add(*board_detection(0.35, 0.0, 0.0))
    assert lock.locked
    assert np.allclose(lock.corners_base.mean(axis=0), (0.35, 0.0))


def test_lock_ignores_detections_once_locked_until_reset():
    lock = vision.BoardLock(frames=1)
    lock.add(*board_detection(0.30, 0.0, 0.0))
    locked = lock.corners_base.copy()
    lock.add(*board_detection(0.36, 0.1, 0.5))
    assert np.array_equal(lock.corners_base, locked)
    lock.reset()
    assert not lock.locked and lock.count == 0
    lock.add(*board_detection(0.36, 0.1, 0.5))
    assert np.allclose(lock.corners_base.mean(axis=0), (0.36, 0.1))


@pytest.mark.parametrize("pose", POSES)
def test_locked_corners_read_the_board(pose):
    """The whole path on images: lock the board while it is empty, then read marks with the locked corners."""
    lock = vision.BoardLock()
    empty = synthetic.render(*pose)
    # Lock on the empty board, as at the start of a game
    while not lock.locked:
        quad_px = vision.find_board_quad(empty)
        lock.add(synthetic.to_base(quad_px), quad_px)
    assert abs(vision.wrap_quarter_turn(vision.board_yaw(lock.corners_base) - pose[2])) < math.radians(1.0)
    marks = "XO.OX.O.X"
    assert vision.read_board(synthetic.render(*pose, marks), lock.corners_px) == marks


ARM_RGB = (40, 40, 45)           # the arm is dark gray


def draw_arm(image, tip_px, width_px=40):
    """A copy of the image with a dark bar from the bottom edge (where the arm's base is) up to tip_px."""
    out = image.copy()
    u, v = (int(round(c)) for c in tip_px)
    cv2.line(out, (synthetic.IMAGE_WIDTH // 2, synthetic.IMAGE_HEIGHT - 1), (u, v), ARM_RGB, width_px)
    return out


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("cell", [0, 4, 8])
def test_no_reading_with_the_arm_over_a_cell(pose, cell):
    marks = "XO.OX.O.X"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    blocked = draw_arm(image, synthetic.cell_center_px(*pose, cell))
    assert cell in vision.covered_cells(vision.warp_board(blocked, corners))
    assert vision.read_board(blocked, corners) is None
    assert vision.read_board(image, corners) == marks              # and the same board is read once the arm is gone


@pytest.mark.parametrize("pose", POSES)
def test_no_cell_is_covered_on_a_clear_board(pose):
    image = synthetic.render(*pose, "XOXOXOOXO")
    assert vision.covered_cells(vision.warp_board(image, detected_corners_px(image))) == []


def test_the_table_is_not_read_as_a_board():
    """Corners that are not on the board (it moved after it was locked) give no reading."""
    image = synthetic.render(0.30, 0.0, 0.0, "XOXOXOOXO")
    elsewhere = synthetic.board_corners_px(0.34, 0.20, 0.0)
    assert vision.read_board(image, elsewhere) is None


def test_lock_rejects_a_board_of_the_wrong_size():
    lock = vision.BoardLock(frames=2, side=synthetic.BOARD_SIZE)
    corners, pixels = board_detection(0.30, 0.0, 0.3)
    center = corners.mean(axis=0)
    lock.add(corners, pixels)
    assert lock.count == 1
    # A blob two thirds of the board's size (part of the board hidden) is thrown away and the count starts again
    lock.add(center + (corners - center) * 2 / 3, pixels)
    assert lock.count == 0 and not lock.locked
    lock.add(corners, pixels)
    lock.add(corners, pixels)
    assert lock.locked


def test_lock_accepts_the_detected_size_of_a_real_board():
    """The corners found in an image are a millimeter or two inside the true ones; that must still pass."""
    lock = vision.BoardLock(frames=1, side=synthetic.BOARD_SIZE)
    quad_px = vision.find_board_quad(synthetic.render(*POSES[1]))
    assert lock.add(synthetic.to_base(quad_px), quad_px)


def test_a_reading_counts_after_three_in_a_row():
    stable = vision.StableReading(frames=3)
    assert stable.add("....O....") is None
    assert stable.add("....O....") is None
    assert stable.add("....O....") == "....O...."
    # One odd reading, or none, changes nothing
    assert stable.add("X...O....") == "....O...."
    assert stable.add(None) == "....O...."
    # A new reading must itself be seen three times in a row, and an interruption starts its count again
    assert stable.add("X...O....") == "....O...."
    assert stable.add("X...O....") == "....O...."
    assert stable.add(None) == "....O...."
    assert stable.add("X...O....") == "....O...."
    assert stable.add("X...O....") == "....O...."
    assert stable.add("X...O....") == "X...O...."


def test_debug_image_shows_the_reading():
    pose, marks = POSES[1], "XO.OX.O.X"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    plain = vision.draw_board(image, corners)
    with_reading = vision.draw_board(image, corners, marks)
    covered = vision.draw_board(image, corners, None)
    # Same size as the camera image, the camera image is left alone, and each kind of reading changes the picture
    assert plain.shape == with_reading.shape == covered.shape == image.shape
    assert np.array_equal(image, synthetic.render(*pose, marks))
    assert not np.array_equal(plain, with_reading) and not np.array_equal(plain, covered)


O_DRAW_RADIUS = synthetic.O_RADIUS - synthetic.MARK_LINE_WIDTH / 2     # world.O_DRAW_RADIUS


def drawn_o(pose, cell, segments_drawn=strokes.CIRCLE_SEGMENTS):
    """Ink strips for an O the arm drew in a cell (or only its first segments), for synthetic.render()."""
    center = synthetic.board_to_base(synthetic.cell_local(cell), pose[0], pose[1], synthetic.wrap_quarter_turn(pose[2]))
    points = strokes.circle_points(center, O_DRAW_RADIUS, start_angle=math.atan2(-center[1], -center[0]))
    return [(start, end, synthetic.O_RGB) for start, end in list(zip(points, points[1:]))[:segments_drawn]]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("cell", [0, 4, 5, 8])
def test_an_o_drawn_by_the_arm_is_read_as_an_o(pose, cell):
    """The ring of straight ink strips the arm leaves reads the same as the round O model."""
    marks = "X.......X" if cell not in (0, 8) else "..X.X...."
    image = synthetic.render(*pose, marks, ink=drawn_o(pose, cell))
    expected = marks[:cell] + "O" + marks[cell + 1:]
    assert vision.read_board(image, detected_corners_px(image)) == expected


def test_a_drawn_o_looks_like_the_o_model_to_the_camera():
    """Nearly the same amount of blue in the cell either way, so one threshold serves both."""
    pose = POSES[0]
    model = synthetic.render(*pose, "....O....")
    drawn = synthetic.render(*pose, ink=drawn_o(pose, 4))
    corners = detected_corners_px(model)
    blue_model = vision.cell_color_fractions(vision.warp_board(model, corners))[4, 0]
    blue_drawn = vision.cell_color_fractions(vision.warp_board(drawn, corners))[4, 0]
    assert blue_drawn == pytest.approx(blue_model, abs=0.05)


def drawn_x(pose, cell):
    """ink for an x the arm drew, aimed off the detected cells."""
    corners = synthetic.to_base(detected_corners_px(synthetic.render(*pose)))
    cells = [vision.cell_center(corners, c) for c in range(9)]
    axes = strokes.board_axes(cells)
    return [(start, end, synthetic.X_RGB)
            for start, end in strokes.x_strokes(cells[cell], synthetic.X_HALF_SIZE, *axes)]


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("cell", [0, 4, 5, 8])
def test_an_x_drawn_by_the_arm_is_read_as_an_x(pose, cell):
    """the arm's two strokes read as an x."""
    marks = "O.......O" if cell not in (0, 8) else "..O.O...."
    image = synthetic.render(*pose, marks, ink=drawn_x(pose, cell))
    expected = marks[:cell] + "X" + marks[cell + 1:]
    assert vision.read_board(image, detected_corners_px(image)) == expected


def test_a_drawn_x_looks_like_the_x_model_to_the_camera():
    """about as much red as the x model."""
    pose = POSES[1]
    model = synthetic.render(*pose, "....X....")
    drawn = synthetic.render(*pose, ink=drawn_x(pose, 4))
    corners = detected_corners_px(model)
    red_model = vision.cell_color_fractions(vision.warp_board(model, corners))[4, 1]
    red_drawn = vision.cell_color_fractions(vision.warp_board(drawn, corners))[4, 1]
    assert red_drawn == pytest.approx(red_model, abs=0.05)


def test_the_board_is_still_found_with_a_drawn_o():
    pose = POSES[2]
    empty = vision.find_board_quad(synthetic.render(*pose))
    drawn = vision.find_board_quad(synthetic.render(*pose, ink=drawn_o(pose, 0) + drawn_o(pose, 8)))
    assert np.abs(np.sort(drawn, axis=0) - np.sort(empty, axis=0)).max() < 0.5


@pytest.mark.parametrize("pose", POSES)
def test_a_game_of_moves_drawn_where_the_camera_says(pose):
    """The whole loop, several moves running: find the board, draw each O at the detected center of its cell, read it back."""
    corners_px = detected_corners_px(synthetic.render(*pose))
    corners = synthetic.to_base(corners_px)          # ordered like corners_px
    ink, expected = [], list(".........")
    for cell in (4, 0, 8, 2, 6, 5):
        center = vision.cell_center(corners, cell)
        points = strokes.circle_points(center, O_DRAW_RADIUS, start_angle=math.atan2(-center[1], -center[0]))
        ink += [(start, end, synthetic.O_RGB) for start, end in zip(points, points[1:])]
        expected[cell] = "O"
        # The board is locked, so every reading uses the corners found before the first move
        assert vision.read_board(synthetic.render(*pose, ink=ink), corners_px) == "".join(expected)



# The arm as Gazebo really shows it: white like the board, holding a blue marker
WHITE_ARM_RGB = (225, 225, 225)
PEN_RGB = (0, 55, 162)
ARM_DEPTH = 0.45                 # the arm is about 30 cm above the board


def clear_depth():
    """The depth image of a clear table: the board's surface everywhere (the table is 3 mm farther, which does not matter)."""
    return np.full((synthetic.IMAGE_HEIGHT, synthetic.IMAGE_WIDTH), synthetic.CAMERA_TO_BOARD, np.float32)


def white_arm_over(image, depth, target_px):
    """The image and depth with a white arm reaching from the bottom of the image to target_px, its blue marker at the end."""
    image, depth = image.copy(), depth.copy()
    u, v = (int(round(c)) for c in target_px)
    base = (synthetic.IMAGE_WIDTH // 2, synthetic.IMAGE_HEIGHT - 1)
    cv2.line(image, base, (u, v), WHITE_ARM_RGB, 60)
    cv2.line(depth, base, (u, v), ARM_DEPTH, 60)
    cv2.rectangle(image, (u - 12, v - 8), (u + 12, v + 8), PEN_RGB, -1)
    return image, depth


@pytest.mark.parametrize("pose", POSES)
@pytest.mark.parametrize("cell", [0, 4, 8])
def test_depth_catches_the_white_arm_that_colors_miss(pose, cell):
    marks = "XO.OX.O.X"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    surface = vision.board_depth(clear_depth(), corners)
    assert surface == pytest.approx(synthetic.CAMERA_TO_BOARD)
    blocked, blocked_depth = white_arm_over(image, clear_depth(), synthetic.cell_center_px(*pose, cell))
    # By its colors the arm looks like board and marker ink, so a wrong board is read
    assert vision.read_board(blocked, corners) not in (None, marks)
    assert vision.read_board(blocked, corners, blocked_depth, surface) is None
    # With the arm gone the same board is read again
    assert vision.read_board(image, corners, clear_depth(), surface) == marks


def test_marks_and_a_slightly_uneven_board_are_not_in_the_way():
    pose, marks = POSES[3], "XOXOXOOXO"
    image = synthetic.render(*pose, marks)
    corners = detected_corners_px(image)
    depth = clear_depth()
    depth[::2] -= 0.005                      # 5 mm of depth error on half the rows
    assert vision.fraction_above_board(depth, corners, synthetic.CAMERA_TO_BOARD) == 0.0
    assert vision.read_board(image, corners, depth, synthetic.CAMERA_TO_BOARD) == marks


def test_no_depth_over_the_board_counts_as_blocked():
    pose = POSES[0]
    image = synthetic.render(*pose)
    corners = detected_corners_px(image)
    depth = clear_depth()
    u, v = (int(round(c)) for c in synthetic.cell_center_px(*pose, 4))
    depth[v - 10:v + 10, u - 10:u + 10] = np.nan
    assert vision.read_board(image, corners, depth, synthetic.CAMERA_TO_BOARD) is None
    assert vision.board_depth(np.full_like(depth, np.nan), corners) is None

"""Tests of world.py: cell positions, mark models, and board placement.

world.py needs the course's whiteboard_setup package, so these run in the
Kinova container and are skipped anywhere else.
"""

import math
import random
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import synthetic
from tictactoe import strokes

pytest.importorskip("whiteboard_setup")
from tictactoe import world  # noqa: E402  (after the skip)


def test_drawn_images_use_the_real_sizes():
    """synthetic.py copies its numbers from world.py; they must stay the same."""
    assert synthetic.BOARD_SIZE == world.BOARD_SIZE
    assert synthetic.GRID_LINE_WIDTH == world.GRID_LINE_WIDTH
    assert synthetic.X_HALF_SIZE == world.X_HALF_SIZE
    assert synthetic.MARK_LINE_WIDTH == world.MARK_LINE_WIDTH
    assert synthetic.O_RADIUS == world.O_RADIUS
    assert (synthetic.IMAGE_WIDTH, synthetic.IMAGE_HEIGHT) == (world.CAMERA_WIDTH, world.CAMERA_HEIGHT)
    assert (synthetic.CAMERA_X, synthetic.CAMERA_Y) == (world.CAMERA_X, world.CAMERA_Y)
    assert synthetic.CAMERA_TO_BOARD == pytest.approx(world.CAMERA_Z - world.BOARD_TOP_Z)
    assert synthetic.FOCAL_PX == pytest.approx((world.CAMERA_WIDTH / 2) / math.tan(world.CAMERA_HFOV / 2))


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.7, math.radians(44.0), math.radians(100.0), math.radians(-170.0)])
def test_cells_are_numbered_like_the_detector(yaw):
    """place_mark (world.cell_center) and the detector (vision) must mean the same cell by the same number."""
    x, y = 0.31, 0.04
    for cell in range(9):
        expected = synthetic.board_to_base(synthetic.cell_local(cell), x, y, synthetic.wrap_quarter_turn(yaw))
        assert np.allclose(world.cell_center(x, y, yaw, cell), expected, atol=1e-12)


def test_cell_0_is_far_left_and_cell_8_is_near_right():
    assert world.cell_center(0.30, 0.0, 0.0, 0) == pytest.approx((0.36, 0.06))
    assert world.cell_center(0.30, 0.0, 0.0, 4) == pytest.approx((0.30, 0.0))
    assert world.cell_center(0.30, 0.0, 0.0, 8) == pytest.approx((0.24, -0.06))


@pytest.mark.parametrize("mark", ["O", "X"])
def test_mark_model(mark):
    model = ET.fromstring(world.mark_sdf(mark, 7)).find("model")
    assert model.get("name") == world.mark_model_name(7) == "ttt_mark_7"
    assert model.find("static").text == "true"
    assert model.findall("link/collision") == []          # a mark must not push the arm or the board
    visuals = model.findall("link/visual")
    assert len(visuals) == 2
    # Every part lies on the board's surface and the whole mark is under 1 mm tall
    for visual in visuals:
        z = float(visual.find("pose").text.split()[2])
        shape = visual.find("geometry")[0]
        height = float(shape.find("length").text) if shape.tag == "cylinder" else float(shape.find("size").text.split()[2])
        assert z - height / 2 >= -1e-12
        assert z + height / 2 < 0.001


def test_marks_fit_inside_a_cell():
    clear = world.CELL_SIZE / 2 - world.GRID_LINE_WIDTH / 2
    assert world.O_RADIUS < clear
    assert world.X_HALF_SIZE + world.MARK_LINE_WIDTH < clear


def test_unknown_mark_is_refused():
    with pytest.raises(ValueError):
        world.mark_sdf("Z", 0)


def test_random_boards_are_reachable_and_in_the_camera_image():
    rng = random.Random(0)
    for _ in range(200):
        x, y, yaw = world.random_board_pose(rng)
        assert world.board_pose_ok(x, y, yaw)
        corners = synthetic.to_pixels(world.board_corners(x, y, yaw))
        assert (corners[:, 0] > 5).all() and (corners[:, 0] < world.CAMERA_WIDTH - 5).all()
        assert (corners[:, 1] > 5).all() and (corners[:, 1] < world.CAMERA_HEIGHT - 5).all()


def test_the_arm_can_reach_every_o_it_might_draw():
    """Every point of an O in any cell of a randomly placed board is in the area the reach test covered."""
    rng = random.Random(1)
    slack = 0.001        # the reach limits were checked at the X's corners; the ring between them bulges under 1 mm past
    for _ in range(200):
        x, y, yaw = world.random_board_pose(rng)
        for cell in range(9):
            for px, py in strokes.circle_points(world.cell_center(x, y, yaw, cell), world.O_DRAW_RADIUS):
                assert world.REACH_MIN_RADIUS - slack <= math.hypot(px, py) <= world.REACH_MAX_RADIUS + slack
                assert abs(math.atan2(py, px)) <= world.REACH_MAX_ANGLE + slack / world.REACH_MIN_RADIUS


def test_camera_sees_the_board_area_but_not_the_parked_arm():
    # Every place the board can be is in view
    rng = random.Random(4)
    for _ in range(50):
        x, y, _ = world.random_board_pose(rng)
        assert world.camera_sees(x, y, world.BOARD_TOP_Z)
    # Parked, the arm stands straight up above its base: a column about 5 cm
    # around the base's axis, from the base (z = 0) to well above the camera
    for z in np.arange(0.0, 1.3, 0.05):
        for angle in np.arange(0.0, 2 * math.pi, math.pi / 8):
            assert not world.camera_sees(0.05 * math.cos(angle), 0.05 * math.sin(angle), z)
    # Nothing above the lens is in view
    assert not world.camera_sees(world.CAMERA_X, world.CAMERA_Y, world.CAMERA_Z + 0.1)


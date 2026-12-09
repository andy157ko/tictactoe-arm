"""Tests of strokes.py, the pen's paths. No ROS needed."""

import math

import pytest

from tictactoe import strokes

CENTER = (0.31, -0.04)
RADIUS = 0.017


def test_circle_is_closed_and_has_one_point_per_segment():
    points = strokes.circle_points(CENTER, RADIUS, segments=20)
    assert len(points) == 21
    assert points[-1] == points[0]


def test_every_point_is_on_the_circle():
    for x, y in strokes.circle_points(CENTER, RADIUS):
        assert math.hypot(x - CENTER[0], y - CENTER[1]) == pytest.approx(RADIUS)


def test_points_are_evenly_spaced_and_counterclockwise():
    segments = 16
    points = strokes.circle_points(CENTER, RADIUS, segments=segments)
    step = 2 * RADIUS * math.sin(math.pi / segments)
    # Each move is the same length and turns the same way: left, seen from above
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        assert math.hypot(x1 - x0, y1 - y0) == pytest.approx(step)
        cross = (x0 - CENTER[0]) * (y1 - CENTER[1]) - (y0 - CENTER[1]) * (x1 - CENTER[0])
        assert cross > 0


def test_circle_starts_at_the_start_angle():
    x, y = strokes.circle_points(CENTER, RADIUS)[0]
    assert (x, y) == pytest.approx((CENTER[0] + RADIUS, CENTER[1]))                 # +x by default
    x, y = strokes.circle_points(CENTER, RADIUS, start_angle=math.pi)[0]
    assert (x, y) == pytest.approx((CENTER[0] - RADIUS, CENTER[1]))


def test_default_circle_is_round_enough():
    """The straight moves cut inside the true circle by well under the pen line's width."""
    inside = RADIUS * (1 - math.cos(math.pi / strokes.CIRCLE_SEGMENTS))
    assert inside < 0.0005


@pytest.mark.parametrize("radius, segments", [(0.017, 2), (0.0, 20), (-0.01, 20)])
def test_bad_circles_are_refused(radius, segments):
    with pytest.raises(ValueError):
        strokes.circle_points(CENTER, radius, segments=segments)


CELL = 0.06
HALF = 0.018


def grid_cells(center, yaw):
    """9 cell centers for a board at center, turned by yaw."""
    cells = []
    for cell in range(9):
        row, column = divmod(cell, 3)
        local_x, local_y = (1 - row) * CELL, (1 - column) * CELL
        cells.append((center[0] + math.cos(yaw) * local_x - math.sin(yaw) * local_y,
                       center[1] + math.sin(yaw) * local_x + math.cos(yaw) * local_y))
    return cells


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.6, math.radians(44.0)])
def test_board_axes_point_far_and_left(yaw):
    far, left = strokes.board_axes(grid_cells((0.33, 0.05), yaw))
    assert far == pytest.approx((math.cos(yaw), math.sin(yaw)))
    assert left == pytest.approx((-math.sin(yaw), math.cos(yaw)))


def test_x_on_a_square_board():
    """square board: ends are the center +- half in x and y."""
    center = (0.30, 0.06)
    ends = [end for stroke in strokes.x_strokes(center, HALF, (1.0, 0.0), (0.0, 1.0)) for end in stroke]
    expected = [(0.30 + sx * HALF, 0.06 + sy * HALF) for sx in (1, -1) for sy in (1, -1)]
    # approx can't compare a list of (x, y) pairs, so compare the flat list of numbers
    flat = [value for end in sorted(ends) for value in end]
    assert flat == pytest.approx([value for end in sorted(expected) for value in end])


@pytest.mark.parametrize("yaw", [0.0, 0.3, -0.6, math.radians(44.0)])
@pytest.mark.parametrize("cell", [0, 4, 8])
def test_x_strokes_cross_at_the_center_along_the_diagonals(yaw, cell):
    cells = grid_cells((0.33, -0.05), yaw)
    axes = strokes.board_axes(cells)
    center = cells[cell]
    (a0, a1), (b0, b1) = strokes.x_strokes(center, HALF, *axes)
    for start, end in ((a0, a1), (b0, b1)):
        assert ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2) == pytest.approx(center)
        assert math.hypot(end[0] - start[0], end[1] - start[1]) == pytest.approx(2 * math.sqrt(2) * HALF)
        # at 45 degrees to the edges, a stroke covers exactly 2 * half along the far axis
        along = abs((end[0] - start[0]) * axes[0][0] + (end[1] - start[1]) * axes[0][1])
        assert along == pytest.approx(2 * HALF)
    dot = (a1[0] - a0[0]) * (b1[0] - b0[0]) + (a1[1] - a0[1]) * (b1[1] - b0[1])
    assert dot == pytest.approx(0.0, abs=1e-12)


def test_x_strokes_start_near_the_arm():
    (a0, a1), (b0, b1) = strokes.x_strokes((0.35, 0.10), HALF, (1.0, 0.0), (0.0, 1.0))
    assert math.hypot(*a0) < math.hypot(*a1)
    assert math.hypot(*b0) < math.hypot(*b1)
    assert math.hypot(*a0) <= math.hypot(*b0)


def test_split_line_makes_equal_pieces():
    points = strokes.split_line((0.30, 0.0), (0.34, 0.02), pieces=4)
    assert len(points) == 5
    assert points[0] == (0.30, 0.0) and points[-1] == pytest.approx((0.34, 0.02))
    assert points[2] == pytest.approx((0.32, 0.01))


def test_split_line_in_one_piece_is_the_line():
    assert strokes.split_line((0.30, 0.0), (0.34, 0.02), pieces=1) == [(0.30, 0.0), (0.34, 0.02)]


def test_split_line_needs_a_piece():
    with pytest.raises(ValueError):
        strokes.split_line((0.30, 0.0), (0.34, 0.02), pieces=0)

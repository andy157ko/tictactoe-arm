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

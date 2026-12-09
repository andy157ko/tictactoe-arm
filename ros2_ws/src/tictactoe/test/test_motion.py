"""Tests of motion.py's drawing with a stand-in for MoveIt: which moves are asked for, in which order.

They need the MoveIt and course packages to import motion.py, so they run in the
Kinova container. They do not move the arm.
"""

import logging
import math

import pytest

pytest.importorskip("pymoveit2")
pytest.importorskip("whiteboard_setup")
from tictactoe import motion, world  # noqa: E402  (after the skips)

LOGGER = logging.getLogger("test_motion")
CENTER = (0.31, 0.05)


class FakeMoveIt:
    """Records every move asked of it. The move numbered fail_at (from 0), if any, cannot be planned."""

    def __init__(self, fail_at=None):
        self.moves = []          # (tip x, tip y, tip z, cartesian)
        self.fail_at = fail_at

    def plan(self, position=None, quat_xyzw=None, cartesian=False, cartesian_fraction_threshold=0.0,
             joint_positions=None):
        # A move to joint angles, as park() asks for
        if joint_positions is not None:
            self.moves.append(tuple(joint_positions))
            return None if len(self.moves) - 1 == self.fail_at else "trajectory"
        assert tuple(quat_xyzw) == motion.PEN_DOWN_QUAT          # the marker always points straight down
        assert cartesian_fraction_threshold == (1.0 if cartesian else 0.0)
        x, y, z = position
        self.moves.append((x, y, z - motion.MARKER_LENGTH, cartesian))
        return None if len(self.moves) - 1 == self.fail_at else "trajectory"

    def execute(self, trajectory):
        pass

    def wait_until_executed(self):
        return True


def test_draw_o_moves():
    moveit2, inked = FakeMoveIt(), []
    motion.draw_o(moveit2, LOGGER, CENTER, on_segment=lambda start, end: inked.append((start, end)))
    moves = moveit2.moves
    segments = motion.strokes.CIRCLE_SEGMENTS
    assert len(moves) == segments + 3
    # Above the start with a free move, straight down, around the ring with the pen down, straight up
    assert moves[0][2:] == (pytest.approx(motion.PEN_UP_Z), False)
    assert moves[1][:2] == pytest.approx(moves[0][:2])
    for x, y, z, cartesian in moves[1:-1]:
        assert z == pytest.approx(motion.PEN_DOWN_Z) and cartesian
        assert math.hypot(x - CENTER[0], y - CENTER[1]) == pytest.approx(world.O_DRAW_RADIUS)
    assert moves[-1][2:] == (pytest.approx(motion.PEN_UP_Z), True)
    assert moves[-1][:2] == pytest.approx(moves[1][:2])              # the ring ends where it began
    # Ink for every segment, end to end, in the order drawn
    assert len(inked) == segments
    for (_, end), (next_start, _) in zip(inked, inked[1:]):
        assert end == next_start
    assert inked[0][0] == pytest.approx(moves[1][:2]) and inked[-1][1] == pytest.approx(moves[1][:2])


def test_draw_o_starts_nearest_the_arm():
    moveit2 = FakeMoveIt()
    motion.draw_o(moveit2, LOGGER, CENTER)
    start = moveit2.moves[1][:2]
    assert math.hypot(*start) == pytest.approx(math.hypot(*CENTER) - world.O_DRAW_RADIUS)


def test_pen_is_lifted_when_a_move_fails():
    """The 6th move with the pen down fails: the O stops there, with ink only for what was drawn, and the pen lifts."""
    moveit2, inked = FakeMoveIt(fail_at=7), []
    with pytest.raises(RuntimeError):
        motion.draw_o(moveit2, LOGGER, CENTER, on_segment=lambda start, end: inked.append((start, end)))
    assert len(inked) == 5
    x, y, z, cartesian = moveit2.moves[-1]
    assert z == pytest.approx(motion.PEN_UP_Z)
    assert (x, y) == pytest.approx(inked[-1][1])                     # lifted from where the tip stopped
    assert len(moveit2.moves) == 9                                   # nothing more was tried after lifting


def test_no_ink_when_the_arm_cannot_get_there():
    moveit2, inked = FakeMoveIt(fail_at=0), []
    with pytest.raises(RuntimeError):
        motion.draw_o(moveit2, LOGGER, CENTER, on_segment=lambda start, end: inked.append((start, end)))
    assert inked == [] and len(moveit2.moves) == 1


SQUARE_AXES = ((1.0, 0.0), (0.0, 1.0))          # board lined up with the arm: far = +x, left = +y


def test_draw_x_moves():
    moveit2, inked = FakeMoveIt(), []
    motion.draw_x(moveit2, LOGGER, CENTER, SQUARE_AXES, on_segment=lambda start, end: inked.append((start, end)))
    moves = moveit2.moves
    pieces = motion.strokes.X_STROKE_PIECES
    per_stroke = pieces + 3                  # above, down, the pieces, up
    assert len(moves) == 2 * per_stroke
    ends = []
    for stroke_moves in (moves[:per_stroke], moves[per_stroke:]):
        above, down, *along, up = stroke_moves
        assert above[2:] == (pytest.approx(motion.PEN_UP_Z), False)
        assert down[:2] == pytest.approx(above[:2]) and down[2:] == (pytest.approx(motion.PEN_DOWN_Z), True)
        assert all(move[2:] == (pytest.approx(motion.PEN_DOWN_Z), True) for move in along)
        assert up[:2] == pytest.approx(along[-1][:2]) and up[2:] == (pytest.approx(motion.PEN_UP_Z), True)
        # the pieces are equal steps along one straight line
        path = [down[:2]] + [move[:2] for move in along]
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
        assert all(step == pytest.approx(steps[0]) for step in steps)
        ends += [path[0], path[-1]]
    half = world.X_HALF_SIZE
    expected = sorted((CENTER[0] + sx * half, CENTER[1] + sy * half) for sx in (1, -1) for sy in (1, -1))
    # approx can't compare a list of (x, y) pairs, so compare the flat list of numbers
    assert [v for end in sorted(ends) for v in end] == pytest.approx([v for end in expected for v in end])
    # ink for every piece, in the order drawn
    drawn = [move[:2] for move in moves if move[2] == pytest.approx(motion.PEN_DOWN_Z)]
    expected_ink = [(drawn[i], drawn[i + 1]) for stroke in (0, 1)
                    for i in range(stroke * (pieces + 1), stroke * (pieces + 1) + pieces)]
    assert len(inked) == 2 * pieces
    assert [v for seg in inked for p in seg for v in p] == pytest.approx([v for seg in expected_ink for p in seg for v in p])


def _distance_to_segment(point, a, b):
    (px, py), (ax, ay), (bx, by) = point, a, b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def test_draw_x_stays_on_the_reachable_strokes():
    board_x, board_y, yaw = 0.33, -0.08, 0.4
    cells = [world.cell_center(board_x, board_y, yaw, cell) for cell in range(9)]
    axes = motion.strokes.board_axes(cells)
    checked = world.x_stroke_points(board_x, board_y, yaw)
    diagonal = 2 * math.sqrt(2) * world.X_HALF_SIZE
    # board placement only checked these stroke ends for reach, so the arm should stay on the lines between them
    strokes_checked = [(p, q) for p in checked for q in checked if abs(math.dist(p, q) - diagonal) < 1e-9]
    for cell in range(9):
        moveit2 = FakeMoveIt()
        motion.draw_x(moveit2, LOGGER, cells[cell], axes)
        for x, y, z, _ in moveit2.moves:
            assert min(_distance_to_segment((x, y), p, q) for p, q in strokes_checked) < 1e-9


def test_x_stops_after_a_failed_stroke():
    """first stroke fails: pen lifts, second stroke never tried."""
    moveit2, inked = FakeMoveIt(fail_at=2), []
    with pytest.raises(RuntimeError):
        motion.draw_x(moveit2, LOGGER, CENTER, SQUARE_AXES, on_segment=lambda start, end: inked.append((start, end)))
    assert inked == []
    assert len(moveit2.moves) == 4
    assert moveit2.moves[-1][2] == pytest.approx(motion.PEN_UP_Z)


def test_park_goes_to_the_park_joints():
    moveit2 = FakeMoveIt()
    motion.park(moveit2, LOGGER)
    assert moveit2.moves == [motion.PARK_JOINTS]
    assert len(motion.PARK_JOINTS) == len(motion.JOINT_NAMES)


def test_park_reports_a_failed_move():
    with pytest.raises(RuntimeError):
        motion.park(FakeMoveIt(fail_at=0), LOGGER)

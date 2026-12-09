"""tests for robot_move.py. need ros, so run them in the container."""

import logging
import math

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("pymoveit2")
pytest.importorskip("whiteboard_setup")
from tictactoe import robot_move, world  # noqa: E402  (after the skips)
from tictactoe import gazebo as gazebo_module  # noqa: E402

LOGGER = logging.getLogger("test_robot_move")
STATE = "XO......."


class FakeBoard:
    """fake boardclient."""

    POSE = (0.33, -0.05, 0.3)

    def __init__(self, reads_mark=True):
        self.reads_mark = reads_mark
        self.waited_for = None
        self.cells = [world.cell_center(*self.POSE, cell) for cell in range(9)]
        self.state = STATE

    def cell_center(self, cell):
        return self.cells[cell]

    def wait_for_mark(self, cell, mark):
        self.waited_for = (cell, mark)
        return self.reads_mark


@pytest.mark.parametrize("args, cell", [([], None), (["4"], 4), (["0"], 0), (["8"], 8)])
def test_command_line(args, cell):
    assert robot_move.parse_args(args) == cell


@pytest.mark.parametrize("args", [["9"], ["x"], ["4", "X"], ["-1"]])
def test_bad_command_line_is_refused(args):
    with pytest.raises(ValueError, match="Usage"):
        robot_move.parse_args(args)


@pytest.mark.parametrize("reads_mark", [True, False])
def test_a_move_draws_parks_then_checks(monkeypatch, reads_mark):
    steps = []
    monkeypatch.setattr(robot_move.motion, "draw_x",
                        lambda moveit2, logger, center, axes, on_segment: steps.append(("draw", center, axes)))
    monkeypatch.setattr(robot_move.motion, "park", lambda moveit2, logger: steps.append("park"))
    board = FakeBoard(reads_mark)
    assert robot_move.play_move(None, LOGGER, board, 4) is reads_mark
    (kind, center, (far, left)), park = steps
    assert (kind, park) == ("draw", "park")
    assert center == board.cell_center(4)
    # the x should rotate with the board's yaw
    yaw = board.POSE[2]
    assert far == pytest.approx((math.cos(yaw), math.sin(yaw)))
    assert left == pytest.approx((-math.sin(yaw), math.cos(yaw)))
    assert board.waited_for == (4, "X")


def test_ink_is_laid_after_parking(monkeypatch):
    """the x's ink goes into gazebo in one piece, once the arm is out of the way."""
    steps = []

    def draw(moveit2, logger, center, axes, on_segment):
        steps.append("draw")
        on_segment((0.30, 0.0), (0.31, 0.0))
        on_segment((0.31, 0.0), (0.32, 0.0))
    monkeypatch.setattr(robot_move.motion, "draw_x", draw)
    monkeypatch.setattr(robot_move.motion, "park", lambda moveit2, logger: steps.append("park"))
    monkeypatch.setattr(robot_move.Ink, "lay", lambda ink: steps.append(("lay", ink.mark, ink.cell, len(ink.segments))))
    monkeypatch.setattr(gazebo_module, "show_preview", lambda *args: steps.append("preview"))
    robot_move.play_move(None, LOGGER, FakeBoard(), 4)
    assert steps == ["draw", "preview", "preview", "park", ("lay", "X", 4, 2)]


def test_a_failed_x_parks_the_arm(monkeypatch):
    steps = []

    def failing_draw(moveit2, logger, center, axes, on_segment):
        raise RuntimeError("Planning failed")
    monkeypatch.setattr(robot_move.motion, "draw_x", failing_draw)
    monkeypatch.setattr(robot_move.motion, "park", lambda moveit2, logger: steps.append("park"))
    robot_move.draw_and_report(None, LOGGER, FakeBoard(), 4)
    assert steps == ["park"]


def test_asks_again_until_a_free_cell(monkeypatch, capsys):
    typed = iter(["nine", "1", "6"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert robot_move.ask_for_cell(STATE) == 6
    shown = capsys.readouterr().out
    assert "0 to 8" in shown and "already holds an O" in shown

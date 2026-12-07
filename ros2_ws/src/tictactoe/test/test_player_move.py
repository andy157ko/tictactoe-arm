"""Tests of player_move.py: what it accepts as a move, and the order of drawing, parking, and checking.

They need ROS and MoveIt to import player_move.py, so they run in the Kinova
container. They do not move the arm or call Gazebo.
"""

import logging

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("pymoveit2")
pytest.importorskip("whiteboard_setup")
from tictactoe import player_move  # noqa: E402  (after the skips)

LOGGER = logging.getLogger("test_player_move")
STATE = "XO......."


def test_board_shows_marks_and_free_cell_numbers():
    assert player_move.format_board(STATE) == "  X O 2\n  3 4 5\n  6 7 8"


@pytest.mark.parametrize("text, cell", [("4", 4), (" 8 \n", 8), ("2", 2)])
def test_a_free_cell_is_accepted(text, cell):
    assert player_move.parse_move(text, STATE) == cell


@pytest.mark.parametrize("text", ["q", "Q", "quit", " exit "])
def test_quitting(text):
    assert player_move.parse_move(text, STATE) is None


@pytest.mark.parametrize("text", ["", "9", "-1", "10", "four", "4.0", "4 X"])
def test_anything_else_is_refused(text):
    with pytest.raises(ValueError, match="0 to 8"):
        player_move.parse_move(text, STATE)


@pytest.mark.parametrize("text, mark", [("0", "X"), ("1", "O")])
def test_a_taken_cell_is_refused(text, mark):
    with pytest.raises(ValueError, match=f"already holds an {mark}"):
        player_move.parse_move(text, STATE)


class FakeBoard:
    """Stands in for BoardClient: fixed cell centers, and a camera that does or does not read the mark."""

    def __init__(self, reads_mark=True):
        self.reads_mark = reads_mark
        self.waited_for = None

    @classmethod
    def with_state(cls, state):
        board = cls()
        board.state = state
        return board

    def cell_center(self, cell):
        return (0.30 + 0.01 * cell, 0.05)

    def wait_for_mark(self, cell, mark):
        self.waited_for = (cell, mark)
        return self.reads_mark


@pytest.mark.parametrize("reads_mark", [True, False])
def test_a_move_draws_parks_then_checks(monkeypatch, reads_mark):
    steps = []
    monkeypatch.setattr(player_move.motion, "draw_o",
                        lambda moveit2, logger, center, on_segment: steps.append(("draw", center)))
    monkeypatch.setattr(player_move.motion, "park", lambda moveit2, logger: steps.append("park"))
    board = FakeBoard(reads_mark)
    assert player_move.play_move(None, LOGGER, board, 4) is reads_mark
    assert steps == [("draw", board.cell_center(4)), "park"]
    assert board.waited_for == (4, "O")


def test_asks_again_until_the_move_can_be_made(monkeypatch, capsys):
    typed = iter(["nine", "0", "9", "4"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert player_move.ask_for_move(FakeBoard.with_state(STATE)) == 4
    shown = capsys.readouterr().out
    assert player_move.format_board(STATE) in shown
    assert shown.count("0 to 8") == 2 and "already holds an X" in shown


def test_a_closed_terminal_quits(monkeypatch):
    def closed(prompt):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert player_move.ask_for_move(FakeBoard.with_state(STATE)) is None


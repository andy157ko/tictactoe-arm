"""tests for referee.py."""

import pytest

from tictactoe import referee


@pytest.mark.parametrize("state, won", [
    ("XXX.OO...", "X"), ("OX.OX.O..", "O"), ("X.O.XO..X", "X"), ("XXO.O.O..", "O"),
    (".........", None), ("XOXXOOOXX", None), ("XX.OO....", None),
])
def test_winner(state, won):
    assert referee.winner(state) == won


@pytest.mark.parametrize("state, result", [
    ("XXX.OO...", "X"), ("XOXXOOOXX", "draw"), ("XX.OO....", None), (".........", None),
    ("XOXOXOOXX", "X"),            # full board, but x has a line, so not a draw
])
def test_outcome(state, result):
    assert referee.outcome(state) == result


@pytest.mark.parametrize("state, first, mark", [
    (".........", "X", "X"), ("....X....", "X", "O"), ("....XO...", "X", "X"),
    (".........", "O", "O"), ("....O....", "O", "X"), ("X...O....", "O", "O"),
])
def test_turns_alternate_from_the_first_player(state, first, mark):
    assert referee.to_move(state, first) == mark


@pytest.mark.parametrize("state, first", [("....O....", "X"), ("XX.......", "X"), ("X........", "O")])
def test_impossible_counts_are_refused(state, first):
    with pytest.raises(ValueError, match="not a game"):
        referee.to_move(state, first)


def test_place():
    assert referee.place("X........", 4, "O") == "X...O...."

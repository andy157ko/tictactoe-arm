"""tests for minimax.py. no ROS needed."""

import pytest

from tictactoe import minimax, referee


def test_empty_board_takes_the_center():
    assert minimax.choose_move(".........") == 4


@pytest.mark.parametrize("state, win", [
    ("XX.OO....", 2),          # finish the top row
    ("X..OX.O..", 8),          # finish the diagonal
    ("O.XO.X...", 8),          # finish the right column (O went first)
    (".OX.XO...", 6),          # finish the other diagonal
])
def test_takes_a_win(state, win):
    assert minimax.choose_move(state) == win


@pytest.mark.parametrize("state, block", [
    ("OO..X....", 2),          # O threatens the top row
    ("X...O.O..", 2),          # O threatens the other diagonal
    ("X..OO..X.", 5),          # O threatens the middle row
])
def test_blocks_a_win(state, block):
    assert minimax.choose_move(state) == block


def test_a_win_beats_a_block():
    # X can win at 2 and O threatens 5: winning now beats blocking
    assert minimax.choose_move("XX.OO....") == 2


def test_prefers_the_faster_win():
    # X wins at 2 right now; other cells win later at best
    state = "XX..O.O.."
    assert minimax.choose_move(state) == 2
    assert minimax.score(referee.place(state, 2, "X"), "O") > minimax.score(referee.place(state, 3, "X"), "O")


def _games(state, first):
    """every finished board reachable when X plays choose_move and O plays every possible move."""
    result = referee.outcome(state)
    if result is not None:
        yield state, result
        return
    if referee.to_move(state, first) == "X":
        yield from _games(referee.place(state, minimax.choose_move(state), "X"), first)
    else:
        for cell in range(9):
            if state[cell] == ".":
                yield from _games(referee.place(state, cell, "O"), first)


@pytest.mark.parametrize("first", ["X", "O"])
def test_never_loses_against_any_player(first):
    results = [result for _, result in _games(".........", first)]
    assert results                              # the search reached some games
    assert "O" not in results


def test_wins_when_the_player_blunders():
    # O's edge reply to a center opening lets X force a win
    results = {result for _, result in _games("....X..O.", "X")}
    assert results == {"X"}


@pytest.mark.parametrize("state", ["XX.OO....", "O........", "XO......."])
def test_returns_a_free_cell_as_an_int(state):
    cell = minimax.choose_move(state)
    assert isinstance(cell, int) and state[cell] == "."


@pytest.mark.parametrize("state", [
    "XX.......",               # X has moved twice: not X's turn
    "OO.......",               # O two ahead
    "XXXOO....",               # game over
    "XOXXOOOXX",               # full board, a draw
    "xx.oo....",               # lowercase
    "........",                # too short
    ".........X",              # too long
    None,
])
def test_rejects_bad_boards(state):
    with pytest.raises(ValueError):
        minimax.choose_move(state)

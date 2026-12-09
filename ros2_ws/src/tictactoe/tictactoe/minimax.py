"""the robot's strategy (M4): minimax over the whole game tree. no ROS.

play_game calls choose_move(board) -> cell. the board is 9 characters of
X, O and '.', cells 0-8 as the detector numbers them. the robot is X.

tic-tac-toe is small (under 6000 reachable boards), so minimax searches every
game to the end and never loses. scores count from X's side:

    X wins   ->  10 - moves played to get there   (a faster win scores higher)
    O wins   -> -10 + moves played to get there   (a slower loss scores higher)
    draw     ->  0

so the robot takes a win right away instead of dragging it out, and when it
can't win it holds off a loss as long as possible.
"""

from functools import lru_cache

from tictactoe import referee

ROBOT = "X"
PLAYER = "O"
WIN_SCORE = 10
# when several cells score the same, take the center, then a corner, then an edge.
# any of them is just as good, but this plays like a person would and keeps it deterministic
PREFERENCE = (4, 0, 2, 6, 8, 1, 3, 5, 7)


def free_cells(state):
    """the empty cells, in PREFERENCE order."""
    return [cell for cell in PREFERENCE if state[cell] == referee.EMPTY]


@lru_cache(maxsize=None)
def score(state, mark):
    """the value of the board for X, with `mark` to move and both sides playing their best."""
    won = referee.winner(state)
    moves = 9 - state.count(referee.EMPTY)
    if won == ROBOT:
        return WIN_SCORE - moves
    if won == PLAYER:
        return -WIN_SCORE + moves
    if referee.EMPTY not in state:
        return 0
    # X picks the highest score, O the lowest
    results = [score(referee.place(state, cell, mark), referee.other(mark)) for cell in free_cells(state)]
    return max(results) if mark == ROBOT else min(results)


def check_board(state):
    """raise ValueError unless the board is 9 X/O/. characters, still going, with X to move."""
    if not isinstance(state, str) or len(state) != 9 or not set(state) <= set("XO."):
        raise ValueError(f"A board is 9 characters of X, O and '.', not {state!r}.")
    if referee.outcome(state) is not None:
        raise ValueError(f"The game on {state} is already over.")
    # X moves when the counts are equal (X went first) or O is one ahead (O went first)
    if state.count(PLAYER) - state.count(ROBOT) not in (0, 1):
        raise ValueError(f"It is not X's turn on {state}.")


def choose_move(state):
    """the cell (0-8) the robot plays as X: the best one by minimax."""
    check_board(state)
    # max() keeps the first of equal scores, so ties go to PREFERENCE order
    return max(free_cells(state), key=lambda cell: score(referee.place(state, cell, ROBOT), PLAYER))

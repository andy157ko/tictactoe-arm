"""tic-tac-toe rules for play_game. boards are 9-char strings, cells 0-8."""

EMPTY = "."
MARKS = ("X", "O")
LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)


def winner(state):
    """the mark with a full line, or none."""
    for a, b, c in LINES:
        # skip empties, otherwise three '.' in a row counts as a win
        if state[a] != EMPTY and state[a] == state[b] == state[c]:
            return state[a]
    return None


def outcome(state):
    """the winner, 'draw', or none if the game is still going."""
    won = winner(state)
    if won is not None:
        return won
    return "draw" if EMPTY not in state else None


def other(mark):
    return "O" if mark == "X" else "X"


def to_move(state, first):
    """whose turn it is."""
    if first not in MARKS:
        raise ValueError(f"first must be 'X' or 'O', not {first!r}")
    moved_first, moved_second = state.count(first), state.count(other(first))
    # first player is either even or exactly one move ahead. anything else isn't a real game
    if moved_first == moved_second:
        return first
    if moved_first == moved_second + 1:
        return other(first)
    raise ValueError(f"The board {state} has {state.count('X')} X and {state.count('O')} O: "
                     f"not a game where {first} moved first.")


def place(state, cell, mark):
    """the board with mark added to an empty cell."""
    return state[:cell] + mark + state[cell + 1:]

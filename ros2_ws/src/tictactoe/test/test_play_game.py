"""tests for play_game.py. need ros, so run them in the container."""

import logging
import sys
import types

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("pymoveit2")
pytest.importorskip("whiteboard_setup")
from tictactoe import play_game  # noqa: E402  (after the skips)

LOGGER = logging.getLogger("test_play_game")


class FakeBoard:
    """fake boardclient."""

    def __init__(self, state="........."):
        self.state = state


@pytest.fixture
def drawn(monkeypatch):
    """fake drawing: the camera reads each mark right away."""
    moves = []

    def draw(mark):
        def play_move(moveit2, logger, board, cell):
            moves.append((mark, cell))
            board.state = board.state[:cell] + mark + board.state[cell + 1:]
            return True
        return play_move
    monkeypatch.setattr(play_game.player_move, "play_move", draw("O"))
    monkeypatch.setattr(play_game.robot_move, "play_move", draw("X"))
    return moves


def typing(monkeypatch, *lines):
    """fake input()."""
    typed = iter(lines)
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))


def first_free(state):
    return state.index(".")


@pytest.mark.parametrize("args, first", [([], "X"), (["robot"], "X"), (["player"], "O")])
def test_command_line(args, first):
    assert play_game.parse_args(args) == first


@pytest.mark.parametrize("args", [["X"], ["robot", "player"], ["me"]])
def test_bad_command_line_is_refused(args):
    with pytest.raises(ValueError, match="Usage"):
        play_game.parse_args(args)


def test_robot_first_game_to_a_win(monkeypatch, drawn):
    typing(monkeypatch, "4", "5")
    result = play_game.play(None, LOGGER, FakeBoard(), "X", first_free)
    assert drawn == [("X", 0), ("O", 4), ("X", 1), ("O", 5), ("X", 2)]
    assert result == "X"


def test_player_first_game_to_a_draw(monkeypatch, drawn):
    # final board is o x o / o x x / x o o, no line for anyone
    typing(monkeypatch, "0", "2", "3", "7", "8")
    robot_cells = iter([1, 4, 5, 6])
    result = play_game.play(None, LOGGER, FakeBoard(), "O", lambda state: next(robot_cells))
    assert [mark for mark, _ in drawn] == list("OXOXOXOXO")
    assert result == "draw"


def test_a_game_picks_up_where_it_stopped(monkeypatch, drawn):
    typing(monkeypatch, "8")
    result = play_game.play(None, LOGGER, FakeBoard("XX.OO...."), "X", lambda state: 2)
    assert drawn == [("X", 2)] and result == "X"


def test_the_player_can_quit(monkeypatch, drawn):
    typing(monkeypatch, "q")
    assert play_game.play(None, LOGGER, FakeBoard(), "O", first_free) is None
    assert drawn == []


def test_an_impossible_board_is_refused(drawn):
    with pytest.raises(ValueError, match="not a game"):
        play_game.play(None, LOGGER, FakeBoard("XX......."), "X", first_free)


def test_without_a_strategy_the_robot_moves_are_typed(monkeypatch, drawn):
    typing(monkeypatch, "4", "nine", "0", "q")
    play_game.play(None, LOGGER, FakeBoard(), "X", None)
    assert drawn == [("X", 4), ("O", 0)]


@pytest.mark.parametrize("bad", [9, -1, 0, "4", None])
def test_a_bad_strategy_choice_stops_the_game(drawn, bad):
    with pytest.raises(RuntimeError, match="not a free cell"):
        play_game.play(None, LOGGER, FakeBoard("X...O...."), "X", lambda state: bad)
    assert drawn == []


def test_the_move_as_made_wins_when_the_camera_disagrees(monkeypatch):
    monkeypatch.setattr(play_game.robot_move, "play_move", lambda moveit2, logger, board, cell: False)
    board = FakeBoard()
    assert play_game.take_turn(None, LOGGER, board, ".........", "X", lambda state: 4) == "....X...."


def test_a_numpy_int_from_minimax_is_fine(drawn):
    np = pytest.importorskip("numpy")
    play_game.play(None, LOGGER, FakeBoard("XX.OO...."), "X", lambda state: np.int64(2))
    assert drawn == [("X", 2)]


def test_loads_minimax_when_it_exists(monkeypatch):
    module = types.ModuleType(play_game.STRATEGY_MODULE)
    module.choose_move = lambda state: 4
    monkeypatch.setitem(sys.modules, play_game.STRATEGY_MODULE, module)
    assert play_game.load_strategy() is module.choose_move


def test_no_strategy_without_minimax(monkeypatch):
    # minimax.py exists now, so pretend it doesn't
    def missing(name):
        error = ModuleNotFoundError(f"No module named '{name}'")
        error.name = name
        raise error
    monkeypatch.setattr(play_game.importlib, "import_module", missing)
    assert play_game.load_strategy() is None


def test_loads_the_real_minimax():
    from tictactoe import minimax
    assert play_game.load_strategy() is minimax.choose_move


def test_a_broken_minimax_is_not_hidden(monkeypatch):
    def broken(name):
        error = ModuleNotFoundError("No module named 'numpyy'")
        error.name = "numpyy"
        raise error
    monkeypatch.setattr(play_game.importlib, "import_module", broken)
    with pytest.raises(ModuleNotFoundError):
        play_game.load_strategy()


class Parks:
    """fake motion.park that counts parks."""

    def __init__(self):
        self.count = 0

    def __call__(self, moveit2, logger):
        self.count += 1


def flaky(failures):
    """a play_move that fails `failures` times, then draws."""
    tries = []

    def play_move(moveit2, logger, board, cell):
        tries.append(cell)
        if len(tries) <= failures:
            raise RuntimeError("Planning failed")
        return True
    return play_move, tries


def test_a_failed_move_is_tried_again_after_parking(monkeypatch):
    parks = Parks()
    monkeypatch.setattr(play_game.motion, "park", parks)
    play_move, tries = flaky(1)
    assert play_game.draw_with_retry(play_move, None, LOGGER, FakeBoard(), 2) is True
    assert tries == [2, 2] and parks.count == 1


def test_a_move_that_fails_every_time_stops_the_game(monkeypatch):
    parks = Parks()
    monkeypatch.setattr(play_game.motion, "park", parks)
    play_move, tries = flaky(play_game.MOVE_TRIES)
    with pytest.raises(RuntimeError):
        play_game.draw_with_retry(play_move, None, LOGGER, FakeBoard(), 2)
    # one park between tries; main() parks after the last failure
    assert len(tries) == play_game.MOVE_TRIES and parks.count == play_game.MOVE_TRIES - 1


def test_the_game_goes_on_after_a_retried_move(monkeypatch):
    parks = Parks()
    monkeypatch.setattr(play_game.motion, "park", parks)
    play_move, tries = flaky(1)

    def robot(moveit2, logger, board, cell):
        play_move(moveit2, logger, board, cell)
        board.state = board.state[:cell] + "X" + board.state[cell + 1:]
        return True
    monkeypatch.setattr(play_game.robot_move, "play_move", robot)
    board = FakeBoard("XX.OO....")
    assert play_game.play(None, LOGGER, board, "X", lambda state: 2) == "X"
    assert tries == [2, 2]

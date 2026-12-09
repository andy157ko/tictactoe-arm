"""full game: you type o moves, the robot answers with x.

    ros2 run tictactoe play_game [robot|player]    (who goes first, robot by default)

robot moves come from choose_move(board) -> cell in tictactoe/minimax.py.
until that file exists you type the robot's moves too.
"""

import importlib
import sys
from threading import Thread

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from tictactoe import motion, player_move, referee, robot_move
from tictactoe.board_client import BoardClient

ROBOT = "X"
PLAYER = "O"
STRATEGY_MODULE = "tictactoe.minimax"
USAGE = "Usage: play_game [robot|player]   (who moves first; the robot by default)"
RESULTS = {ROBOT: "The robot wins.", PLAYER: "You win!", "draw": "It's a draw."}
MOVE_TRIES = 2           # a failed drawing is tried once more, from the park pose, before the game stops


def parse_args(args):
    """who goes first."""
    if not args or args == ["robot"]:
        return ROBOT
    if args == ["player"]:
        return PLAYER
    raise ValueError(USAGE)


def load_strategy():
    """minimax.choose_move, or none if there's no minimax.py yet."""
    try:
        module = importlib.import_module(STRATEGY_MODULE)
    except ModuleNotFoundError as error:
        # only fall back if minimax.py itself is missing. if it's there but imports
        # something that isn't installed, we want that error, not a silent fallback
        if error.name == STRATEGY_MODULE:
            return None
        raise
    return module.choose_move


def robot_cell(strategy, state):
    """the robot's cell, from minimax or typed in. none to quit."""
    if strategy is None:
        return robot_move.ask_for_cell(state)
    cell = strategy(state)
    # range check instead of isinstance, so a numpy int from minimax still counts
    if cell not in range(9) or state[cell] != referee.EMPTY:
        raise RuntimeError(f"The strategy chose {cell!r}, which is not a free cell on {state}.")
    return cell


def player_cell(state):
    """the player's typed cell. none to quit."""
    while True:
        try:
            return player_move.parse_move(input(player_move.PROMPT), state)
        except ValueError as error:
            print(error, flush=True)
        except EOFError:        # ctrl-d or the terminal closed
            return None


def draw_with_retry(play_move, moveit2, logger, board, cell):
    """play_move(), tried again from the park pose if a move fails. True if the camera read the mark.

    A failed plan near the edge of the arm's reach often works the second time,
    starting from a different arm pose. draw_path has already lifted the pen,
    and the failed drawing left no ink (gazebo.Ink), so the mark is drawn again
    from the start. Raises the RuntimeError if the last try fails too.
    """
    for attempt in range(1, MOVE_TRIES + 1):
        try:
            return play_move(moveit2, logger, board, cell)
        except RuntimeError as error:
            if attempt == MOVE_TRIES:
                raise
            logger.warn(f"Drawing in cell {cell} failed ({error}). Parking and trying again.")
            motion.park(moveit2, logger)
    return False


def take_turn(moveit2, logger, board, state, mark, strategy):
    """pick and draw one move. the new board, or none if they quit."""
    if mark == PLAYER:
        cell = player_cell(state)
        if cell is None:
            return None
        read = draw_with_retry(player_move.play_move, moveit2, logger, board, cell)
    else:
        cell = robot_cell(strategy, state)
        if cell is None:
            return None
        logger.info(f"The robot plays cell {cell}.")
        read = draw_with_retry(robot_move.play_move, moveit2, logger, board, cell)
    expected = referee.place(state, cell, mark)
    # trust the move we just made over the camera. a mismatch is almost always an ink
    # strip that didn't spawn, and that shouldn't end the game
    if read and board.state == expected:
        return board.state
    logger.warn(f"The camera reads {board.state}, not {expected}. Going on from {expected}.")
    return expected


def play(moveit2, logger, board, first, strategy):
    """play until the game ends. the outcome, or none if they quit."""
    state = board.state
    while referee.outcome(state) is None:
        mark = referee.to_move(state, first)
        whose = "Your move (O)" if mark == PLAYER else "The robot's move (X)"
        print(f"\n{player_move.format_board(state)}\n{whose}", flush=True)
        state = take_turn(moveit2, logger, board, state, mark, strategy)
        if state is None:
            return None
    print("\n" + player_move.format_board(state), flush=True)
    return referee.outcome(state)


def main():
    try:
        first = parse_args(remove_ros_args(sys.argv)[1:])
    except ValueError as error:
        print(error)
        sys.exit(2)

    rclpy.init()
    node = Node("play_game")
    logger = node.get_logger()
    strategy = load_strategy()
    if strategy is None:
        logger.warn(f"No {STRATEGY_MODULE} module yet: type the robot's moves too.")
    moveit2 = motion.make_moveit2(node)
    board = BoardClient(node)

    executor = MultiThreadedExecutor(2)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    exit_code = 0
    try:
        motion.wait_for_moveit(node, logger)
        # park first, the arm blocks the camera's view of the board
        motion.park(moveit2, logger)
        if not board.wait_until_ready():
            raise RuntimeError("The camera has not read the board. Is board_detector running?")
        result = play(moveit2, logger, board, first, strategy)
        print(RESULTS[result] if result else "Game stopped.", flush=True)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError) as error:   # bad board from the camera
        logger.error(str(error))
        try:
            motion.park(moveit2, logger)
        except RuntimeError:
            pass
        exit_code = 1
    finally:
        rclpy.try_shutdown()
        executor_thread.join(timeout=2.0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

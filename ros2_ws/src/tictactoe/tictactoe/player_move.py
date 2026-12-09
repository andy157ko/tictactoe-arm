"""The player's moves: type a cell number and the arm draws an O there.

    ros2 run tictactoe player_move

Needs sim.launch.py, MoveIt (kinova-sim-moveit), and board_detector running.
For each move the node:

  1. shows the board as the camera reads it and asks for a cell, 0 to 8,
  2. refuses a cell that is not on the board or already holds a mark,
  3. draws an O at the cell's center as the camera sees it, leaving blue ink,
  4. parks the arm out of the camera's view, and
  5. waits for the camera to read the new O.

Cells are numbered as the detector numbers them (see vision.py): 0 is the far
left seen from behind the arm, 8 the near right.
"""

import sys
from threading import Thread

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from tictactoe import motion
from tictactoe.board_client import BoardClient
from tictactoe.gazebo import Ink

PLAYER_MARK = "O"
EMPTY = "."
QUIT_WORDS = ("q", "quit", "exit")
PROMPT = "Your move (0-8, q to quit): "


def format_board(state):
    """The 9-character board as three rows, with each empty cell showing its number."""
    shown = [str(cell) if mark == EMPTY else mark for cell, mark in enumerate(state)]
    return "\n".join("  " + " ".join(shown[row:row + 3]) for row in (0, 3, 6))


def parse_move(text, state):
    """The cell a typed move names, or None to quit. Raises ValueError, with the reason, for a move that cannot be made."""
    text = text.strip().lower()
    if text in QUIT_WORDS:
        return None
    if text not in list("012345678"):
        raise ValueError("Type a cell number from 0 to 8.")
    cell = int(text)
    if state[cell] != EMPTY:
        raise ValueError(f"Cell {cell} already holds an {state[cell]}.")
    return cell


def ask_for_move(board):
    """Show the board and ask until a move that can be made is typed. The cell, or None to quit."""
    print("\n" + format_board(board.state), flush=True)
    while True:
        try:
            return parse_move(input(PROMPT), board.state)
        except ValueError as error:
            print(error, flush=True)
        except EOFError:        # the terminal was closed
            return None


def play_move(moveit2, logger, board, cell):
    """Draw the player's O in a cell, park, and wait for the camera to read it. True if the camera read it."""
    ink = Ink(PLAYER_MARK, cell, logger)
    motion.draw_o(moveit2, logger, board.cell_center(cell), ink.segment)
    motion.park(moveit2, logger)
    # The ink goes on in one piece once the arm is out of the way (see gazebo.Ink)
    ink.lay()
    return board.wait_for_mark(cell, PLAYER_MARK)


def main():
    """Park the arm, wait for the camera to read the board, then take moves until the player quits."""
    rclpy.init()
    node = Node("player_move")
    logger = node.get_logger()
    moveit2 = motion.make_moveit2(node)
    board = BoardClient(node)

    executor = MultiThreadedExecutor(2)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    exit_code = 0
    try:
        motion.wait_for_moveit(node, logger)
        # The camera cannot read the board with the arm over it
        motion.park(moveit2, logger)
        if not board.wait_until_ready():
            raise RuntimeError("The camera has not read the board. Is board_detector running?")
        while True:
            cell = ask_for_move(board)
            if cell is None:
                break
            try:
                if play_move(moveit2, logger, board, cell):
                    logger.info(f"The camera reads an O in cell {cell}.")
                else:
                    logger.warn(f"Drew an O in cell {cell}, but the camera does not read it.")
            except RuntimeError as error:   # a move failed; the pen has been lifted
                logger.error(f"Could not finish the O in cell {cell}: {error}")
                motion.park(moveit2, logger)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:   # MoveIt or the detector is missing, or the arm cannot park
        logger.error(str(error))
        exit_code = 1
    finally:
        rclpy.try_shutdown()
        executor_thread.join(timeout=2.0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

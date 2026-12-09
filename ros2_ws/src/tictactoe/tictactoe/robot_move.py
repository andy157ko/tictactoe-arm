"""the arm draws an x in a cell: ros2 run tictactoe robot_move [cell]"""

import sys
from threading import Thread

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from tictactoe import motion, strokes
from tictactoe.board_client import BoardClient
from tictactoe.gazebo import Ink
from tictactoe.player_move import format_board, parse_move

ROBOT_MARK = "X"
PROMPT = "Cell for the robot's X (0-8, q to quit): "
USAGE = "Usage: robot_move [CELL]   (CELL is 0 to 8; with no CELL, asks for cells)"


def parse_args(args):
    """cell from the command line, or none to ask for cells."""
    if not args:
        return None
    if len(args) == 1 and args[0] in list("012345678"):
        return int(args[0])
    raise ValueError(USAGE)


def play_move(moveit2, logger, board, cell):
    """draw an x, park, wait for the camera. true if it read the x."""
    axes = strokes.board_axes(board.cells)
    ink = Ink(ROBOT_MARK, cell, logger)
    motion.draw_x(moveit2, logger, board.cell_center(cell), axes, ink.segment)
    motion.park(moveit2, logger)
    # The ink goes on in one piece once the arm is out of the way (see gazebo.Ink)
    ink.lay()
    return board.wait_for_mark(cell, ROBOT_MARK)


def ask_for_cell(state):
    """ask until a free cell is typed. none to quit."""
    print("\n" + format_board(state), flush=True)
    while True:
        try:
            return parse_move(input(PROMPT), state)
        except ValueError as error:
            print(error, flush=True)
        except EOFError:        # ctrl-d or the terminal closed
            return None


def draw_and_report(moveit2, logger, board, cell):
    """play_move() plus logging."""
    try:
        if play_move(moveit2, logger, board, cell):
            logger.info(f"The camera reads an X in cell {cell}.")
        else:
            logger.warn(f"Drew an X in cell {cell}, but the camera does not read it.")
    except RuntimeError as error:   # draw_path already lifted the pen, so parking is safe
        logger.error(f"Could not finish the X in cell {cell}: {error}")
        motion.park(moveit2, logger)


def main():
    try:
        given_cell = parse_args(remove_ros_args(sys.argv)[1:])
    except ValueError as error:
        print(error)
        sys.exit(2)

    rclpy.init()
    node = Node("robot_move")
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
        # park first, the arm blocks the camera's view of the board
        motion.park(moveit2, logger)
        if not board.wait_until_ready():
            raise RuntimeError("The camera has not read the board. Is board_detector running?")
        if given_cell is not None:
            if board.state[given_cell] != ".":
                raise RuntimeError(f"Cell {given_cell} already holds an {board.state[given_cell]}.")
            draw_and_report(moveit2, logger, board, given_cell)
        else:
            while True:
                cell = ask_for_cell(board.state)
                if cell is None:
                    break
                draw_and_report(moveit2, logger, board, cell)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        logger.error(str(error))
        exit_code = 1
    finally:
        rclpy.try_shutdown()
        executor_thread.join(timeout=2.0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

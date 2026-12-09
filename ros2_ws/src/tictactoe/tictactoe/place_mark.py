"""Put an O or an X on the board in Gazebo, standing in for a move drawn on the board.

    ros2 run tictactoe place_mark 4            an O in cell 4 (the player's move)
    ros2 run tictactoe place_mark 4 X          an X in cell 4
    ros2 run tictactoe place_mark XO..X...O    a whole board: cells 0 to 8, '.' for empty
    ros2 run tictactoe place_mark clear        remove every mark

Cells are numbered as the detector numbers them (see vision.py). The mark goes
where the cell really is, from the board's true pose (TF frame board_truth,
published by sim.launch.py), not from the detector's estimate: a person places a
mark by looking at the board, so the detector is tested against marks it did not
position itself.

A cell that already holds a mark keeps it; use clear to start over. clear also
removes the ink the arm has drawn.
"""

import math
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformListener

from tictactoe import gazebo, world

BASE_LINK = "base_link"
TRUTH_FRAME = "board_truth"
USAGE = ("Usage: place_mark CELL [O|X]   (CELL is 0 to 8)\n"
         "       place_mark BOARD        (9 characters of X, O, and '.')\n"
         "       place_mark clear")


def parse_args(args):
    """The (cell, mark) pairs to place, or None to clear the board. Raises ValueError for anything else."""
    if args == ["clear"]:
        return None
    # A whole board: one character per cell
    if len(args) == 1 and len(args[0]) == 9:
        board = args[0].upper()
        if set(board) <= set("XO."):
            return [(cell, mark) for cell, mark in enumerate(board) if mark != "."]
    # One cell, with O as the default mark
    if len(args) in (1, 2) and args[0] in list("012345678"):
        mark = args[1].upper() if len(args) == 2 else "O"
        if mark in ("O", "X"):
            return [(int(args[0]), mark)]
    raise ValueError(USAGE)


def create_request(cell, mark, board_x, board_y, board_yaw):
    """The Gazebo request that spawns a mark on a cell of the board (see gazebo.create_request)."""
    x, y = world.cell_center(board_x, board_y, board_yaw, cell)
    return gazebo.create_request(world.mark_sdf(mark, cell), world.mark_model_name(cell), x, y, board_yaw)


def remove_request(cell):
    """The Gazebo request that removes the mark in a cell."""
    return gazebo.remove_request(world.mark_model_name(cell))


def models_to_clear():
    """Names of the models `clear` removes: every mark and strip of ink in Gazebo."""
    names = gazebo.marks_in_world()
    # Without Gazebo's model list, at least the marks this node places can be named
    if names is None:
        names = [world.mark_model_name(cell) for cell in range(9)]
    return names


def board_truth_pose(node, timeout_s=5.0):
    """The board's true (x, y, yaw) in base_link, from the board_truth frame. Raises RuntimeError if it is missing."""
    buffer = Buffer()
    TransformListener(buffer, node)      # subscribes the node to /tf and /tf_static
    deadline = time.monotonic() + timeout_s
    # Spin until the static transform arrives
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
        if buffer.can_transform(BASE_LINK, TRUTH_FRAME, Time()):
            t = buffer.lookup_transform(BASE_LINK, TRUTH_FRAME, Time()).transform
            return t.translation.x, t.translation.y, 2 * math.atan2(t.rotation.z, t.rotation.w)
    raise RuntimeError(f"No {TRUTH_FRAME} frame. Is sim.launch.py running?")


def main():
    try:
        moves = parse_args(remove_ros_args(sys.argv)[1:])
    except ValueError as error:
        print(error)
        sys.exit(2)

    rclpy.init()
    node = Node("place_mark")
    logger = node.get_logger()
    exit_code = 0
    try:
        if moves is None:
            for name in models_to_clear():
                gazebo.remove_model(name)
            gazebo.clear_previews()      # the ink shown in the window while the arm drew
            logger.info("Removed every mark from the board.")
        else:
            board_x, board_y, board_yaw = board_truth_pose(node)
            for cell, mark in moves:
                if gazebo.gz_service("create", "EntityFactory",
                                     create_request(cell, mark, board_x, board_y, board_yaw)):
                    logger.info(f"Placed {mark} in cell {cell}.")
                else:
                    logger.error(f"Gazebo did not take the {mark} for cell {cell}.")
                    exit_code = 1
    except RuntimeError as error:   # the board_truth frame is missing
        logger.error(str(error))
        exit_code = 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

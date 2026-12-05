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

A cell that already holds a mark keeps it; use clear to start over.
"""

import math
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from tf2_ros import Buffer, TransformListener

from tictactoe import world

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


def gz_service(service, request_type, request):
    """Call one of the Gazebo world's services that reply with a Boolean. True if Gazebo accepted the request."""
    result = subprocess.run(
        ["gz", "service", "-s", f"/world/{world.WORLD_NAME}/{service}",
         "--reqtype", f"gz.msgs.{request_type}", "--reptype", "gz.msgs.Boolean",
         "--timeout", "2000", "--req", request],
        capture_output=True, text=True)
    return "true" in result.stdout


def create_request(cell, mark, board_x, board_y, board_yaw):
    """The gz.msgs.EntityFactory request (protobuf text) that spawns a mark on a cell of the board."""
    x, y = world.cell_center(board_x, board_y, board_yaw, cell)
    z = world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT      # Gazebo's world frame is base_link raised
    # The SDF uses only single quotes, so it can sit inside the request's double quotes
    return (f'sdf: "{world.mark_sdf(mark, cell)}" '
            f'name: "{world.mark_model_name(cell)}" allow_renaming: false '
            f"pose: {{position: {{x: {x}, y: {y}, z: {z}}}, "
            f"orientation: {{z: {math.sin(board_yaw / 2)}, w: {math.cos(board_yaw / 2)}}}}}")


def remove_request(cell):
    """The gz.msgs.Entity request (protobuf text) that removes the mark in a cell."""
    return f'name: "{world.mark_model_name(cell)}" type: MODEL'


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
            # Removing a cell with no mark does nothing, so every cell can be asked
            for cell in range(9):
                gz_service("remove", "Entity", remove_request(cell))
            logger.info("Removed every mark from the board.")
        else:
            board_x, board_y, board_yaw = board_truth_pose(node)
            for cell, mark in moves:
                if gz_service("create", "EntityFactory", create_request(cell, mark, board_x, board_y, board_yaw)):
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

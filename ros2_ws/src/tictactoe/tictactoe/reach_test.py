"""M0 check: where on the table can the arm draw with the marker pointing down?

For each point of a grid on the table, moves the marker tip above it, presses
down, and lifts, then prints a map of which points worked. Use the map to set
BOARD_X_RANGE and BOARD_Y_RANGE in world.py: every cell of the board must be
reachable at every pose it can spawn in.

    ros2 run tictactoe reach_test
"""

import sys
from threading import Thread

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from tictactoe.motion import (
    PEN_UP_Z, make_moveit2, move_tip_to, pen_down_at, pen_up_at, wait_for_moveit,
)

# The grid spans everywhere an X can be drawn with the default BOARD_*_RANGE:
# board center range, plus a cell center's farthest offset at any yaw (0.085 m),
# plus half an X (0.02 m).
TEST_XS = (0.19, 0.27, 0.35, 0.43, 0.53)      # base_link x of the grid points (m)
TEST_YS = (0.23, 0.12, 0.0, -0.12, -0.23)     # left (+y) to right (-y)
READY_TIP = (0.34, 0.0, PEN_UP_Z + 0.10)          # tip above the middle of the board area


def try_point(moveit2, logger, x, y):
    """Move above (x, y), press down, and lift. True if every move planned and finished."""
    try:
        move_tip_to(moveit2, logger, (x, y, PEN_UP_Z), cartesian=False)
        pen_down_at(moveit2, logger, x, y)
        pen_up_at(moveit2, logger, x, y)
        return True
    except RuntimeError as error:   # planning or execution failed at this point
        logger.warn(f"({x:.2f}, {y:.2f}) failed: {error}")
        return False


def print_map(results):
    """Print the results as a grid: rows are x (far from the arm at the top), columns are y."""
    header = "   x \\ y  " + " ".join(f"{y:+.2f}" for y in TEST_YS)
    lines = ["", "Reach map (ok = pen down worked, -- = failed):", header]
    # One row per x, farthest first, like looking at the table from behind the arm
    for x in sorted(TEST_XS, reverse=True):
        cells = " ".join("  ok " if results[(x, y)] else "  -- " for y in TEST_YS)
        lines.append(f"   {x:.2f}   {cells}")
    print("\n".join(lines), flush=True)


def main():
    """Run the reach test once MoveIt is up, then return to the ready pose."""
    rclpy.init()
    node = Node("reach_test")
    logger = node.get_logger()
    moveit2 = make_moveit2(node)

    executor = MultiThreadedExecutor(2)
    executor.add_node(node)
    executor_thread = Thread(target=executor.spin, daemon=True)
    executor_thread.start()
    exit_code = 0
    try:
        wait_for_moveit(node, logger)
        move_tip_to(moveit2, logger, READY_TIP, cartesian=False)
        results = {}
        # Visit every grid point and record whether the pen could go down there
        for x in TEST_XS:
            for y in TEST_YS:
                results[(x, y)] = try_point(moveit2, logger, x, y)
        move_tip_to(moveit2, logger, READY_TIP, cartesian=False)
        print_map(results)
    except Exception as error:   # e.g. MoveIt not running or the ready pose unreachable
        logger.error(f"Aborting: {error}")
        exit_code = 1
    finally:
        rclpy.shutdown()
        executor_thread.join(timeout=2.0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

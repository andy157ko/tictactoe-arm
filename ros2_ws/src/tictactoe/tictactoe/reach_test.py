"""M0 check: can the arm draw everywhere the board can be placed, with the marker pointing down?

The board is placed so that every X lies in a ring around the arm's base
(world.REACH_MIN_RADIUS to REACH_MAX_RADIUS, within REACH_MAX_ANGLE of straight
ahead). This test draws a real X (two straight pen-down strokes, as
motion.draw_x does in a game) at points across that ring, then prints a map of
which worked. Each X is turned so one stroke runs straight out from the base:
the hardest way round, and its far end touches the ring's edge.
Pressing the pen down at a point is not enough: a straight stroke near the edge
of the arm's reach can fail even where pen-down works. If any X fails, shrink
the REACH_* limits in world.py.

    ros2 run tictactoe reach_test
"""

import math
import sys
from threading import Thread

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from tictactoe.motion import PEN_UP_Z, draw_x, make_moveit2, move_tip_to, wait_for_moveit
from tictactoe.world import REACH_MAX_ANGLE, REACH_MAX_RADIUS, REACH_MIN_RADIUS, X_HALF_SIZE

RING_STEPS = 5
X_REACH = math.sqrt(2) * X_HALF_SIZE       # how far an X's stroke ends are from its center
# X centers from the inner to the outer edge of the ring (so the stroke ends touch the edges),
# and angles from left (+y) to right (-y)
INNER, OUTER = REACH_MIN_RADIUS + X_REACH, REACH_MAX_RADIUS - X_REACH
TEST_RADII = [INNER + i * (OUTER - INNER) / (RING_STEPS - 1) for i in range(RING_STEPS)]
TEST_ANGLES = [REACH_MAX_ANGLE - i * 2 * REACH_MAX_ANGLE / (RING_STEPS - 1) for i in range(RING_STEPS)]
READY_TIP = (0.30, 0.0, PEN_UP_Z + 0.10)          # tip above the middle of the board area


def x_axes(x, y):
    """The board axes (far, left) that turn an X at (x, y) so one stroke points straight out from the base."""
    angle = math.atan2(y, x) - math.pi / 4      # an X's diagonal is 45 degrees from the board's axes
    far = (math.cos(angle), math.sin(angle))
    left = (-math.sin(angle), math.cos(angle))
    return far, left


def try_point(moveit2, logger, x, y):
    """Draw an X centered at (x, y), as in a game. True if every move planned and finished."""
    try:
        draw_x(moveit2, logger, (x, y), x_axes(x, y))
        return True
    except RuntimeError as error:   # planning or execution failed at this point
        logger.warn(f"({x:.2f}, {y:.2f}) failed: {error}")
        return False


def print_map(results):
    """Print the results as a grid: rows are radii (farthest at the top), columns are angles (left to right)."""
    header = "  radius \\ angle " + " ".join(f"{math.degrees(a):+6.1f}" for a in TEST_ANGLES)
    lines = ["", "Reach map: X centers (ok = the X was drawn, -- = failed):", header]
    # One row per radius, farthest first, like looking at the table from behind the arm
    for radius in reversed(TEST_RADII):
        cells = " ".join("   ok " if results[(radius, a)] else "   -- " for a in TEST_ANGLES)
        lines.append(f"   {radius:.3f} m      {cells}")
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
        # Visit every ring point and record whether the pen could go down there
        for radius in TEST_RADII:
            for angle in TEST_ANGLES:
                x, y = radius * math.cos(angle), radius * math.sin(angle)
                results[(radius, angle)] = try_point(moveit2, logger, x, y)
        move_tip_to(moveit2, logger, READY_TIP, cartesian=False)
        print_map(results)
        if not all(results.values()):
            exit_code = 1
    except Exception as error:   # e.g. MoveIt not running or the ready pose unreachable
        logger.error(f"Aborting: {error}")
        exit_code = 1
    finally:
        rclpy.shutdown()
        executor_thread.join(timeout=2.0)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

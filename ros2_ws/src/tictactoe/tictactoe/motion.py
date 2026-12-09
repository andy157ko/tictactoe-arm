"""Pen motions for a marker pointing straight down at the table.

Adapted from my midterm write_initials.py. move_tip_to() and wait_for_moveit()
are the same; what changed for a board lying flat on the table:
  - the marker points along base_link -z instead of +x (PEN_DOWN_QUAT),
  - the end effector sits MARKER_LENGTH above the tip instead of behind it,
  - pen up / pen down move along z instead of x.

draw_path() and draw_o() are new: they draw a mark on the board with the pen
down, following the points from strokes.py. park() is new too: it takes the arm
out of the camera's view so the board can be read.
"""

import math

from moveit_msgs.srv import GetMotionPlan
from pymoveit2 import MoveIt2

from tictactoe import strokes
from tictactoe.world import BOARD_TOP_Z, MARKER_TIP_Z, O_DRAW_RADIUS, X_HALF_SIZE

MARKER_LENGTH = MARKER_TIP_Z          # end_effector_link -> marker tip (0.222 m)
PRESS_DEPTH = 0.005                   # tip goes this far below the board surface
LIFT_HEIGHT = 0.05                    # pen-up tip height above the board
SPEED_SCALE = 0.2                     # velocity and acceleration scaling for every motion
# 180 degrees about base_link x, so the marker (end_effector_link z) points along base -z (xyzw)
PEN_DOWN_QUAT = (1.0, 0.0, 0.0, 0.0)

PEN_UP_Z = BOARD_TOP_Z + LIFT_HEIGHT
PEN_DOWN_Z = BOARD_TOP_Z - PRESS_DEPTH

# Every joint at zero: the arm straight up above its base, with the marker pointing
# up. The camera's view starts a few centimeters in front of the base (see
# world.camera_sees), so nothing of the arm is in the image.
PARK_JOINTS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

JOINT_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
BASE_LINK = "base_link"
EE_LINK = "end_effector_link"
GROUP_NAME = "arm"


def tip_to_ee(tip_xyz):
    """End effector position for a marker tip position: the marker points down, so the EE is above the tip."""
    x, y, z = tip_xyz
    return (x, y, z + MARKER_LENGTH)


def make_moveit2(node):
    """Create the MoveIt2 interface for the Gen3 Lite arm with the course's speed limit."""
    moveit2 = MoveIt2(
        node=node,
        joint_names=JOINT_NAMES,
        base_link_name=BASE_LINK,
        end_effector_name=EE_LINK,
        group_name=GROUP_NAME,
    )
    moveit2.max_velocity = SPEED_SCALE
    moveit2.max_acceleration = SPEED_SCALE
    return moveit2


def move_tip_to(moveit2, logger, tip_xyz, cartesian):
    """Plan and execute a move of the marker tip to tip_xyz with the marker pointing down.

    Cartesian moves must cover 100% of the straight line; any planning or
    execution failure raises RuntimeError.
    """
    ee_xyz = tip_to_ee(tip_xyz)
    kind = "cartesian" if cartesian else "free"
    logger.info(
        f"[{kind}] tip=({tip_xyz[0]:.3f}, {tip_xyz[1]:.3f}, {tip_xyz[2]:.3f}) "
        f"-> ee=({ee_xyz[0]:.3f}, {ee_xyz[1]:.3f}, {ee_xyz[2]:.3f})"
    )
    trajectory = moveit2.plan(
        position=list(ee_xyz),
        quat_xyzw=list(PEN_DOWN_QUAT),
        cartesian=cartesian,
        cartesian_fraction_threshold=1.0 if cartesian else 0.0,
    )
    # No trajectory means MoveIt could not plan the full move
    if trajectory is None:
        raise RuntimeError(f"Planning failed ({kind}) for tip target {tip_xyz}")
    moveit2.execute(trajectory)
    # Stop if the controller reports the motion didn't finish
    if not moveit2.wait_until_executed():
        raise RuntimeError(f"Execution failed ({kind}) for tip target {tip_xyz}")


def pen_up_at(moveit2, logger, x, y, cartesian=True):
    """Move the tip to (x, y) at pen-up height, LIFT_HEIGHT above the board."""
    move_tip_to(moveit2, logger, (x, y, PEN_UP_Z), cartesian=cartesian)


def pen_down_at(moveit2, logger, x, y):
    """Move the tip straight down at (x, y) until it is PRESS_DEPTH below the board surface."""
    move_tip_to(moveit2, logger, (x, y, PEN_DOWN_Z), cartesian=True)


def draw_path(moveit2, logger, points, on_segment=None):
    """Draw one stroke: lower the pen at the first of `points` (x, y), move it through the rest, and lift it.

    Every move with the pen down is a straight line. on_segment(start, end), if
    given, is called after each one is drawn, to put the ink on the board (the
    simulated marker leaves none). The pen is lifted even if a move fails, so
    the arm is never left pressing on the board.
    """
    start = points[0]
    pen_up_at(moveit2, logger, *start, cartesian=False)
    try:
        pen_down_at(moveit2, logger, *start)
        # Drag the tip from each point to the next
        for start, end in zip(points, points[1:]):
            move_tip_to(moveit2, logger, (end[0], end[1], PEN_DOWN_Z), cartesian=True)
            if on_segment is not None:
                on_segment(start, end)
    except RuntimeError:
        # Lift from wherever the tip actually got to: the start of the move that failed
        try:
            pen_up_at(moveit2, logger, *start)
        except RuntimeError as lift_error:
            logger.error(f"Could not lift the pen: {lift_error}")
        raise
    pen_up_at(moveit2, logger, *points[-1])


def draw_o(moveit2, logger, center_xy, on_segment=None):
    """Draw an O around center_xy (a cell's center in base_link). on_segment is as in draw_path()."""
    # Start at the point of the ring nearest the arm's base, the easiest one to reach
    toward_base = math.atan2(-center_xy[1], -center_xy[0])
    points = strokes.circle_points(center_xy, O_DRAW_RADIUS, start_angle=toward_base)
    draw_path(moveit2, logger, points, on_segment)


def draw_x(moveit2, logger, center_xy, axes, on_segment=None):
    """draw an x on a cell. axes come from strokes.board_axes()."""
    # two seperate strokes, so the pen comes up between the diagonals
    for start, end in strokes.x_strokes(center_xy, X_HALF_SIZE, *axes):
        # the same straight line, in a few pieces, so the ink shows up along it as the pen goes
        draw_path(moveit2, logger, strokes.split_line(start, end), on_segment)


def park(moveit2, logger):
    """Move the arm to PARK_JOINTS, out of the camera's view. Raises RuntimeError if the move fails."""
    logger.info("[park] moving out of the camera's view")
    trajectory = moveit2.plan(joint_positions=list(PARK_JOINTS))
    if trajectory is None:
        raise RuntimeError("Planning failed for the park pose")
    moveit2.execute(trajectory)
    if not moveit2.wait_until_executed():
        raise RuntimeError("Execution failed for the park pose")


def wait_for_moveit(node, logger, timeout_s=30.0):
    """Block until MoveIt's planning service is up (from the midterm)."""
    client = node.create_client(GetMotionPlan, "plan_kinematic_path")
    waited = 0.0
    # Check every 2 s and log progress, so a missing MoveIt is obvious instead of silent
    while not client.wait_for_service(timeout_sec=2.0):
        waited += 2.0
        logger.info("Waiting for MoveIt planning service...")
        if waited >= timeout_s:
            raise RuntimeError("MoveIt planning service not available. Is kinova-sim-moveit running?")
    node.destroy_client(client)

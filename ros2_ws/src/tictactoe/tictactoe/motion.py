"""Pen motions for a marker pointing straight down at the table.

Adapted from my midterm write_initials.py. move_tip_to() and wait_for_moveit()
are the same; what changed for a board lying flat on the table:
  - the marker points along base_link -z instead of +x (PEN_DOWN_QUAT),
  - the end effector sits MARKER_LENGTH above the tip instead of behind it,
  - pen up / pen down move along z instead of x.
"""

from moveit_msgs.srv import GetMotionPlan
from pymoveit2 import MoveIt2

from tictactoe.world import BOARD_TOP_Z, MARKER_TIP_Z

MARKER_LENGTH = MARKER_TIP_Z          # end_effector_link -> marker tip (0.222 m)
PRESS_DEPTH = 0.005                   # tip goes this far below the board surface
LIFT_HEIGHT = 0.05                    # pen-up tip height above the board
SPEED_SCALE = 0.2                     # velocity and acceleration scaling for every motion
# 180 degrees about base_link x, so the marker (end_effector_link z) points along base -z (xyzw)
PEN_DOWN_QUAT = (1.0, 0.0, 0.0, 0.0)

PEN_UP_Z = BOARD_TOP_Z + LIFT_HEIGHT
PEN_DOWN_Z = BOARD_TOP_Z - PRESS_DEPTH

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

"""Adding and removing models in the running Gazebo world, and the ink the pen leaves.

Gazebo's own services are called with the `gz service` command, as sim.launch.py
does for the window's camera. Positions are given in base_link; Gazebo's world
frame is base_link raised by GAZEBO_BASE_HEIGHT.
"""

import math
import re
import subprocess

from tictactoe import world

INK_TRIES = 3            # Gazebo sometimes does not answer in time while the arm is moving; ask again
OUR_MODEL = re.compile(rf"\b(?:{world.MARK_MODEL_PREFIX}|{world.INK_MODEL_PREFIX})\w+")


def gz_service(service, request_type, request):
    """Call one of the Gazebo world's services that reply with a Boolean. True if Gazebo accepted the request."""
    result = subprocess.run(
        ["gz", "service", "-s", f"/world/{world.WORLD_NAME}/{service}",
         "--reqtype", f"gz.msgs.{request_type}", "--reptype", "gz.msgs.Boolean",
         "--timeout", "2000", "--req", request],
        capture_output=True, text=True)
    return "true" in result.stdout


def create_request(sdf, name, x, y, yaw):
    """The gz.msgs.EntityFactory request (protobuf text) that puts a model on the board's surface at base_link (x, y)."""
    z = world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT
    # The SDF uses only single quotes, so it can sit inside the request's double quotes
    return (f'sdf: "{sdf}" name: "{name}" allow_renaming: false '
            f"pose: {{position: {{x: {x}, y: {y}, z: {z}}}, "
            f"orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}")


def remove_request(name):
    """The gz.msgs.Entity request (protobuf text) that removes a model."""
    return f'name: "{name}" type: MODEL'


def spawn_on_board(sdf, name, x, y, yaw):
    """Put a model on the board's surface at base_link (x, y), turned by yaw. True if Gazebo accepted it."""
    return gz_service("create", "EntityFactory", create_request(sdf, name, x, y, yaw))


def remove_model(name):
    """Remove a model by name. True if Gazebo accepted the request."""
    return gz_service("remove", "Entity", remove_request(name))


def marks_in_world():
    """Names of every mark and piece of ink now in Gazebo, or None if Gazebo's model list could not be read."""
    result = subprocess.run(["gz", "model", "--list"], capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        return None
    return sorted(set(OUR_MODEL.findall(result.stdout)))


class Ink:
    """The ink the pen leaves on the board, since the simulated marker leaves none.

    Pass `segment` to motion.draw_path() as on_segment: after each straight move
    with the pen down, it puts a strip of the mark's color where the tip went.
    """

    def __init__(self, mark, cell, logger=None):
        self.mark = mark             # "O" (blue) or "X" (red)
        self.cell = cell
        self.logger = logger
        self.count = 0               # strips laid so far; also numbers their models

    def segment(self, start, end):
        """Lay ink along the straight move from start to end, (x, y) in base_link."""
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        name = world.ink_model_name(self.cell, self.count)
        self.count += 1
        sdf = world.ink_sdf(self.mark, name, length)
        # The name cannot be used twice, so asking again never lays the same strip twice
        for _ in range(INK_TRIES):
            if spawn_on_board(sdf, name, (start[0] + end[0]) / 2, (start[1] + end[1]) / 2,
                              math.atan2(end[1] - start[1], end[0] - start[0])):
                return
            # Gazebo may have made the strip and only answered too late
            if name in (marks_in_world() or []):
                return
        # A missing strip leaves a gap in the mark but should not stop the arm
        if self.logger is not None:
            self.logger.warn(f"Gazebo did not take ink strip {name}.")

"""Adding and removing models in the running Gazebo world, and the ink the pen leaves.

Gazebo's own services are called with the `gz service` command, as sim.launch.py
does for the window's camera. Positions are given in base_link; Gazebo's world
frame is base_link raised by GAZEBO_BASE_HEIGHT.

The ink shows up twice. While the arm draws, each pen move is shown at once as
a marker in the Gazebo window (a preview only the window draws, so the server
and the camera are not touched). Once the mark is done and the arm has parked,
the ink is added as one model, which the camera can see.
"""

import math
import re
import subprocess

from tictactoe import world

INK_TRIES = 3            # Gazebo sometimes does not answer in time; ask again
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


PREVIEW_SERVICE = "/marker_array"     # served by the Gazebo window's Marker Manager
PREVIEW_PREFIX = "ttt_preview_"       # + the cell number: one marker namespace per cell


def _rgba(color):
    """'r g b a' (an SDF color) as the text of a gz.msgs.Color."""
    r, g, b, a = color.split()
    return f"{{r: {r}, g: {g}, b: {b}, a: {a}}}"


def _marker(namespace, marker_id, shape, x, y, yaw, scale, mark):
    """One gz.msgs.Marker (protobuf text): a flat shape on the board in the mark's color, just above the ink layer."""
    color, emissive = world.MARK_COLORS[mark]
    # Just above where the ink model goes, so the two don't flicker into each other
    z = world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT + 1.5 * world.MARK_LAYER
    sx, sy, sz = scale
    return (f'marker {{action: ADD_MODIFY, ns: "{namespace}", id: {marker_id}, type: {shape}, '
            f"pose: {{position: {{x: {x}, y: {y}, z: {z}}}, orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}}}, "
            f"scale: {{x: {sx}, y: {sy}, z: {sz}}}, "
            f"material: {{ambient: {_rgba(color)}, diffuse: {_rgba(color)}, emissive: {_rgba(emissive)}}}}}")


def preview_request(mark, cell, index, start, end):
    """The gz.msgs.Marker_V request that shows one pen move's ink in the Gazebo window: a strip and a round end."""
    namespace = f"{PREVIEW_PREFIX}{cell}"
    length = math.hypot(end[0] - start[0], end[1] - start[1])
    yaw = math.atan2(end[1] - start[1], end[0] - start[0])
    width = world.MARK_LINE_WIDTH
    strip = _marker(namespace, 2 * index, "BOX", (start[0] + end[0]) / 2, (start[1] + end[1]) / 2, yaw,
                    (length, width, world.MARK_LAYER), mark)
    # A round end where the move stopped joins it to the next move; the first move gets one at its start too
    ends = [_marker(namespace, 2 * index + 1, "CYLINDER", end[0], end[1], 0.0, (width, width, world.MARK_LAYER), mark)]
    if index == 0:
        ends.append(_marker(namespace, 10000, "CYLINDER", start[0], start[1], 0.0, (width, width, world.MARK_LAYER), mark))
    return " ".join([strip] + ends)


def _send_preview(request):
    """Send a marker request without waiting for the answer, so the arm never waits on the window. False if gz is missing."""
    try:
        subprocess.Popen(
            ["gz", "service", "-s", PREVIEW_SERVICE, "--reqtype", "gz.msgs.Marker_V",
             "--reptype", "gz.msgs.Boolean", "--timeout", "1000", "--req", request],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:      # no gz command: the preview is only for show, so carry on
        return False


def show_preview(mark, cell, index, start, end):
    """Show one pen move's ink in the Gazebo window right away (not seen by the camera)."""
    return _send_preview(preview_request(mark, cell, index, start, end))


def clear_previews():
    """Remove every ink preview from the Gazebo window."""
    return _send_preview("marker {action: DELETE_ALL}")


class Ink:
    """The ink the pen leaves on the board, since the simulated marker leaves none.

    Pass `segment` to motion.draw_path() as on_segment: it shows each straight
    move made with the pen down in the Gazebo window right away (show_preview),
    and remembers it. Once the mark is finished and the arm has parked, `lay()`
    puts all of it in Gazebo as one model, for the camera. Adding a model for
    every move while the arm was drawing froze Gazebo. A drawing that fails is
    never laid, so a retried move does not leave half a mark for the camera.
    """

    def __init__(self, mark, cell, logger=None):
        self.mark = mark             # "O" (blue) or "X" (red)
        self.cell = cell
        self.logger = logger
        self.segments = []           # the pen's straight moves so far, ((x0, y0), (x1, y1)) in base_link

    def segment(self, start, end):
        """Show the straight move from start to end, (x, y) in base_link, in the window, and remember it."""
        # A retried drawing numbers its moves from 0 again, so its preview replaces the failed one's
        show_preview(self.mark, self.cell, len(self.segments), start, end)
        self.segments.append((tuple(start), tuple(end)))

    def lay(self):
        """Put the whole mark's ink on the board in one Gazebo request. True if Gazebo has it."""
        if not self.segments:
            return False
        name = world.ink_model_name(self.cell)
        sdf = world.ink_sdf(self.mark, name, self.segments)
        # The name cannot be used twice, so asking again never lays the ink twice
        for _ in range(INK_TRIES):
            if spawn_on_board(sdf, name, 0.0, 0.0, 0.0):
                return True
            # Gazebo may have made it and only answered too late
            if name in (marks_in_world() or []):
                return True
        # Missing ink means the camera won't read the mark, but it should not stop the arm
        if self.logger is not None:
            self.logger.warn(f"Gazebo did not take the ink {name}.")
        return False

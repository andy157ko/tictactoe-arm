"""Geometry of the tic-tac-toe station, in base_link (meters), and its Gazebo models.

The table, mounting plate, and quick mount are the midterm station's
(whiteboard_setup.station) without the whiteboard, so the arm sits exactly where
it did in the midterm. The board lies flat on the table at a random pose, and an
RGB-D camera looks straight down at the area the board can be in.

Gazebo's world frame is base_link raised by GAZEBO_BASE_HEIGHT (0.30 m).
"""

import math

from whiteboard_setup.station import (
    GAZEBO_BASE_HEIGHT,
    MARKER_TIP_Z,
    QUICK_MOUNT_SIZE,
    PLATE_SIZE,
    TABLE_TOP_Z,
    planning_scene_boxes,
)

# Re-exported so the rest of the package imports geometry from one place.
__all__ = ["GAZEBO_BASE_HEIGHT", "MARKER_TIP_Z", "TABLE_TOP_Z"]

WORLD_NAME = "tictactoe"
STATION_MODEL = "ttt_station"
# Darker than the midterm's light wood so the white board stands out to the camera.
TABLE_COLOR = "0.35 0.28 0.20 1"

# --- Board -------------------------------------------------------------------
BOARD_MODEL = "ttt_board"
BOARD_SIZE = 0.18                    # side of the square board: 6 cm cells
CELL_SIZE = BOARD_SIZE / 3
BOARD_THICKNESS = 0.003
BOARD_TOP_Z = TABLE_TOP_Z + BOARD_THICKNESS   # the plane the pen draws on
GRID_LINE_WIDTH = 0.004
BOARD_COLOR = "0.97 0.97 0.97 1"
BOARD_EMISSIVE = "0.4 0.4 0.4 1"     # keeps the board white in shadow

X_HALF_SIZE = 0.018                  # an X spans 3.6 cm of a 6 cm cell

# --- Marks -------------------------------------------------------------------
# Flat colored shapes on the board for the camera to read: a blue ring for the
# player's O, two red bars for the robot's X. Each mark is its own model, under
# 1 mm tall so it does not change the depth the camera measures on the board,
# and partly emissive so it keeps its color in shadow.
MARK_MODEL_PREFIX = "ttt_mark_"      # + the cell number: one mark per cell
MARK_LINE_WIDTH = 0.006              # width of the ring and of the X's bars (about 4 pixels)
MARK_LAYER = 0.0004                  # thickness of one layer of a mark
O_RADIUS = 0.020                     # outer radius: a 4 cm ring in a 6 cm cell
O_DRAW_RADIUS = O_RADIUS - MARK_LINE_WIDTH / 2   # the circle the pen's tip follows: the middle of the ring's line
O_COLOR = "0.05 0.15 0.90 1"
O_EMISSIVE = "0.0 0.05 0.40 1"
X_COLOR = "0.90 0.05 0.05 1"
X_EMISSIVE = "0.40 0.0 0.0 1"
MARK_COLORS = {"O": (O_COLOR, O_EMISSIVE), "X": (X_COLOR, X_EMISSIVE)}
INK_MODEL_PREFIX = "ttt_ink_"        # + the cell number: the ink the pen left drawing that cell's mark

# --- Random board placement ----------------------------------------------------
# The arm's reach is roughly a ring around its base, not a box. In the first reach
# test, pen-down worked at every point up to 0.49 m from the base (0.43, +-0.23)
# and failed at 0.53 m and beyond. But in a game, a straight X stroke out to
# 0.44 m failed partway (MoveIt planned 81% of it), so the edge was pulled in
# from 0.47 to 0.42 m. A board pose is accepted when every X it could
# need lies in the ring REACH_MIN_RADIUS..REACH_MAX_RADIUS and within
# REACH_MAX_ANGLE of straight ahead, and the whole board is on the table, clear of
# the arm's mounting plate. Check the ring with `ros2 run tictactoe reach_test`,
# which draws a real X at points across it.
REACH_MIN_RADIUS = 0.20
REACH_MAX_RADIUS = 0.42
REACH_MAX_ANGLE = math.radians(45.0)
BOARD_YAW_RANGE = (-math.radians(45.0), math.radians(45.0))   # a square repeats every 90 degrees
TABLE_EDGE_MARGIN = 0.02             # keep the board this far inside the table's edges
PLATE_MARGIN = 0.02                  # and this far from the mounting plate


def _rotate(local_x, local_y, yaw):
    """A board-frame offset rotated by the board's yaw into base_link."""
    return (math.cos(yaw) * local_x - math.sin(yaw) * local_y,
            math.sin(yaw) * local_x + math.cos(yaw) * local_y)


def board_corners(x, y, yaw):
    """base_link (x, y) of the 4 board corners for a board centered at (x, y) with the given yaw."""
    half = BOARD_SIZE / 2
    corners = []
    # The four combinations of +-half along the board's own axes
    for local_x, local_y in ((half, half), (half, -half), (-half, -half), (-half, half)):
        dx, dy = _rotate(local_x, local_y, yaw)
        corners.append((x + dx, y + dy))
    return corners


def wrap_quarter_turn(angle):
    """An angle in [-45, 45) degrees (radians): a square board looks the same every 90 degrees."""
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


def cell_center(x, y, yaw, cell):
    """base_link (x, y) of the center of cell 0-8 on a board centered at (x, y) with the given yaw.

    Cells are numbered as the detector numbers them (vision.py): row by row from
    the far-left corner as seen from behind the arm, so cell 0 is far (+x) and
    left (+y) and cell 8 is near and right.
    """
    row, column = divmod(cell, 3)
    # Wrapping the yaw picks the board axis that points away from the arm as "far"
    dx, dy = _rotate((1 - row) * CELL_SIZE, (1 - column) * CELL_SIZE, wrap_quarter_turn(yaw))
    return x + dx, y + dy


def x_stroke_points(x, y, yaw):
    """base_link (x, y) of the ends of every X stroke the arm could draw on this board."""
    points = []
    # Each cell's center, then the 4 ends of the X's two diagonals around it
    for row in (-1, 0, 1):
        for column in (-1, 0, 1):
            for corner_x, corner_y in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                dx, dy = _rotate(row * CELL_SIZE + corner_x * X_HALF_SIZE,
                                 column * CELL_SIZE + corner_y * X_HALF_SIZE, yaw)
                points.append((x + dx, y + dy))
    return points


def board_pose_ok(x, y, yaw):
    """True if every X stroke is reachable and the board sits on the table, clear of the mounting plate."""
    # Every stroke end must be inside the reachable ring
    for px, py in x_stroke_points(x, y, yaw):
        radius, angle = math.hypot(px, py), abs(math.atan2(py, px))
        if not (REACH_MIN_RADIUS <= radius <= REACH_MAX_RADIUS and angle <= REACH_MAX_ANGLE):
            return False
    table = scene_boxes()["table"]
    (table_size_x, table_size_y, _), (table_x, table_y, _) = table
    plate_half = scene_boxes()["mount_plate"][0][0] / 2 + PLATE_MARGIN
    # Every board corner must be on the table and outside the plate
    for cx, cy in board_corners(x, y, yaw):
        if abs(cx - table_x) > table_size_x / 2 - TABLE_EDGE_MARGIN:
            return False
        if abs(cy - table_y) > table_size_y / 2 - TABLE_EDGE_MARGIN:
            return False
        if abs(cx) < plate_half and abs(cy) < plate_half:
            return False
    return True


def random_board_pose(rng, max_tries=10000):
    """A random (x, y, yaw) that passes board_pose_ok: draw from the ring around the arm and keep the first that fits."""
    # Rejection sampling: try random poses until one fits
    for _ in range(max_tries):
        # sqrt makes every area of the ring equally likely, not just every radius
        radius = math.sqrt(rng.uniform(REACH_MIN_RADIUS ** 2, REACH_MAX_RADIUS ** 2))
        angle = rng.uniform(-REACH_MAX_ANGLE, REACH_MAX_ANGLE)
        yaw = rng.uniform(*BOARD_YAW_RANGE)
        x, y = radius * math.cos(angle), radius * math.sin(angle)
        if board_pose_ok(x, y, yaw):
            return x, y, yaw
    raise RuntimeError("No reachable board pose found; check the REACH_* limits in world.py")

# --- Overhead camera ---------------------------------------------------------
CAMERA_MODEL = "ttt_camera"
CAMERA_GZ_TOPIC = "ttt_camera"       # Gazebo publishes ttt_camera/image, /depth_image, /camera_info
CAMERA_X = 0.36                      # above the middle of the board's range
CAMERA_Y = 0.0
CAMERA_Z = TABLE_TOP_Z + 0.75        # 0.75 m above the table: sees about 0.87 x 0.65 m
CAMERA_PITCH = math.pi / 2           # lens pointing straight down
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_HFOV = 1.047                  # 60 degrees
CAMERA_RATE = 10                     # images per second


def camera_sees(x, y, z):
    """True if the base_link point (x, y, z) is inside the camera's field of view, so it could hide the board."""
    below = CAMERA_Z - z                 # how far the point is under the lens
    if below <= 0:
        return False
    # The image's width runs along y and its height along x
    half_y = below * math.tan(CAMERA_HFOV / 2)
    half_x = half_y * CAMERA_HEIGHT / CAMERA_WIDTH
    return abs(x - CAMERA_X) <= half_x and abs(y - CAMERA_Y) <= half_y


def scene_boxes() -> dict:
    """MoveIt collision boxes (id -> (size, center) in base_link): the midterm's, minus the whiteboard."""
    return {name: box for name, box in planning_scene_boxes().items() if name != "whiteboard"}


def _shape(name: str, shape: str, center, rgba: str, collide: bool = True,
           emissive: str = "0 0 0 1", yaw: float = 0.0) -> str:
    """SDF for one visual (and collision) of the given shape, centered at `center` and turned by `yaw` in its model's frame."""
    x, y, z = center
    pose = f"<pose>{x} {y} {z} 0 0 {yaw}</pose>"
    geometry = f"<geometry>{shape}</geometry>"
    visual = (f"<visual name='{name}'>{pose}{geometry}"
              f"<material><ambient>{rgba}</ambient><diffuse>{rgba}</diffuse>"
              f"<emissive>{emissive}</emissive></material></visual>")
    # Lines drawn on a surface have no collision, so they don't affect physics
    if not collide:
        return visual
    return f"<collision name='{name}'>{pose}{geometry}</collision>{visual}"


def _box(name: str, size, center, rgba: str, collide: bool = True,
         emissive: str = "0 0 0 1", yaw: float = 0.0) -> str:
    """SDF for one box visual (and collision) centered at `center` in its model's frame."""
    sx, sy, sz = size
    return _shape(name, f"<box><size>{sx} {sy} {sz}</size></box>", center, rgba, collide, emissive, yaw)


def _disc(name: str, radius: float, thickness: float, center, rgba: str, emissive: str) -> str:
    """SDF for one flat disc visual (no collision) centered at `center` in its model's frame."""
    shape = f"<cylinder><radius>{radius}</radius><length>{thickness}</length></cylinder>"
    return _shape(name, shape, center, rgba, collide=False, emissive=emissive)


def _model_element(name: str, body: str) -> str:
    """One static <model> element holding the given links."""
    return f"<model name='{name}'><static>true</static>{body}</model>"


def _model(name: str, body: str) -> str:
    """A complete SDF document for one static model, for spawning with ros_gz_sim create."""
    return f"<?xml version='1.0'?><sdf version='1.8'>{_model_element(name, body)}</sdf>"


def _station_links() -> str:
    """The station's link: table, mounting plate, and quick mount, in Gazebo world coordinates."""
    boxes = scene_boxes()
    parts = []
    # Shift each base_link center up into Gazebo's world frame
    for name, rgba in (("table", TABLE_COLOR), ("mount_plate", "0.8 0.81 0.83 1")):
        size, (x, y, z) = boxes[name]
        parts.append(_box(name, size, (x, y, z + GAZEBO_BASE_HEIGHT), rgba))
    quick_mount_z = TABLE_TOP_Z + PLATE_SIZE[2] + QUICK_MOUNT_SIZE[2] / 2 + GAZEBO_BASE_HEIGHT
    parts.append(_box("quick_mount", QUICK_MOUNT_SIZE, (0.0, 0.0, quick_mount_z), "0.05 0.05 0.05 1"))
    return f"<link name='station'>{''.join(parts)}</link>"


def board_sdf() -> str:
    """The board in its own frame: origin at its center on the table, z up.

    A white square with four black grid lines. Spawn it with the pose of its center.
    """
    half_cell = CELL_SIZE / 2
    line_z = BOARD_THICKNESS + 0.00025      # lines sit just on top of the white surface
    parts = [_box("surface", (BOARD_SIZE, BOARD_SIZE, BOARD_THICKNESS),
                  (0.0, 0.0, BOARD_THICKNESS / 2), BOARD_COLOR, emissive=BOARD_EMISSIVE)]
    # Two lines along the board's x axis and two along its y axis, a cell apart
    for i, offset in enumerate((-half_cell, half_cell)):
        parts.append(_box(f"line_x{i}", (BOARD_SIZE, GRID_LINE_WIDTH, 0.0005),
                          (0.0, offset, line_z), "0.02 0.02 0.02 1", collide=False))
        parts.append(_box(f"line_y{i}", (GRID_LINE_WIDTH, BOARD_SIZE, 0.0005),
                          (offset, 0.0, line_z), "0.02 0.02 0.02 1", collide=False))
    return _model(BOARD_MODEL, f"<link name='board'>{''.join(parts)}</link>")


def ink_model_name(cell: int) -> str:
    """The Gazebo model name of the ink the pen left drawing a mark in cell 0-8."""
    return f"{INK_MODEL_PREFIX}{cell}"


def ink_sdf(mark: str, name: str, segments) -> str:
    """The ink a whole mark leaves, in the color of an "O" or an "X": one strip with round ends per straight pen move.

    segments: the pen's straight moves, ((x0, y0), (x1, y1)) in base_link. Spawn
    the model at base_link (0, 0) with no yaw, so each strip lands where the pen
    went. All the strips are one model, so Gazebo is asked to add one thing per
    mark: adding a model for every move (about 20 for an O) while the camera was
    rendering froze Gazebo. The round ends (the pen's tip is round) join the
    strips without a gap, whatever the angle between them.
    """
    if mark not in MARK_COLORS:
        raise ValueError(f"mark must be 'O' or 'X', not {mark!r}")
    if not segments:
        raise ValueError("a mark needs at least one segment of ink")
    color, emissive = MARK_COLORS[mark]
    z = MARK_LAYER / 2
    parts = []
    # A strip along each move, and a disc of the line's width at each of its ends
    for i, ((x0, y0), (x1, y1)) in enumerate(segments):
        length = math.hypot(x1 - x0, y1 - y0)
        yaw = math.atan2(y1 - y0, x1 - x0)
        parts.append(_box(f"strip{i}", (length, MARK_LINE_WIDTH, MARK_LAYER), ((x0 + x1) / 2, (y0 + y1) / 2, z),
                          color, collide=False, emissive=emissive, yaw=yaw))
        for j, (end_x, end_y) in enumerate(((x0, y0), (x1, y1))):
            parts.append(_disc(f"end{i}_{j}", MARK_LINE_WIDTH / 2, MARK_LAYER, (end_x, end_y, z), color, emissive))
    return _model(name, f"<link name='ink'>{''.join(parts)}</link>")


def mark_model_name(cell: int) -> str:
    """The Gazebo model name of the mark in cell 0-8."""
    return f"{MARK_MODEL_PREFIX}{cell}"


def mark_sdf(mark: str, cell: int) -> str:
    """An "O" or "X" for cell 0-8, in its own frame: origin at the cell's center on the board surface, z up.

    Spawn it at the cell's center, at BOARD_TOP_Z, with the board's yaw. The X's
    bars end at the same points as the arm's strokes (x_stroke_points).
    """
    if mark == "O":
        # SDF has no ring shape: a blue disc with a smaller board-colored disc on top leaves a ring
        parts = [
            _disc("ring", O_RADIUS, MARK_LAYER, (0.0, 0.0, MARK_LAYER / 2), O_COLOR, O_EMISSIVE),
            _disc("hole", O_RADIUS - MARK_LINE_WIDTH, MARK_LAYER, (0.0, 0.0, 1.5 * MARK_LAYER),
                  BOARD_COLOR, BOARD_EMISSIVE),
        ]
    elif mark == "X":
        # One bar along each diagonal of the square the X spans
        length = 2 * math.sqrt(2) * X_HALF_SIZE
        parts = [_box(f"stroke{i}", (length, MARK_LINE_WIDTH, MARK_LAYER), (0.0, 0.0, MARK_LAYER / 2),
                      X_COLOR, collide=False, emissive=X_EMISSIVE, yaw=yaw)
                 for i, yaw in enumerate((math.pi / 4, -math.pi / 4))]
    else:
        raise ValueError(f"mark must be 'O' or 'X', not {mark!r}")
    return _model(mark_model_name(cell), f"<link name='mark'>{''.join(parts)}</link>")


def _camera_links() -> str:
    """The overhead RGB-D camera's link, looking straight down, in Gazebo world coordinates."""
    z_world = CAMERA_Z + GAZEBO_BASE_HEIGHT
    clip = "<clip><near>0.05</near><far>3.0</far></clip>"
    sensor = (
        "<sensor name='rgbd' type='rgbd_camera'>"
        f"<always_on>1</always_on><update_rate>{CAMERA_RATE}</update_rate>"
        f"<visualize>true</visualize><topic>{CAMERA_GZ_TOPIC}</topic>"
        f"<camera><horizontal_fov>{CAMERA_HFOV}</horizontal_fov>"
        f"<image><width>{CAMERA_WIDTH}</width><height>{CAMERA_HEIGHT}</height><format>R8G8B8</format></image>"
        f"{clip}<depth_camera>{clip}</depth_camera></camera>"
        "</sensor>"
    )
    # The body sits behind the lens (camera -x), so the camera does not see its own box
    body = _box("body", (0.03, 0.09, 0.025), (-0.03, 0.0, 0.0), "0.1 0.1 0.1 1", collide=False)
    return (f"<link name='link'><pose>{CAMERA_X} {CAMERA_Y} {z_world} 0 {CAMERA_PITCH} 0</pose>"
            f"{body}{sensor}</link>")


def world_sdf(with_camera: bool = True) -> str:
    """The Gazebo world: empty.sdf's systems, light, and ground, plus the station and the camera.

    The Sensors system (which renders the camera) must be a world plugin loaded
    at startup. Loading it from a model spawned later crashed Gazebo (it picked
    the old Ogre 1 engine next to the GUI's Ogre 2). with_camera=False leaves out
    the camera and the Sensors system, to test the arm without any rendering sensor.
    """
    system_list = [
        ("physics", "Physics", ""),
        ("user-commands", "UserCommands", ""),
        ("scene-broadcaster", "SceneBroadcaster", ""),
        ("contact", "Contact", ""),
    ]
    # The camera needs the Sensors system to render its images
    if with_camera:
        system_list.append(("sensors", "Sensors", "<render_engine>ogre2</render_engine>"))
    systems = "".join(
        f"<plugin filename='gz-sim-{name}-system' name='gz::sim::systems::{cls}'>{inner}</plugin>"
        for name, cls, inner in system_list
    )
    sun = ("<light type='directional' name='sun'><cast_shadows>true</cast_shadows>"
           "<pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular>"
           "<attenuation><range>1000</range><constant>0.9</constant><linear>0.01</linear>"
           "<quadratic>0.001</quadratic></attenuation><direction>-0.5 0.1 -0.9</direction></light>")
    ground = ("<model name='ground_plane'><static>true</static><link name='link'>"
              "<collision name='collision'><geometry><plane><normal>0 0 1</normal><size>100 100</size>"
              "</plane></geometry></collision>"
              "<visual name='visual'><geometry><plane><normal>0 0 1</normal><size>100 100</size>"
              "</plane></geometry><material><ambient>0.8 0.8 0.8 1</ambient><diffuse>0.8 0.8 0.8 1</diffuse>"
              "<specular>0.8 0.8 0.8 1</specular></material></visual></link></model>")
    physics = ("<physics name='1ms' type='ignored'><max_step_size>0.001</max_step_size>"
               "<real_time_factor>1.0</real_time_factor></physics>")
    return (f"<?xml version='1.0'?><sdf version='1.8'><world name='{WORLD_NAME}'>"
            f"{physics}{systems}{sun}{ground}"
            f"{_model_element(STATION_MODEL, _station_links())}"
            f"{_model_element(CAMERA_MODEL, _camera_links()) if with_camera else ''}"
            "</world></sdf>")

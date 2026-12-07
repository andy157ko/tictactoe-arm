"""Drawn images of what the overhead camera sees, for testing vision.py without Gazebo.

render() draws the table, the board at a given pose, and any marks on it, as the
camera in world.py would see them: straight down from 0.75 m, the top of the
image toward +x and its left toward +y. The exact answer for each image comes
from board_corners_px().

The sizes and colors below copy world.py, which cannot be imported without the
course packages. The mark colors are estimates of how Gazebo renders them.
"""

import math

import cv2
import numpy as np

# Camera (world.py CAMERA_*)
IMAGE_WIDTH, IMAGE_HEIGHT = 640, 480
FOCAL_PX = (IMAGE_WIDTH / 2) / math.tan(1.047 / 2)
CAMERA_X, CAMERA_Y = 0.36, 0.0
CAMERA_TO_BOARD = 0.75 - 0.003          # camera height above the table, less the board's thickness

# Board and marks (world.py)
BOARD_SIZE = 0.18
CELL_SIZE = BOARD_SIZE / 3
GRID_LINE_WIDTH = 0.004
X_HALF_SIZE = 0.018
MARK_LINE_WIDTH = 0.006
O_RADIUS = 0.020

# Colors as the camera sees them (RGB)
TABLE_RGB = (143, 119, 95)              # gray level about 123, as measured in Gazebo
BOARD_RGB = (255, 255, 255)
LINE_RGB = (5, 5, 5)
O_RGB = (52, 110, 255)
X_RGB = (255, 52, 52)

SUPERSAMPLE = 4                         # draw this many times larger, then shrink, for smooth edges


def wrap_quarter_turn(angle):
    """An angle in [-45, 45) degrees (radians), as in vision.py."""
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


def to_pixels(points_xy):
    """Image (u, v) of base_link (x, y) points on the board's surface."""
    points_xy = np.asarray(points_xy, dtype=np.float64)
    u = IMAGE_WIDTH / 2 - FOCAL_PX * (points_xy[..., 1] - CAMERA_Y) / CAMERA_TO_BOARD
    v = IMAGE_HEIGHT / 2 - FOCAL_PX * (points_xy[..., 0] - CAMERA_X) / CAMERA_TO_BOARD
    return np.stack([u, v], axis=-1)


def to_base(pixels_uv):
    """base_link (x, y) on the board's surface of image (u, v) points: the reverse of to_pixels."""
    pixels_uv = np.asarray(pixels_uv, dtype=np.float64)
    x = CAMERA_X - (pixels_uv[..., 1] - IMAGE_HEIGHT / 2) * CAMERA_TO_BOARD / FOCAL_PX
    y = CAMERA_Y - (pixels_uv[..., 0] - IMAGE_WIDTH / 2) * CAMERA_TO_BOARD / FOCAL_PX
    return np.stack([x, y], axis=-1)


def board_to_base(local_xy, x, y, yaw):
    """base_link (x, y) of points given in the board's own frame."""
    local_xy = np.asarray(local_xy, dtype=np.float64)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    return np.stack([x + cos_yaw * local_xy[..., 0] - sin_yaw * local_xy[..., 1],
                     y + sin_yaw * local_xy[..., 0] + cos_yaw * local_xy[..., 1]], axis=-1)


def cell_local(cell):
    """Center of cell 0-8 in the board's frame (x far, y left), numbered as in vision.py."""
    row, column = divmod(cell, 3)
    return np.array([(1 - row) * CELL_SIZE, (1 - column) * CELL_SIZE])


def board_corners_px(x, y, yaw):
    """True pixel corners of the board: far-left, far-right, near-right, near-left."""
    half = BOARD_SIZE / 2
    local = [(half, half), (half, -half), (-half, -half), (-half, half)]
    return to_pixels(board_to_base(local, x, y, wrap_quarter_turn(yaw)))


def cell_center_px(x, y, yaw, cell):
    """True pixel center of cell 0-8."""
    return to_pixels(board_to_base(cell_local(cell), x, y, wrap_quarter_turn(yaw)))


def _rectangle(center, length, width, angle):
    """Corners, in the board's frame, of a rectangle turned by `angle`."""
    along = np.array([math.cos(angle), math.sin(angle)]) * length / 2
    across = np.array([-math.sin(angle), math.cos(angle)]) * width / 2
    center = np.asarray(center, dtype=np.float64)
    return [center + along + across, center + along - across, center - along - across, center - along + across]


def render(x, y, yaw, marks=".........", ink=()):
    """RGB image of the board centered at base_link (x, y) with the given yaw.

    marks: 9 characters for cells 0-8, each 'X', 'O', or '.' for empty.
    ink: strips the pen has drawn, each (start, end, rgb) with the ends in base_link (x, y).
    """
    yaw = wrap_quarter_turn(yaw)
    scale = SUPERSAMPLE
    image = np.empty((IMAGE_HEIGHT * scale, IMAGE_WIDTH * scale, 3), np.uint8)
    image[:] = TABLE_RGB

    def fill(local_points, color):
        """Fill a polygon given in the board's frame."""
        pixels = to_pixels(board_to_base(local_points, x, y, yaw)) * scale
        cv2.fillPoly(image, [np.round(pixels).astype(np.int32)], color, lineType=cv2.LINE_AA)

    def disc(local_center, radius, color):
        """Fill a circle given in the board's frame."""
        u, v = to_pixels(board_to_base(local_center, x, y, yaw)) * scale
        cv2.circle(image, (int(round(u)), int(round(v))),
                   int(round(radius * FOCAL_PX / CAMERA_TO_BOARD * scale)), color, -1, lineType=cv2.LINE_AA)

    fill(_rectangle((0, 0), BOARD_SIZE, BOARD_SIZE, 0.0), BOARD_RGB)
    # The four grid lines, a cell apart
    for offset in (-CELL_SIZE / 2, CELL_SIZE / 2):
        fill(_rectangle((0, offset), BOARD_SIZE, GRID_LINE_WIDTH, 0.0), LINE_RGB)
        fill(_rectangle((offset, 0), GRID_LINE_WIDTH, BOARD_SIZE, 0.0), LINE_RGB)
    # Each mark, drawn like world.mark_sdf builds it
    for cell, mark in enumerate(marks.upper()):
        center = cell_local(cell)
        if mark == "O":
            disc(center, O_RADIUS, O_RGB)
            disc(center, O_RADIUS - MARK_LINE_WIDTH, BOARD_RGB)
        elif mark == "X":
            for angle in (math.pi / 4, -math.pi / 4):
                fill(_rectangle(center, 2 * math.sqrt(2) * X_HALF_SIZE, MARK_LINE_WIDTH, angle), X_RGB)
    # Each strip of ink: a line of the pen's width with round ends, like world.ink_sdf
    for start, end, color in ink:
        (u0, v0), (u1, v1) = to_pixels([start, end]) * scale
        cv2.line(image, (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1))), color,
                 int(round(MARK_LINE_WIDTH * FOCAL_PX / CAMERA_TO_BOARD * scale)), lineType=cv2.LINE_AA)
    return cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)

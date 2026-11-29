"""Board detection from the overhead camera image. Plain NumPy and OpenCV, no ROS,
so it can be tested on saved images.

Pipeline:
  1. find_board_quad(): the white board is the largest bright, roughly square blob;
     its 4 corners in pixels (cv2.minAreaRect).
  2. The board node turns the corners into base_link points with the camera's depth.
  3. order_corners(): label them far-left, far-right, near-right, near-left, as
     seen from behind the arm, and get the board's yaw.
  4. board_point() / cell_center(): any point on the board by bilinear
     interpolation between the 4 corners. The same function works on pixel
     corners (for drawing) and on base_link corners (for the arm).

Cell numbers, seen from behind the arm (and in the camera image, whose top is +x):

         far (+x)
       0 | 1 | 2
       3 | 4 | 5        left = +y, right = -y
       6 | 7 | 8
        near (arm)
"""

import math

import cv2
import numpy as np

WHITE_THRESHOLD = 245        # board pixels are brighter than this (board 255, table ~123, floor and mount ~198)
CLOSE_KERNEL_PX = 9          # closes the black grid lines so the board is one blob
MIN_BOARD_AREA_PX = 2000     # smaller white blobs are ignored
MAX_ASPECT_ERROR = 0.25      # |width - height| / max(width, height) for a square board
CORNER_INSET = 0.9           # sample depth this fraction of the way to each corner, not on the edge

FAR_LEFT, FAR_RIGHT, NEAR_RIGHT, NEAR_LEFT = range(4)


def find_board_quad(image_rgb, white_threshold=WHITE_THRESHOLD):
    """Pixel corners (4 x 2, around the rectangle) of the board in an RGB image, or None if not found."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, white_threshold, 255, cv2.THRESH_BINARY)
    # Fill the dark grid lines, which would otherwise split the board into 9 squares
    kernel = np.ones((CLOSE_KERNEL_PX, CLOSE_KERNEL_PX), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    squares = []
    # Keep bright blobs that are big enough and roughly square
    for contour in contours:
        if cv2.contourArea(contour) < MIN_BOARD_AREA_PX:
            continue
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        if abs(width - height) / max(width, height) <= MAX_ASPECT_ERROR:
            squares.append((cv2.contourArea(contour), rect))
    # None found: the board is not in view (or the arm covers it)
    if not squares:
        return None
    _, board_rect = max(squares, key=lambda square: square[0])
    return cv2.boxPoints(board_rect).astype(np.float64)


def inset_corners(corners, fraction=CORNER_INSET):
    """Corners moved toward their center, so a depth sample lands on the board and not the table."""
    corners = np.asarray(corners, dtype=np.float64)
    center = corners.mean(axis=0)
    return center + fraction * (corners - center)


def outset_corners(corners, fraction=CORNER_INSET):
    """Undo inset_corners: move points back out to the true corners."""
    corners = np.asarray(corners, dtype=np.float64)
    center = corners.mean(axis=0)
    return center + (corners - center) / fraction


def wrap_quarter_turn(angle):
    """An angle in [-45, 45) degrees (radians): a square board looks the same every 90 degrees."""
    return (angle + math.pi / 4) % (math.pi / 2) - math.pi / 4


def order_corners(corners_xy):
    """Order 4 board corners given in base_link (x, y) as far-left, far-right, near-right, near-left.

    corners_xy must be in order around the board (as find_board_quad returns them).
    Returns (order, yaw): indices into corners_xy, and the board yaw in [-45, 45) degrees.
    """
    corners_xy = np.asarray(corners_xy, dtype=np.float64)[:, :2]
    edge = corners_xy[1] - corners_xy[0]
    yaw = wrap_quarter_turn(math.atan2(edge[1], edge[0]))
    # Express each corner in the board's own axes (x away from the arm, y to its left)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    offsets = corners_xy - corners_xy.mean(axis=0)
    local_x = cos_yaw * offsets[:, 0] + sin_yaw * offsets[:, 1]
    local_y = -sin_yaw * offsets[:, 0] + cos_yaw * offsets[:, 1]
    order = [
        int(np.argmax(local_x + local_y)),    # far-left: +x, +y
        int(np.argmax(local_x - local_y)),    # far-right: +x, -y
        int(np.argmax(-local_x - local_y)),   # near-right: -x, -y
        int(np.argmax(-local_x + local_y)),   # near-left: -x, +y
    ]
    return order, yaw


def board_point(ordered_corners, across, down):
    """The point a fraction `across` (left to right) and `down` (far to near) over the board.

    ordered_corners: far-left, far-right, near-right, near-left (any number of coordinates each).
    """
    far_left, far_right, near_right, near_left = (np.asarray(c, dtype=np.float64) for c in ordered_corners)
    far = (1 - across) * far_left + across * far_right
    near = (1 - across) * near_left + across * near_right
    return (1 - down) * far + down * near


def cell_center(ordered_corners, cell):
    """Center of cell 0-8 (row-major from far-left, see the module docstring)."""
    row, column = divmod(cell, 3)
    return board_point(ordered_corners, (column + 0.5) / 3, (row + 0.5) / 3)


def draw_board(image_rgb, ordered_corners_px):
    """A copy of the image with the detected outline and the cell numbers drawn on it."""
    out = np.ascontiguousarray(image_rgb.copy())
    outline = np.round(np.asarray(ordered_corners_px)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(out, [outline], isClosed=True, color=(0, 200, 0), thickness=2)
    # Write each cell's number at its center
    for cell in range(9):
        u, v = cell_center(ordered_corners_px, cell)
        cv2.putText(out, str(cell), (int(u) - 6, int(v) + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (220, 0, 0), 2, cv2.LINE_AA)
    return out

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
  5. read_board(): what is in each cell. warp_board() straightens the board into
     a square top-down image; a cell is O if enough of its middle is blue, X if
     enough is red, and empty otherwise.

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

# Reading the cells. Hues are OpenCV's (0-179): red is near 0 and 179, blue near 110.
WARP_CELL_PX = 60            # side of one cell in the straightened board image: 1 pixel per mm
CELL_MARGIN = 0.15           # part of a cell ignored along each side: the grid lines and any corner error
MIN_SATURATION = 110         # a mark's color is strong; the board, the lines, and the table are not
MIN_VALUE = 80               # and not dark
O_HUE_RANGE = (90, 135)      # blue
X_HUE_MARGIN = 12            # red: within this of hue 0, on either side
MIN_MARK_FRACTION = 0.10     # a cell holds a mark when this much of its middle has the mark's color

EMPTY, O_MARK, X_MARK = ".", "O", "X"

# Locking the board: it does not move during a game, so its corners are fixed once they are known
LOCK_FRAMES = 5              # detections in a row that must agree
LOCK_TOLERANCE = 0.003       # how far a corner may be from the first of them (meters)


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


def board_yaw(ordered_corners_xy):
    """Yaw of a board from its ordered corners: the direction from its near side to its far side."""
    far_left, far_right, near_right, near_left = np.asarray(ordered_corners_xy, dtype=np.float64)[:, :2]
    toward_far = (far_left + far_right) - (near_left + near_right)
    return math.atan2(toward_far[1], toward_far[0])


def match_corners(reference_xy, corners_xy):
    """For each reference corner, the index of the nearest of corners_xy; None unless they pair up one to one."""
    reference_xy = np.asarray(reference_xy, dtype=np.float64)[:, :2]
    corners_xy = np.asarray(corners_xy, dtype=np.float64)[:, :2]
    distances = np.linalg.norm(reference_xy[:, None, :] - corners_xy[None, :, :], axis=2)
    order = [int(i) for i in distances.argmin(axis=1)]
    return order if sorted(order) == [0, 1, 2, 3] else None


class BoardLock:
    """Fixes the board's corners, and so its cell numbers, for the whole game.

    order_corners() numbers the cells from the board's yaw, so a board turned
    close to 45 degrees could be numbered differently from one image to the
    next. Here the first detection decides the numbering; later detections are
    labeled by matching their corners to it. After LOCK_FRAMES detections in a
    row that agree, their average is kept and nothing changes it until reset().
    """

    def __init__(self, frames=LOCK_FRAMES, tolerance=LOCK_TOLERANCE):
        self.frames = frames
        self.tolerance = tolerance
        self.reset()

    def reset(self):
        """Forget the board, to find it again."""
        self._base, self._px = [], []
        self.corners_base = None     # far-left, far-right, near-right, near-left in base_link, once locked
        self.corners_px = None       # the same corners in the image

    @property
    def locked(self):
        return self.corners_base is not None

    @property
    def count(self):
        """How many agreeing detections have been collected so far."""
        return len(self._base)

    def add(self, corners_base, corners_px):
        """Take one detection (corners in find_board_quad's order, in base_link and in pixels). True once locked."""
        if self.locked:
            return True
        corners_base = np.asarray(corners_base, dtype=np.float64)
        corners_px = np.asarray(corners_px, dtype=np.float64)
        order = match_corners(self._base[0], corners_base) if self._base else None
        # A detection that does not sit on the first one starts the count again
        if order is None or np.linalg.norm(corners_base[order] - self._base[0], axis=1).max() > self.tolerance:
            order, _ = order_corners(corners_base)
            self._base, self._px = [], []
        self._base.append(corners_base[order])
        self._px.append(corners_px[order])
        if len(self._base) >= self.frames:
            self.corners_base = np.mean(self._base, axis=0)
            self.corners_px = np.mean(self._px, axis=0)
        return self.locked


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


def warp_board(image_rgb, ordered_corners_px, cell_px=WARP_CELL_PX):
    """The board straightened into a square RGB image, 3 * cell_px on a side.

    ordered_corners_px: far-left, far-right, near-right, near-left in the image.
    The far-left corner goes to the top left, so cell 0 is the top-left cell.
    """
    side = 3 * cell_px
    source = np.asarray(ordered_corners_px, dtype=np.float32)
    target = np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=np.float32)
    return cv2.warpPerspective(image_rgb, cv2.getPerspectiveTransform(source, target), (side, side))


def cell_color_fractions(board_rgb):
    """For each cell of a straightened board image, the fraction of its middle that is (blue, red): a 9 x 2 array."""
    hsv = cv2.cvtColor(board_rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    colored = (saturation >= MIN_SATURATION) & (value >= MIN_VALUE)
    blue = colored & (hue >= O_HUE_RANGE[0]) & (hue <= O_HUE_RANGE[1])
    red = colored & ((hue <= X_HUE_MARGIN) | (hue >= 180 - X_HUE_MARGIN))
    cell_px = board_rgb.shape[0] // 3
    margin = int(round(CELL_MARGIN * cell_px))
    fractions = np.zeros((9, 2))
    # Count the colored pixels in the middle of each cell
    for cell in range(9):
        row, column = divmod(cell, 3)
        rows = slice(row * cell_px + margin, (row + 1) * cell_px - margin)
        columns = slice(column * cell_px + margin, (column + 1) * cell_px - margin)
        fractions[cell] = blue[rows, columns].mean(), red[rows, columns].mean()
    return fractions


def classify_cells(fractions):
    """The board as 9 characters for cells 0-8: 'O', 'X', or '.' for empty, from cell_color_fractions()."""
    board = ""
    # A cell takes the color it has more of, if that is enough to be a mark
    for blue, red in fractions:
        if max(blue, red) < MIN_MARK_FRACTION:
            board += EMPTY
        else:
            board += O_MARK if blue > red else X_MARK
    return board


def read_board(image_rgb, ordered_corners_px):
    """What is in each cell of the board in the image: 9 characters, such as 'XO..X...O'."""
    return classify_cells(cell_color_fractions(warp_board(image_rgb, ordered_corners_px)))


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

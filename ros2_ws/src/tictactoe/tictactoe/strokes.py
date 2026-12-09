"""The paths the pen follows to draw a mark, as points in base_link (x, y). Plain math, no ROS,
so it can be tested anywhere.

An O is drawn as a closed ring of short straight moves around the cell's center:
the arm moves in straight lines, so a circle is a polygon with enough sides to
look round.
"""

import math

CIRCLE_SEGMENTS = 20         # straight moves in one O: about 5 mm each for a 17 mm radius
X_STROKE_PIECES = 4          # straight moves in one X stroke: about 13 mm each, so the ink grows along it


def circle_points(center_xy, radius, segments=CIRCLE_SEGMENTS, start_angle=0.0):
    """Points around a circle for the pen to visit in order, counterclockwise seen from above.

    center_xy: the circle's center (x, y). start_angle: where on the circle the
    pen starts, in radians from +x. Returns segments + 1 points; the last is the
    first again, so the ring closes.
    """
    if segments < 3:
        raise ValueError("a circle needs at least 3 segments")
    if radius <= 0:
        raise ValueError("the radius must be positive")
    center_x, center_y = center_xy
    points = []
    # One point per step around the circle, and the first point once more to close it
    for i in range(segments + 1):
        angle = start_angle + 2 * math.pi * (i % segments) / segments
        points.append((center_x + radius * math.cos(angle), center_y + radius * math.sin(angle)))
    return points


def _unit(dx, dy):
    length = math.hypot(dx, dy)
    return dx / length, dy / length


def _mean(points):
    return (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))


def board_axes(cells):
    """far and left unit vectors, from the 9 cell centers."""
    far_row, near_row = _mean(cells[0:3]), _mean(cells[6:9])
    left_col, right_col = _mean(cells[0::3]), _mean(cells[2::3])
    far = _unit(far_row[0] - near_row[0], far_row[1] - near_row[1])
    left = _unit(left_col[0] - right_col[0], left_col[1] - right_col[1])
    return far, left


def x_strokes(center_xy, half_size, far, left):
    """the two diagnol strokes of an x, each starting at the end nearer the base."""
    cx, cy = center_xy
    diagonals = []
    # side=+1 is the far-left/near-right diagonal, -1 is the other one
    for side in (1, -1):
        dx = half_size * (far[0] + side * left[0])
        dy = half_size * (far[1] + side * left[1])
        ends = sorted([(cx + dx, cy + dy), (cx - dx, cy - dy)], key=lambda p: math.hypot(*p))
        diagonals.append(ends)
    diagonals.sort(key=lambda stroke: math.hypot(*stroke[0]))
    return diagonals


def split_line(start, end, pieces=X_STROKE_PIECES):
    """Points from start to end in `pieces` equal straight moves (pieces + 1 points, start and end included).

    The arm draws the same line either way; splitting it only lets the ink be
    shown after each piece, so it grows along the stroke as the pen moves.
    """
    if pieces < 1:
        raise ValueError("a line needs at least 1 piece")
    (x0, y0), (x1, y1) = start, end
    return [(x0 + (x1 - x0) * i / pieces, y0 + (y1 - y0) * i / pieces) for i in range(pieces + 1)]

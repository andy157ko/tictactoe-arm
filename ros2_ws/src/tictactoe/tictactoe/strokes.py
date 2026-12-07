"""The paths the pen follows to draw a mark, as points in base_link (x, y). Plain math, no ROS,
so it can be tested anywhere.

An O is drawn as a closed ring of short straight moves around the cell's center:
the arm moves in straight lines, so a circle is a polygon with enough sides to
look round.
"""

import math

CIRCLE_SEGMENTS = 20         # straight moves in one O: about 5 mm each for a 17 mm radius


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

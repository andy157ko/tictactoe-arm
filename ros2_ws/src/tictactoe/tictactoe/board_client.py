"""What the camera knows about the board, for nodes that act on it.

BoardClient listens to board_detector's topics:

    /board/cells    where each cell's center is, in base_link
    /board/state    what is in each cell: 9 characters of X, O, and '.'

The arm aims at these positions, not at the board's true pose, so drawing a
mark is a real loop from the camera to the arm. The detector locks the board,
so the positions stay put while the arm is over it.

The node must be spinning in another thread (as in reach_test) for the waits here to see new messages.
"""

import time

from geometry_msgs.msg import PoseArray
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

CELLS_TOPIC = "/board/cells"
STATE_TOPIC = "/board/state"
BASE_LINK = "base_link"
# The detector latches its topics, so the last board is received even if it was published before this node started
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class BoardClient:
    def __init__(self, node):
        """Subscribe `node` to the detector's topics."""
        self.cells = None        # 9 cell centers (x, y) in base_link, once received
        self.state = None        # the board as 9 characters, once received
        node.create_subscription(PoseArray, CELLS_TOPIC, self.on_cells, LATCHED)
        node.create_subscription(String, STATE_TOPIC, self.on_state, LATCHED)

    def on_cells(self, msg):
        """Keep the cell centers. A message that is not 9 cells in base_link is ignored."""
        if len(msg.poses) == 9 and msg.header.frame_id == BASE_LINK:
            self.cells = [(pose.position.x, pose.position.y) for pose in msg.poses]

    def on_state(self, msg):
        """Keep the board's state. A message that is not 9 characters of X, O, and '.' is ignored."""
        if len(msg.data) == 9 and set(msg.data) <= set("XO."):
            self.state = msg.data

    @property
    def ready(self):
        """True once both the cells and the state have arrived."""
        return self.cells is not None and self.state is not None

    def cell_center(self, cell):
        """base_link (x, y) of the center of cell 0-8, as the camera sees it."""
        if self.cells is None:
            raise RuntimeError("No cell positions yet. Is board_detector running?")
        return self.cells[cell]

    def wait_until(self, condition, timeout_s):
        """Wait until condition() is true. False if it is still not true after timeout_s seconds."""
        deadline = time.monotonic() + timeout_s
        # Messages arrive in the thread that spins the node; here we only look
        while not condition():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True

    def wait_until_ready(self, timeout_s=30.0):
        """Wait for the detector to find the board and read it. False if it has not after timeout_s seconds."""
        return self.wait_until(lambda: self.ready, timeout_s)

    def wait_for_mark(self, cell, mark, timeout_s=15.0):
        """Wait until the camera reads `mark` ('O' or 'X') in a cell. False if it has not after timeout_s seconds."""
        return self.wait_until(lambda: self.state is not None and self.state[cell] == mark, timeout_s)

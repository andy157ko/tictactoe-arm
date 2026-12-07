"""M2: find the board with the overhead camera and publish its 9 cell centers in base_link.

    ros2 run tictactoe board_detector

Once a second: find the board's corners in the color image (vision.find_board_quad),
turn them into base_link points with the depth image (project_cameras Camera),
and label them as seen from behind the arm. The board does not move during a
game, so after a few detections that agree the corners are locked
(vision.BoardLock): the cell numbers cannot change, and the arm moving over the
board later does not disturb them. To find the board again:

    ros2 service call /board/relock std_srvs/srv/Trigger

Published:

    /board/cells          geometry_msgs/PoseArray   cell 0-8 centers on the board surface, in base_link
    /board/corners        geometry_msgs/PoseArray   far-left, far-right, near-right, near-left
    /board/markers        visualization_msgs/MarkerArray   cell numbers and outline for RViz
    /board/state          std_msgs/String           what is in cells 0-8: 9 characters of X, O, and '.' (empty)
    /board/debug_image    sensor_msgs/Image         camera image with the outline, cell numbers, and what was read

The state is read from the colors in each cell (vision.read_board). It is
published once the same reading has been seen three times in a row, and is left
unchanged while something (the arm) covers part of the board. The arm is white
like the board, so it is caught with the depth image: anything nearer the
camera than the board's surface is in the way.

It also compares the result with the board's true pose (TF frame board_truth,
published by sim.launch.py) and logs the error, as a check of the detection.
"""

import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Pose, PoseArray
from project_cameras.camera import Camera
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from tictactoe import vision
from tictactoe.world import BOARD_SIZE

BASE_LINK = "base_link"
TRUTH_FRAME = "board_truth"
# Latched topics: a node that starts later still gets the last board estimate
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def yaw_to_quaternion(yaw):
    """(x, y, z, w) of a rotation by yaw about z."""
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def make_pose(xyz, yaw):
    """A Pose at xyz, rotated by yaw about z."""
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in xyz)
    (pose.orientation.x, pose.orientation.y,
     pose.orientation.z, pose.orientation.w) = yaw_to_quaternion(yaw)
    return pose


def array_to_image(array, stamp, frame_id):
    """An RGB NumPy image as a sensor_msgs/Image (no cv_bridge: it breaks with NumPy 2 in the course image)."""
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = array.shape[:2]
    msg.encoding = "rgb8"
    msg.step = msg.width * 3
    msg.data = np.ascontiguousarray(array, dtype=np.uint8).tobytes()
    return msg


class BoardDetector(Node):
    def __init__(self):
        """Subscribe to the camera, set up the publishers, and check for the board once a second."""
        super().__init__("board_detector",
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.camera = Camera.d435i(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.cells_pub = self.create_publisher(PoseArray, "/board/cells", LATCHED)
        self.corners_pub = self.create_publisher(PoseArray, "/board/corners", LATCHED)
        self.markers_pub = self.create_publisher(MarkerArray, "/board/markers", LATCHED)
        self.debug_pub = self.create_publisher(Image, "/board/debug_image", 1)
        self.state_pub = self.create_publisher(String, "/board/state", LATCHED)
        self.lock = vision.BoardLock(side=BOARD_SIZE)
        self.reading = vision.StableReading()
        self.surface_depth = None    # how far the clear board is from the camera, measured when it is locked
        self.create_service(Trigger, "/board/relock", self.on_relock)
        self.create_timer(1.0, self.detect)

    def on_relock(self, request, response):
        """Forget the locked board and find it again from the next images."""
        self.lock.reset()
        self.reading = vision.StableReading()
        self.surface_depth = None
        response.success = True
        response.message = "Looking for the board again."
        self.get_logger().info(response.message)
        return response

    def corners_in_base(self, corners_px):
        """base_link (x, y, z) of the 4 pixel corners, using depth just inside each corner; None if any is missing."""
        points = []
        # Look up each inset corner's 3D point through the depth image and TF
        for u, v in vision.inset_corners(corners_px):
            point = self.camera.pixel_to_frame(int(round(u)), int(round(v)), BASE_LINK)
            if point is None:
                return None
            points.append(point)
        return vision.outset_corners(points)

    def find_board(self, image):
        """Add one detection of the board to the lock. True once the board is locked."""
        quad_px = vision.find_board_quad(image)
        if quad_px is None:
            self.get_logger().warn("No board in the camera image.", throttle_duration_sec=5.0)
            return False
        corners_base = self.corners_in_base(quad_px)
        if corners_base is None:
            self.get_logger().warn("No depth or transform at the board corners.", throttle_duration_sec=5.0)
            return False
        if self.lock.add(corners_base, quad_px):
            self.get_logger().info("Board locked.")
        elif self.lock.count == 0:
            self.get_logger().warn("Found something white that is not the board's size. Is the arm over the board?",
                                   throttle_duration_sec=5.0)
        else:
            self.get_logger().info(f"Finding the board: {self.lock.count} of {self.lock.frames} detections agree.")
        return self.lock.locked

    def detect(self):
        """Find the board until it is locked, then publish its cells and corners and log the error against board_truth."""
        image = self.camera.image
        # Nothing to do until the first color and depth images arrive
        if image is None or self.camera.depth is None:
            self.get_logger().info("Waiting for camera images...", throttle_duration_sec=5.0)
            return
        if not self.lock.locked and not self.find_board(image):
            return

        ordered_base = self.lock.corners_base
        ordered_px = self.lock.corners_px
        # The board was just found whole, so nothing is over it: measure how far away its surface is
        if self.surface_depth is None:
            self.surface_depth = vision.board_depth(self.camera.depth, ordered_px)
        yaw = vision.board_yaw(ordered_base)
        cells = [vision.cell_center(ordered_base, cell) for cell in range(9)]
        center = ordered_base.mean(axis=0)
        side = np.mean([np.linalg.norm(ordered_base[i] - ordered_base[(i + 1) % 4]) for i in range(4)])

        stamp = self.get_clock().now().to_msg()
        self.publish_poses(self.cells_pub, cells, yaw, stamp)
        self.publish_poses(self.corners_pub, ordered_base, yaw, stamp)
        self.publish_markers(ordered_base, cells, stamp)
        reading = self.read_state(image, ordered_px)
        self.debug_pub.publish(array_to_image(vision.draw_board(image, ordered_px, reading), stamp,
                                              "camera_color_optical_frame"))
        self.get_logger().info(
            f"Board: center ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}) m, "
            f"yaw {math.degrees(yaw):.1f} deg, side {side:.3f} m{self.truth_error(center, yaw)}",
            throttle_duration_sec=5.0)

    def read_state(self, image, ordered_px):
        """Read the cells, publish the board's state once the reading is stable, and return this image's reading."""
        reading = vision.read_board(image, ordered_px, self.camera.depth, self.surface_depth)
        if reading is None:
            self.get_logger().warn("Cannot read the board: something covers part of it.", throttle_duration_sec=5.0)
        previous = self.reading.board
        board = self.reading.add(reading)
        # Nothing to publish until the first stable reading
        if board is not None:
            self.state_pub.publish(String(data=board))
            if board != previous:
                self.get_logger().info(f"Board state: {board[0:3]} / {board[3:6]} / {board[6:9]}")
        return reading

    def truth_error(self, center, yaw):
        """Text with the distance and yaw error from the board_truth frame, or '' if it is not available."""
        try:
            truth = self.tf_buffer.lookup_transform(BASE_LINK, TRUTH_FRAME, Time())
        except TransformException:
            return ""
        t = truth.transform
        truth_yaw = 2 * math.atan2(t.rotation.z, t.rotation.w)
        distance = math.hypot(center[0] - t.translation.x, center[1] - t.translation.y)
        yaw_error = vision.wrap_quarter_turn(yaw - truth_yaw)
        return f" | vs truth: {distance * 1000:.1f} mm, {math.degrees(yaw_error):.1f} deg"

    def publish_poses(self, publisher, points, yaw, stamp):
        """Publish points as a PoseArray in base_link, all with the board's yaw."""
        msg = PoseArray()
        msg.header.stamp = stamp
        msg.header.frame_id = BASE_LINK
        msg.poses = [make_pose(point, yaw) for point in points]
        publisher.publish(msg)

    def publish_markers(self, ordered_corners, cells, stamp):
        """RViz markers: the board outline and each cell's number."""
        outline = Marker(ns="board", id=0, type=Marker.LINE_STRIP, action=Marker.ADD)
        outline.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]) + 0.002)
                          for p in [*ordered_corners, ordered_corners[0]]]
        outline.scale.x = 0.004
        outline.color.g, outline.color.a = 0.8, 1.0
        markers = [outline]
        # One text marker per cell, floating just above the board
        for cell, point in enumerate(cells):
            text = Marker(ns="cells", id=cell, type=Marker.TEXT_VIEW_FACING, action=Marker.ADD,
                          text=str(cell))
            text.pose.position = Point(x=float(point[0]), y=float(point[1]), z=float(point[2]) + 0.02)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.03
            text.color.r, text.color.a = 1.0, 1.0
            markers.append(text)
        # Shared header and identity pose for the outline
        for marker in markers:
            marker.header.frame_id = BASE_LINK
            marker.header.stamp = stamp
        outline.pose.orientation.w = 1.0
        self.markers_pub.publish(MarkerArray(markers=markers))


def main():
    rclpy.init()
    node = BoardDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

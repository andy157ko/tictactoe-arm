"""Republish the Gazebo camera as if it were the course's RealSense D435i.

Gazebo's camera topics (bridged as /ttt_camera/...) carry Gazebo's own frame
name. This node renames the frame to camera_color_optical_frame and republishes
on the D435i's topics, so project_cameras' Camera.d435i(node) works unchanged:
its pixel_to_frame() turns a pixel into a point in base_link through TF.

    /ttt_camera/image        -> /camera/color/image_raw
    /ttt_camera/depth_image  -> /camera/aligned_depth_to_color/image_raw  (32FC1, meters)
    /ttt_camera/camera_info  -> /camera/color/camera_info and /camera/aligned_depth_to_color/camera_info
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

OPTICAL_FRAME = "camera_color_optical_frame"


class CameraRelay(Node):
    def __init__(self) -> None:
        """Set up one publisher per D435i topic and subscribe to the bridged Gazebo topics."""
        super().__init__("camera_relay")
        self.image_pub = self.create_publisher(Image, "/camera/color/image_raw", 10)
        self.depth_pub = self.create_publisher(Image, "/camera/aligned_depth_to_color/image_raw", 10)
        self.info_pubs = [
            self.create_publisher(CameraInfo, "/camera/color/camera_info", 10),
            self.create_publisher(CameraInfo, "/camera/aligned_depth_to_color/camera_info", 10),
        ]
        self.create_subscription(Image, "/ttt_camera/image", self.on_image, 10)
        self.create_subscription(Image, "/ttt_camera/depth_image", self.on_depth, 10)
        self.create_subscription(CameraInfo, "/ttt_camera/camera_info", self.on_info, 10)

    def on_image(self, msg: Image) -> None:
        """Color image: rename the frame and republish."""
        msg.header.frame_id = OPTICAL_FRAME
        self.image_pub.publish(msg)

    def on_depth(self, msg: Image) -> None:
        """Depth image: Gazebo renders it from the same viewpoint, so it is already aligned to the color image."""
        msg.header.frame_id = OPTICAL_FRAME
        self.depth_pub.publish(msg)

    def on_info(self, msg: CameraInfo) -> None:
        """Calibration: the same for color and depth, so publish it on both topics."""
        msg.header.frame_id = OPTICAL_FRAME
        # Send the same calibration to the color and depth topics
        for publisher in self.info_pubs:
            publisher.publish(msg)


def main() -> None:
    rclpy.init()
    node = CameraRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

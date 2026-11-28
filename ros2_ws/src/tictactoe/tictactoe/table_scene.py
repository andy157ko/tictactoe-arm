"""Add the table and the arm's mount (no whiteboard) to MoveIt's planning scene.

Built on the course's whiteboard_setup.scene_update.SceneUpdate, like the
midterm's whiteboard_scene node: it waits for MoveIt, applies the boxes, and with
watch:=true applies them again whenever MoveIt restarts.
"""

import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive
from whiteboard_setup.scene_update import SceneUpdate, run

from tictactoe.world import scene_boxes


class TableScene(SceneUpdate):
    def __init__(self) -> None:
        super().__init__("table_scene", "Added the table and arm mount to the planning scene.")

    def request(self) -> ApplyPlanningScene.Request:
        """One collision box per station part, in base_link."""
        scene = PlanningScene(is_diff=True)
        # Turn each (size, center) entry into a MoveIt collision object
        for object_id, (size, center) in scene_boxes().items():
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = center
            pose.orientation.w = 1.0
            obj = CollisionObject(id=object_id, operation=CollisionObject.ADD)
            obj.header.frame_id = "base_link"
            obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(size))]
            obj.primitive_poses = [pose]
            scene.world.collision_objects.append(obj)
        return ApplyPlanningScene.Request(scene=scene)


def main() -> None:
    rclpy.init()
    run(TableScene())


if __name__ == "__main__":
    main()

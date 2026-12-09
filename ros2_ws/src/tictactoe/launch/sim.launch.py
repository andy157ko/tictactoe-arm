"""Tic-tac-toe simulation: the Gen3 Lite on its table, an overhead camera, and a randomly placed board.

    ros2 launch tictactoe sim.launch.py
    ros2 launch tictactoe sim.launch.py seed:=7                       (same board pose every time)
    ros2 launch tictactoe sim.launch.py board_x:=0.36 board_y:=0.0 board_yaw:=0.0
    ros2 launch tictactoe sim.launch.py camera:=false                 (arm and board only, no camera)
    ros2 launch tictactoe sim.launch.py detector:=false               (run board_detector yourself)

Starts:
  1. Gazebo with our own world (table, arm mount, overhead RGB-D camera) and the
     Gen3 Lite with its controllers. The arm part is the course's Kortex launch
     (kortex_bringup kortex_sim_control.launch.py with the midterm's arguments),
     copied here because that launch always loads empty.sdf, and the camera needs
     a world that loads Gazebo's Sensors system at startup;
  2. the board, at a random pose on the table;
  3. the camera bridge and relay, which publish the camera like the course's D435i;
  4. the transforms base_link -> camera_link -> camera_color_optical_frame, and
     base_link -> board_truth (the board's real pose, for checking the detection);
  5. the nodes that add the table and the marker holder to MoveIt's planning scene;
  6. board_detector (M2/M3), which finds the board in the camera image, locks it,
     and publishes its cells and what is in them (/board/cells, /board/state).

Start MoveIt and RViz separately with kinova-sim-moveit, as in the midterm.
"""

import math
import os
import random
import re
import tempfile

from ament_index_python.packages import get_package_prefix
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess,
                            IncludeLaunchDescription, LogInfo, OpaqueFunction, RegisterEventHandler,
                            TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import (Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution,
                                  PythonExpression)
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

from tictactoe import world

ROBOT_NAME = "gen3_lite"
# A Gazebo Sensors system plugin, self-closing or with a body. The Kortex robot
# description loads one; with our world's own, Gazebo had two renderers creating
# the same scene and crashed ("Scene already exists with name: scene").
SENSORS_PLUGIN = re.compile(
    r"<plugin\b[^>]*(?:sensors-system|systems::Sensors)[^>]*?(?:/>|>.*?</plugin>)", re.DOTALL)
# Gazebo window view from behind the arm's right side (same as the midterm launch).
GUI_CAMERA_POSE = ("pose: {position: {x: -0.75, y: -1.05, z: 1.05}, "
                   "orientation: {x: -0.0588, y: 0.1468, z: 0.3672, w: 0.9166}}")


def spawn(name: str, sdf: str, pose_args: list) -> Node:
    """A ros_gz_sim create node that adds one SDF model (or URDF) to Gazebo."""
    return Node(
        package="ros_gz_sim", executable="create", name=f"spawn_{name}", output="screen",
        arguments=["-string", sdf, "-name", name, "-allow_renaming", "false", *pose_args],
    )


def static_tf(name: str, parent: str, child: str, **pose: float) -> Node:
    """A static transform publisher from parent to child (x, y, z, roll, pitch, yaw keywords)."""
    args = []
    # Only pass the pose values that were given; the rest default to zero
    for key, value in pose.items():
        args += [f"--{key}", str(value)]
    return Node(
        package="tf2_ros", executable="static_transform_publisher", name=name, output="log",
        arguments=[*args, "--frame-id", parent, "--child-frame-id", child],
    )


def controller_spawner(controllers: list, inactive: bool = False) -> Node:
    """Load (and unless inactive, start) ros2_control controllers, waiting up to 2 minutes for the controller manager."""
    args = [*controllers, "-c", "/controller_manager", "--controller-manager-timeout", "120"]
    # Inactive controllers are loaded so they can be switched to later
    if inactive:
        args.append("--inactive")
    return Node(package="controller_manager", executable="spawner", output="screen", arguments=args)


def gazebo_and_arm(context) -> list:
    """Gazebo with our world, and the Gen3 Lite with its controllers (from kortex_sim_control.launch.py)."""
    # Write the world to a file, since gz sim takes a world file name
    world_file = os.path.join(tempfile.gettempdir(), "tictactoe_world.sdf")
    with_camera = LaunchConfiguration("camera").perform(context) == "true"
    with open(world_file, "w") as f:
        f.write(world.world_sdf(with_camera=with_camera))

    description = FindPackageShare("kortex_description").perform(context)
    controllers_file = os.path.join(description, "arms", "gen3_lite", "6dof", "config", "ros2_controllers.yaml")
    robot_description = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]), " ",
        os.path.join(description, "robots", "kinova.urdf.xacro"), " ",
        "robot_ip:=xxx.yyy.zzz.www name:=", ROBOT_NAME, " arm:=gen3_lite dof:=6 vision:=false ",
        'prefix:="" sim_gazebo:=true simulation_controllers:=', controllers_file, " gripper:=gen3_lite_2f ",
    ]).perform(context)
    # Keep only the world's Sensors system: drop the robot's copy
    robot_description, removed = SENSORS_PLUGIN.subn("", robot_description)

    # Run the simulation (server) and the window (GUI) as two processes. In one
    # process, the camera's renderer and the window's renderer crashed Gazebo.
    gz_sim_launch = PythonLaunchDescriptionSource([FindPackageShare("ros_gz_sim"), "/launch/gz_sim.launch.py"])
    gazebo_server = IncludeLaunchDescription(gz_sim_launch, launch_arguments={
        "gz_args": (f" -s -r -v 3 --render-engine-server ogre2 {world_file}"
                    " --physics-engine gz-physics-bullet-featherstone-plugin"),
    }.items())
    gazebo_window = IncludeLaunchDescription(gz_sim_launch, launch_arguments={
        "gz_args": " -g -v 3 --render-engine-gui ogre2",
    }.items())
    spawn_arm = spawn(ROBOT_NAME, robot_description,
                      ["-x", "0.0", "-y", "0.0", "-z", str(world.GAZEBO_BASE_HEIGHT)])
    active_spawner = controller_spawner(
        ["joint_state_broadcaster", "joint_trajectory_controller", "gen3_lite_2f_gripper_controller"])
    inactive_spawner = controller_spawner(
        ["twist_controller", "joint_group_velocity_controller"], inactive=True)
    return [
        LogInfo(msg=f"Removed {removed} Sensors plugin(s) from the robot description"),
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH",
                                  os.path.join(get_package_prefix("robotiq_description"), "share")),
        gazebo_server,
        gazebo_window,
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="clock_bridge", output="screen",
             arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="both",
             parameters=[{"robot_description": robot_description, "use_sim_time": True}]),
        spawn_arm,
        # Start the controllers only once the arm is in Gazebo (its controller
        # manager lives in the arm's Gazebo plugin), one spawner at a time. The
        # Kortex launch starts five spawners at once with no wait; on this VM that
        # sometimes left them unconfigured, so nothing held the arm up and it fell.
        RegisterEventHandler(OnProcessExit(target_action=spawn_arm, on_exit=[active_spawner])),
        RegisterEventHandler(OnProcessExit(target_action=active_spawner, on_exit=[inactive_spawner])),
    ]


def board_actions(context) -> list:
    """Pick the board pose (random unless given), spawn the board there, and publish its true pose."""
    seed = LaunchConfiguration("seed").perform(context)
    # A fixed seed gives the same "random" board every launch, handy for debugging
    rng = random.Random(None if seed == "random" else int(seed))
    x, y, yaw = world.random_board_pose(rng)
    given = {name: LaunchConfiguration(f"board_{name}").perform(context) for name in ("x", "y", "yaw")}
    # Any pose value given on the command line replaces the random one
    x = x if given["x"] == "random" else float(given["x"])
    y = y if given["y"] == "random" else float(given["y"])
    yaw = yaw if given["yaw"] == "random" else float(given["yaw"])
    warnings = []
    if not world.board_pose_ok(x, y, yaw):
        warnings.append(LogInfo(msg="WARNING: this board pose is outside the reachable area; "
                                    "the arm may not reach every cell."))
    table_top_world = world.TABLE_TOP_Z + world.GAZEBO_BASE_HEIGHT
    board = spawn(world.BOARD_MODEL, world.board_sdf(),
                  ["-x", str(x), "-y", str(y), "-z", str(table_top_world), "-Y", str(yaw)])
    truth = static_tf("board_truth_tf", "base_link", "board_truth",
                      x=x, y=y, z=world.BOARD_TOP_Z, yaw=yaw)
    message = (f"Board center at x={x:.3f} m, y={y:.3f} m, yaw={math.degrees(yaw):.1f} deg "
               f"in base_link (TF frame board_truth)")
    return [LogInfo(msg=message), *warnings, truth, TimerAction(period=6.0, actions=[board])]


def generate_launch_description() -> LaunchDescription:
    camera_bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge", name="camera_bridge", output="screen",
        parameters=[{"use_sim_time": True}],
        arguments=[
            f"/{world.CAMERA_GZ_TOPIC}/image@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/{world.CAMERA_GZ_TOPIC}/depth_image@sensor_msgs/msg/Image[gz.msgs.Image",
            f"/{world.CAMERA_GZ_TOPIC}/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo",
        ],
    )
    camera_relay = Node(package="tictactoe", executable="camera_relay", output="screen",
                        parameters=[{"use_sim_time": True}])
    # camera_link has x out of the lens (project_cameras convention); pitch pi/2 points it down
    camera_mount_tf = static_tf("camera_mount", "base_link", "camera_link",
                                x=world.CAMERA_X, y=world.CAMERA_Y, z=world.CAMERA_Z,
                                pitch=world.CAMERA_PITCH)
    # camera_link -> optical frame (z out of the lens, x right, y down), as in project_cameras
    camera_optical_tf = static_tf("camera_optical", "camera_link", "camera_color_optical_frame",
                                  roll=-math.pi / 2, yaw=-math.pi / 2)

    table_scene = Node(package="tictactoe", executable="table_scene", output="screen",
                       parameters=[{"watch": True, "use_sim_time": True}])
    attach_pen = Node(package="whiteboard_setup", executable="attach_pen", output="screen",
                      parameters=[{"watch": True, "use_sim_time": True}])
    # The detector needs the camera, so it only starts when both are on
    detector_on = PythonExpression(["'", LaunchConfiguration("detector"), "' == 'true' and '",
                                    LaunchConfiguration("camera"), "' == 'true'"])
    board_detector = Node(package="tictactoe", executable="board_detector", output="screen",
                          condition=IfCondition(detector_on))
    gui_camera = ExecuteProcess(
        cmd=["bash", "-c",
             "for i in $(seq 30); do gz service -s /gui/move_to/pose --reqtype gz.msgs.GUICamera "
             "--reptype gz.msgs.Boolean --timeout 2000 "
             f"--req '{GUI_CAMERA_POSE}' 2>/dev/null | grep -q true && exit 0; sleep 2; done"],
    )

    return LaunchDescription([
        DeclareLaunchArgument("board_x", default_value="random", description="Board center x in base_link (m)"),
        DeclareLaunchArgument("board_y", default_value="random", description="Board center y in base_link (m)"),
        DeclareLaunchArgument("board_yaw", default_value="random", description="Board yaw (rad)"),
        DeclareLaunchArgument("seed", default_value="random", description="Random seed for the board pose"),
        DeclareLaunchArgument("camera", default_value="true", choices=["true", "false"],
                              description="false leaves out the overhead camera (to test the arm alone)"),
        DeclareLaunchArgument("detector", default_value="true", choices=["true", "false"],
                              description="false leaves out board_detector, to run it in a tab of its own"),
        OpaqueFunction(function=gazebo_and_arm),
        camera_mount_tf,
        camera_optical_tf,
        OpaqueFunction(function=board_actions),
        TimerAction(period=8.0, actions=[gui_camera, camera_bridge, camera_relay, table_scene, attach_pen]),
        # After the board (6 s) and the camera bridge (8 s); it waits for camera images itself
        TimerAction(period=10.0, actions=[board_detector]),
    ])

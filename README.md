# Tic-Tac-Toe Robot Arm

Final project for Introduction to Robotics (Fall 2026). Andy Ko (ahk30).

A simulated Kinova Gen3 Lite plays tic-tac-toe against a person. An overhead camera
finds a board placed at a random spot on the table, works out where its nine cells
are, and reads the moves on it. The robot plays X: it picks its move with minimax
and draws the X on the board with a marker. The person plays O.

Everything runs in simulation: ROS 2 Jazzy, Gazebo Harmonic, and MoveIt 2, inside
the course's Kinova Docker image.

## Milestones

| # | Milestone | Status |
|---|---|---|
| M0 | The Gen3 Lite in our own world, moved with MoveIt, marker pointing down | Done |
| M1 | Table world, overhead RGB-D camera, randomly placed board | Done |
| M2 | Board detection: 9 cell centers in `base_link` from the camera | Done |
| M3 | Player moves (O) and reading the board state from the camera | Next |
| M4 | Minimax for the robot's move | Planned |
| M5 | The arm draws an X in the chosen cell | Planned |
| M6 | Full game loop, video, and writeup | Planned |

## Repository layout

```
tictactoe-arm/
├── README.md
└── ros2_ws/src/
    ├── project_cameras/          course camera package (Git submodule)
    └── tictactoe/                this project's ROS 2 package
        ├── launch/sim.launch.py      Gazebo world, arm, camera, board, bridges
        └── tictactoe/
            ├── world.py              geometry: table, board, camera, reachable area; Gazebo models
            ├── motion.py             marker-down pen motions (adapted from my midterm)
            ├── reach_test.py         M0 check: where the arm can draw
            ├── table_scene.py        adds the table and arm mount to MoveIt's planning scene
            ├── camera_relay.py       publishes the Gazebo camera like the course's D435i
            ├── vision.py             board detection (OpenCV, no ROS)
            └── board_detector.py     M2 node: board corners and cell centers in base_link
```

## Setup

All commands are labeled with where they run:

- **VM terminal**: a terminal on the course VM (prompt `ahk30@vcm-...$`). Git runs here.
- **Container terminal**: inside the Kinova container (prompt `kinova:...#`). ROS 2 runs here.

### Clone (VM terminal, once)

The repository must be in `~/workspaces`, which the container mounts.

```bash
cd ~/workspaces
git clone --recurse-submodules https://github.com/andy157ko/tictactoe-arm.git
```

If it was cloned without `--recurse-submodules`, fetch the camera package with
`git submodule update --init` from the repository folder.

### Start the container (VM terminal, once per session)

```bash
xhost +local:docker
docker run --rm -it --gpus all --net host -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix -v ~/workspaces:/root/workspaces \
  --name kinova ghcr.io/mems-intro-to-robotics/mems-robotics-toolkit:kinova-jazzy-latest bash
```

This terminal is now container tab 1. For every other tab, open a VM terminal and
join the same container (never start a second container: nodes in different
containers may not see each other's data):

```bash
docker exec -it kinova bash
```

### Build (container terminal)

```bash
cd ~/workspaces/tictactoe-arm/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

In every new container tab, source the workspace first:

```bash
source ~/workspaces/tictactoe-arm/ros2_ws/install/setup.bash
```

## Running

| Tab | Command | What it does |
|---|---|---|
| 1 | `ros2 launch tictactoe sim.launch.py` | Gazebo, the arm and its controllers, table, camera, random board |
| 2 | `kinova-sim-moveit` | MoveIt and RViz (start after the arm appears in Gazebo) |
| 3 | `ros2 run tictactoe board_detector` | Finds the board and publishes its cells |
| 4 | `ros2 run rqt_image_view rqt_image_view /board/debug_image` | Camera image with the detected board |

Launch options:

```bash
ros2 launch tictactoe sim.launch.py seed:=7                  # the same "random" board every time
ros2 launch tictactoe sim.launch.py board_x:=0.32 board_y:=0.0 board_yaw:=0.3
ros2 launch tictactoe sim.launch.py camera:=false            # arm and board only, no camera
```

To start over, stop tab 1 (and tab 2) with Ctrl+C and launch again. Do not use
Gazebo's Reset: it puts the arm back but leaves its ROS controllers out of sync,
and the arm falls.

To save the launch output for debugging:

```bash
ros2 launch tictactoe sim.launch.py 2>&1 | tee ~/workspaces/sim_log.txt
```

## M0: the arm

The arm is the Kinova Gen3 Lite from the midterm, on the same table, mounting
plate, and quick mount (geometry from the course's `whiteboard_setup.station`),
without the whiteboard. The marker is held in the gripper as in the midterm and
now points straight down at the table.

- `motion.py` reuses my midterm motion code (`move_tip_to`, pen up / pen down,
  `wait_for_moveit`). Every move is planned by MoveIt with the marker's
  orientation fixed, straight-line moves must cover 100% of the path, and all
  motions use a velocity and acceleration scaling of 0.2. The changes from the
  midterm: the marker points along `base_link` -z (quaternion `(1, 0, 0, 0)`),
  the end effector sits 0.222 m above the marker tip, and pen up / pen down
  move along z.
- `table_scene.py` adds the table, plate, and quick mount to MoveIt's planning
  scene; the course's `attach_pen` node attaches the marker holder to the gripper.
- `reach_test.py` moves the pen down and up at 25 points in a ring around the
  arm and prints which ones worked.

**Check:** with tabs 1 and 2 running, `ros2 run tictactoe reach_test`.
Result: every point from 0.20 m to 0.47 m from the base, between -45 and +45
degrees, worked:

```
  radius \ angle  +45.0  +22.5   +0.0  -22.5  -45.0
   0.470 m         ok     ok     ok     ok     ok
   0.402 m         ok     ok     ok     ok     ok
   0.335 m         ok     ok     ok     ok     ok
   0.268 m         ok     ok     ok     ok     ok
   0.200 m         ok     ok     ok     ok     ok
```

An earlier rectangular grid showed the pen failing at 0.53 m and beyond.

## M1: world, camera, and random board

- **World.** `sim.launch.py` writes our own Gazebo world (`world.world_sdf()`):
  ground, light, the table (darker than the midterm's, so the white board stands
  out), the mount, and the camera. The arm and its controllers are started as in
  the course's `kortex_sim_control.launch.py`.
- **Camera.** A Gazebo RGB-D camera 0.75 m above the table looks straight down.
  `camera_relay.py` republishes it on the course RealSense D435i's topics and
  frame (`/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`,
  `camera_color_optical_frame`), so the course's `project_cameras` `Camera` class
  works unchanged, and the same vision code would run on the real camera.
- **Board.** A white 18 cm square with black grid lines (6 cm cells). Each launch
  places it at a random position and rotation where the arm can reach every X it
  might draw (`world.random_board_pose`): every stroke end lies 0.20 to 0.47 m
  from the base within 45 degrees of straight ahead (the area the reach test
  checked), and the whole board lies on the table, clear of the mounting plate.
  The board's center lands anywhere in about x 0.27 to 0.38 m, y -0.19 to
  0.19 m, at any rotation.
- **Ground truth.** The launch publishes the board's real pose as the TF frame
  `board_truth`, used only to check the detection.

**Check:** `ros2 topic hz /camera/color/image_raw` (about 6 to 10 Hz), and
`ros2 run rqt_image_view rqt_image_view /camera/color/image_raw` shows the board.

## M2: board detection

`board_detector.py`, once a second:

1. Finds the board in the color image (`vision.find_board_quad`): threshold the
   bright pixels, close the grid lines so the board is one blob, keep the largest
   roughly square blob, and fit its 4 corners with `cv2.minAreaRect`.
2. Converts the corners to `base_link` with the depth image and TF
   (`Camera.pixel_to_frame`), sampling just inside each corner so the depth is on
   the board and not the table.
3. Labels the corners far-left, far-right, near-right, near-left as seen from
   behind the arm, and gets the board's yaw (`vision.order_corners`).
4. Computes each cell center by bilinear interpolation between the corners
   (`vision.cell_center`). The same function on the pixel corners places the
   labels in the debug image.

Cell numbers, seen from behind the arm (the top of the camera image is the far side):

```
        far side
      0 | 1 | 2
      3 | 4 | 5
      6 | 7 | 8
         arm
```

Published topics:

| Topic | Type | Content |
|---|---|---|
| `/board/cells` | `geometry_msgs/PoseArray` | cell 0-8 centers on the board, in `base_link` |
| `/board/corners` | `geometry_msgs/PoseArray` | far-left, far-right, near-right, near-left |
| `/board/markers` | `visualization_msgs/MarkerArray` | outline and cell numbers for RViz |
| `/board/debug_image` | `sensor_msgs/Image` | camera image with the outline and cell numbers |

**Check:** the detector logs its error against `board_truth`. Result:

```
Board: center (0.308, 0.000, -0.060) m, yaw -12.9 deg, side 0.180 m | vs truth: 1.2 mm, -0.1 deg
```

The arm must not block the camera's view of the board; if the detector prints
`No board in the camera image`, move the arm away (for example by running
`reach_test`, which ends at its ready pose).

## M3 to M6 (planned)

- **M3, player move and board state.** A node asks for a cell number, places a
  blue O on that cell in Gazebo, and the detector reports each cell as empty, O,
  or X from the colors in the camera image. The arm parks out of the camera's view
  before each reading.
- **M4, minimax.** Pure Python with unit tests; the robot never loses.
- **M5, drawing X.** The arm strokes both diagonals of the chosen cell at pen-down
  depth; red segments are spawned along the path so the X is visible to the camera.
- **M6, game loop.** Read the board, wait for the player, choose, draw, repeat
  until a win or a draw. Record the video and write up the project.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `You need to run terminator in an X environment` | The course image starts Terminator by default. End the `docker run` command with `bash`, and run `xhost +local:docker` first. |
| `cd: /root/workspaces/tictactoe-arm: No such file or directory` in the container | The container mounts a different folder. Start it with `-v ~/workspaces:/root/workspaces`, with the repository in `~/workspaces` on the VM. |
| Gazebo window disappears, or the camera has no images | Gazebo crashed while rendering the camera. Fixed in the launch: our own world loads the camera's Sensors system at startup, the simulation and the window run as separate processes, and the robot description's second Sensors plugin is removed ("Scene already exists with name: scene"). Check with `grep -E "Removed .* Sensors\|process has died" ~/workspaces/sim_log.txt`. |
| The arm falls over at startup; `reach_test` fails with `execute_trajectory ... unsuccessful` | The arm's controllers did not start. Fixed in the launch: controllers start only after the arm is spawned, one spawner at a time. Check with `ros2 control list_controllers` (three controllers `active`). |
| The arm falls after using Gazebo's Reset | Gazebo's reset is not supported with ros2_control. Relaunch instead. |
| `/board/debug_image` shows nothing | `board_detector` is not running (`ros2 topic info /board/debug_image` shows 0 publishers), or the arm hides the board. |

## Credits

- Kinova Gen3 Lite description and simulation launch: `kortex_bringup` /
  `kortex_description` (PickNik / Kinova), as packaged in the course image.
- Station geometry, planning scene helper, and marker holder (`attach_pen`):
  the course's `whiteboard_setup` package.
- Camera helper: the course's
  [`project_cameras`](https://github.com/MEMS-Intro-to-Robotics/project_cameras) package.
- Pen motion functions: adapted from my midterm project (`write_initials.py`).
echo "Wrote ~/workspaces/tictactoe-arm/README.md"

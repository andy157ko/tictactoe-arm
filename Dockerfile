FROM gitlab-registry.oit.duke.edu/introtorobotics/mems-robotics-toolkit:mems-robotics-latest

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-gz-ros2-control \
    ros-jazzy-ros2-controllers \
    ros-jazzy-joint-state-publisher-gui \
    ros-jazzy-xacro \
 && rm -rf /var/lib/apt/lists/*

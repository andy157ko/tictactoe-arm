from glob import glob

from setuptools import find_packages, setup

package_name = "tictactoe"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="Andy Ko",
    maintainer_email="ahk30@duke.edu",
    description="Kinova Gen3 Lite that sees a tic-tac-toe board with a camera and plays X with minimax.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_relay = tictactoe.camera_relay:main",
            "table_scene = tictactoe.table_scene:main",
            "reach_test = tictactoe.reach_test:main",
            "board_detector = tictactoe.board_detector:main",
            "place_mark = tictactoe.place_mark:main",
            "player_move = tictactoe.player_move:main",
            "robot_move = tictactoe.robot_move:main",
            "play_game = tictactoe.play_game:main",
        ],
    },
)

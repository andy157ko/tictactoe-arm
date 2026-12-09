"""Tests of place_mark's arguments and Gazebo requests. They need ROS, so they run in the Kinova container."""

import math
import re
import types
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("whiteboard_setup")
from tictactoe import place_mark, world  # noqa: E402  (after the skips)


def test_one_cell():
    assert place_mark.parse_args(["4"]) == [(4, "O")]          # O is the player's mark, the default
    assert place_mark.parse_args(["4", "x"]) == [(4, "X")]
    assert place_mark.parse_args(["0", "O"]) == [(0, "O")]


def test_whole_board():
    assert place_mark.parse_args(["XO..X...O"]) == [(0, "X"), (1, "O"), (4, "X"), (8, "O")]
    assert place_mark.parse_args(["xo..x...o"]) == [(0, "X"), (1, "O"), (4, "X"), (8, "O")]
    assert place_mark.parse_args(["........."]) == []


def test_clear():
    assert place_mark.parse_args(["clear"]) is None


@pytest.mark.parametrize("args", [[], ["9"], ["-1"], ["four"], ["4", "Z"], ["4", "X", "5"],
                                  ["XO"], ["XO..X...Q"], ["clear", "4"]])
def test_bad_arguments_are_refused(args):
    with pytest.raises(ValueError):
        place_mark.parse_args(args)


def test_create_request():
    yaw = 0.3
    request = place_mark.create_request(2, "X", 0.31, 0.02, yaw)
    # Only the sdf and name strings are quoted, so the SDF cannot end the string early
    assert request.count('"') == 4 and "\\" not in request and "\n" not in request
    sdf = re.match(r'sdf: "([^"]*)" name: "ttt_mark_2" allow_renaming: false pose: ', request).group(1)
    assert ET.fromstring(sdf).find("model").get("name") == "ttt_mark_2"
    numbers = [float(n) for n in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", request.split("pose: ")[1])]
    x, y = world.cell_center(0.31, 0.02, yaw, 2)
    assert numbers[:3] == pytest.approx((x, y, world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT))
    assert 2 * math.atan2(numbers[3], numbers[4]) == pytest.approx(yaw)


def test_remove_request():
    assert place_mark.remove_request(5) == 'name: "ttt_mark_5" type: MODEL'


def test_clear_removes_marks_and_ink(monkeypatch):
    monkeypatch.setattr(place_mark.gazebo, "marks_in_world", lambda: ["ttt_ink_0", "ttt_mark_4"])
    assert place_mark.models_to_clear() == ["ttt_ink_0", "ttt_mark_4"]


def test_clear_command_removes_models_and_previews(monkeypatch):
    calls = []
    monkeypatch.setattr(place_mark, "remove_ros_args", lambda argv: ["place_mark", "clear"])
    monkeypatch.setattr(place_mark.rclpy, "init", lambda: None)
    monkeypatch.setattr(place_mark, "Node", lambda name: types.SimpleNamespace(
        get_logger=lambda: types.SimpleNamespace(info=print, error=print), destroy_node=lambda: None))
    monkeypatch.setattr(place_mark.rclpy, "try_shutdown", lambda: None)
    monkeypatch.setattr(place_mark.gazebo, "marks_in_world", lambda: ["ttt_ink_0"])
    monkeypatch.setattr(place_mark.gazebo, "remove_model", lambda name: calls.append(("remove", name)))
    monkeypatch.setattr(place_mark.gazebo, "clear_previews", lambda: calls.append("previews"))
    with pytest.raises(SystemExit) as stop:
        place_mark.main()
    assert stop.value.code == 0
    assert calls == [("remove", "ttt_ink_0"), "previews"]


def test_clear_falls_back_to_the_nine_marks(monkeypatch):
    """If Gazebo's model list cannot be read, the marks place_mark itself makes are still removed."""
    monkeypatch.setattr(place_mark.gazebo, "marks_in_world", lambda: None)
    assert place_mark.models_to_clear() == [f"ttt_mark_{cell}" for cell in range(9)]

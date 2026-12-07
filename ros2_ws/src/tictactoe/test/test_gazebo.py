"""Tests of gazebo.py and the ink model: the requests sent to Gazebo, without Gazebo running.

They need the course's whiteboard_setup package (through world.py), so they run
in the Kinova container.
"""

import math
import re
import types
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("whiteboard_setup")
from tictactoe import gazebo, strokes, world  # noqa: E402  (after the skip)


@pytest.mark.parametrize("mark", ["O", "X"])
def test_ink_strip_model(mark):
    model = ET.fromstring(world.ink_sdf(mark, "ttt_ink_4_0", 0.0053)).find("model")
    assert model.get("name") == "ttt_ink_4_0"
    assert model.findall("link/collision") == []
    shapes = [visual.find("geometry")[0] for visual in model.findall("link/visual")]
    assert [shape.tag for shape in shapes] == ["box", "cylinder", "cylinder"]
    # A strip of the line's width and the move's length, with a round end of the same width at each end
    length, width, height = (float(v) for v in shapes[0].find("size").text.split())
    assert (length, width) == (0.0053, world.MARK_LINE_WIDTH) and height < 0.001
    ends = sorted(float(visual.find("pose").text.split()[0]) for visual in model.findall("link/visual")[1:])
    assert ends == pytest.approx([-0.0053 / 2, 0.0053 / 2])
    assert all(float(shape.find("radius").text) == world.MARK_LINE_WIDTH / 2 for shape in shapes[1:])
    color = world.O_COLOR if mark == "O" else world.X_COLOR
    assert {visual.find("material/diffuse").text for visual in model.findall("link/visual")} == {color}


def test_ink_of_an_unknown_mark_is_refused():
    with pytest.raises(ValueError):
        world.ink_sdf("Z", "ttt_ink_0_0", 0.005)


def test_ink_follows_the_pen(monkeypatch):
    """One strip per move, each centered on its move and turned along it, with a name of its own."""
    spawned = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: spawned.append((sdf, name, x, y, yaw)) or True)
    ink = gazebo.Ink("O", 4)
    points = strokes.circle_points((0.31, 0.05), world.O_DRAW_RADIUS)
    for start, end in zip(points, points[1:]):
        ink.segment(start, end)
    assert [name for _, name, _, _, _ in spawned] == [f"ttt_ink_4_{i}" for i in range(strokes.CIRCLE_SEGMENTS)]
    for (sdf, name, x, y, yaw), start, end in zip(spawned, points, points[1:]):
        assert (x, y) == pytest.approx(((start[0] + end[0]) / 2, (start[1] + end[1]) / 2))
        assert yaw == pytest.approx(math.atan2(end[1] - start[1], end[0] - start[0]))
        strip = ET.fromstring(sdf).find("model/link/visual/geometry/box/size").text.split()
        assert float(strip[0]) == pytest.approx(math.dist(start, end))


def test_a_refused_strip_is_reported_but_does_not_stop_the_drawing(monkeypatch):
    asked = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) and False)
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: [])
    warnings = []
    ink = gazebo.Ink("X", 0, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    ink.segment((0.31, 0.0), (0.32, 0.0))
    assert ink.count == 2 and len(warnings) == 2
    # Each strip was asked for INK_TRIES times before giving up
    assert asked == ["ttt_ink_0_0"] * gazebo.INK_TRIES + ["ttt_ink_0_1"] * gazebo.INK_TRIES


def test_a_strip_gazebo_misses_once_is_asked_for_again(monkeypatch):
    answers, asked = iter([False, True, True]), []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) or next(answers))
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: None)      # the model list cannot be read
    warnings = []
    ink = gazebo.Ink("O", 4, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    ink.segment((0.31, 0.0), (0.32, 0.0))
    # The first strip took two asks, under the same name; the second took one
    assert asked == ["ttt_ink_4_0", "ttt_ink_4_0", "ttt_ink_4_1"] and warnings == []


def test_create_request_text():
    request = gazebo.create_request(world.ink_sdf("O", "ttt_ink_4_0", 0.005), "ttt_ink_4_0", 0.31, -0.02, 0.4)
    assert request.count('"') == 4 and "\\" not in request and "\n" not in request
    assert 'name: "ttt_ink_4_0" allow_renaming: false' in request
    numbers = [float(n) for n in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", request.split("pose: ")[1])]
    assert numbers[:3] == pytest.approx((0.31, -0.02, world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT))
    assert 2 * math.atan2(numbers[3], numbers[4]) == pytest.approx(0.4)


def fake_gz(stdout, returncode=0):
    return lambda *args, **kwargs: types.SimpleNamespace(stdout=stdout, returncode=returncode)


def test_marks_in_world_picks_out_marks_and_ink(monkeypatch):
    listing = ("Requesting state for world [tictactoe]...\n\nAvailable models:\n    - ground_plane\n    - ttt_station\n"
               "    - ttt_camera\n    - gen3_lite\n    - ttt_board\n    - ttt_mark_4\n    - ttt_ink_0_0\n    - ttt_ink_0_19\n")
    monkeypatch.setattr(gazebo.subprocess, "run", fake_gz(listing))
    assert gazebo.marks_in_world() == ["ttt_ink_0_0", "ttt_ink_0_19", "ttt_mark_4"]


def test_marks_in_world_without_gazebo(monkeypatch):
    monkeypatch.setattr(gazebo.subprocess, "run", fake_gz("", returncode=1))
    assert gazebo.marks_in_world() is None


def test_a_strip_gazebo_made_but_answered_late_is_not_asked_for_again(monkeypatch):
    asked = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) and False)
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: ["ttt_ink_4_0", "ttt_mark_2"])
    warnings = []
    ink = gazebo.Ink("O", 4, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    # The strip is in Gazebo's model list, so it is there: no second ask, no warning
    assert asked == ["ttt_ink_4_0"] and warnings == []


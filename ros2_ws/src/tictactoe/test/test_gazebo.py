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


SEGMENTS = [((0.30, 0.0), (0.31, 0.0)), ((0.31, 0.0), (0.31, 0.01))]


@pytest.fixture(autouse=True)
def previews(monkeypatch):
    """never send markers to a gazebo window that may be running; record them instead."""
    sent = []
    monkeypatch.setattr(gazebo, "_send_preview", lambda request: sent.append(request) or True)
    return sent


@pytest.mark.parametrize("mark", ["O", "X"])
def test_ink_model(mark):
    """one model: a strip per move, centered on it and turned along it, with a round end at each end."""
    model = ET.fromstring(world.ink_sdf(mark, "ttt_ink_4", SEGMENTS)).find("model")
    assert model.get("name") == "ttt_ink_4"
    assert model.findall("link/collision") == []
    visuals = model.findall("link/visual")
    shapes = [visual.find("geometry")[0].tag for visual in visuals]
    assert shapes == ["box", "cylinder", "cylinder"] * len(SEGMENTS)
    for i, (start, end) in enumerate(SEGMENTS):
        strip = visuals[3 * i]
        length, width, height = (float(v) for v in strip.find("geometry/box/size").text.split())
        assert (length, width) == (pytest.approx(math.dist(start, end)), world.MARK_LINE_WIDTH) and height < 0.001
        x, y, _, _, _, yaw = (float(v) for v in strip.find("pose").text.split())
        assert (x, y) == pytest.approx(((start[0] + end[0]) / 2, (start[1] + end[1]) / 2))
        assert yaw == pytest.approx(math.atan2(end[1] - start[1], end[0] - start[0]))
        ends = [tuple(float(v) for v in visuals[3 * i + j].find("pose").text.split()[:2]) for j in (1, 2)]
        assert ends == [pytest.approx(start), pytest.approx(end)]
    assert all(float(v.find("geometry/cylinder/radius").text) == world.MARK_LINE_WIDTH / 2 for v in visuals[1::3])
    color = world.O_COLOR if mark == "O" else world.X_COLOR
    assert {visual.find("material/diffuse").text for visual in visuals} == {color}


@pytest.mark.parametrize("mark, segments", [("Z", SEGMENTS), ("O", [])])
def test_bad_ink_is_refused(mark, segments):
    with pytest.raises(ValueError):
        world.ink_sdf(mark, "ttt_ink_0", segments)


def test_ink_is_laid_once_for_the_whole_mark(monkeypatch, previews):
    """while drawing only previews go out, one per move; lay() sends one model with every move in it."""
    spawned = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: spawned.append((sdf, name, x, y, yaw)) or True)
    ink = gazebo.Ink("O", 4)
    points = strokes.circle_points((0.31, 0.05), world.O_DRAW_RADIUS)
    for start, end in zip(points, points[1:]):
        ink.segment(start, end)
    assert spawned == []
    assert len(previews) == strokes.CIRCLE_SEGMENTS
    assert ink.lay() is True
    (sdf, name, x, y, yaw), = spawned
    assert (name, x, y, yaw) == ("ttt_ink_4", 0.0, 0.0, 0.0)
    strips = ET.fromstring(sdf).findall("model/link/visual/geometry/box")
    assert len(strips) == strokes.CIRCLE_SEGMENTS


def test_no_ink_without_a_drawing(monkeypatch):
    spawned = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda *args: spawned.append(args) or True)
    assert gazebo.Ink("X", 0).lay() is False and spawned == []


def test_refused_ink_is_reported_but_does_not_stop_the_game(monkeypatch):
    asked = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) and False)
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: [])
    warnings = []
    ink = gazebo.Ink("X", 0, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    assert ink.lay() is False and len(warnings) == 1
    # asked INK_TRIES times before giving up
    assert asked == ["ttt_ink_0"] * gazebo.INK_TRIES


def test_ink_gazebo_misses_once_is_asked_for_again(monkeypatch):
    answers, asked = iter([False, True]), []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) or next(answers))
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: None)      # the model list cannot be read
    warnings = []
    ink = gazebo.Ink("O", 4, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    assert ink.lay() is True
    assert asked == ["ttt_ink_4", "ttt_ink_4"] and warnings == []


def test_create_request_text():
    request = gazebo.create_request(world.ink_sdf("O", "ttt_ink_4", SEGMENTS), "ttt_ink_4", 0.31, -0.02, 0.4)
    assert request.count('"') == 4 and "\\" not in request and "\n" not in request
    assert 'name: "ttt_ink_4" allow_renaming: false' in request
    numbers = [float(n) for n in re.findall(r"-?\d+\.\d+(?:e-?\d+)?", request.split("pose: ")[1])]
    assert numbers[:3] == pytest.approx((0.31, -0.02, world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT))
    assert 2 * math.atan2(numbers[3], numbers[4]) == pytest.approx(0.4)


def fake_gz(stdout, returncode=0):
    return lambda *args, **kwargs: types.SimpleNamespace(stdout=stdout, returncode=returncode)


def test_marks_in_world_picks_out_marks_and_ink(monkeypatch):
    listing = ("Requesting state for world [tictactoe]...\n\nAvailable models:\n    - ground_plane\n    - ttt_station\n"
               "    - ttt_camera\n    - gen3_lite\n    - ttt_board\n    - ttt_mark_4\n    - ttt_ink_0\n    - ttt_ink_8\n")
    monkeypatch.setattr(gazebo.subprocess, "run", fake_gz(listing))
    assert gazebo.marks_in_world() == ["ttt_ink_0", "ttt_ink_8", "ttt_mark_4"]


def test_marks_in_world_without_gazebo(monkeypatch):
    monkeypatch.setattr(gazebo.subprocess, "run", fake_gz("", returncode=1))
    assert gazebo.marks_in_world() is None


def test_ink_gazebo_made_but_answered_late_is_not_asked_for_again(monkeypatch):
    asked = []
    monkeypatch.setattr(gazebo, "spawn_on_board", lambda sdf, name, x, y, yaw: asked.append(name) and False)
    monkeypatch.setattr(gazebo, "marks_in_world", lambda: ["ttt_ink_4", "ttt_mark_2"])
    warnings = []
    ink = gazebo.Ink("O", 4, logger=types.SimpleNamespace(warn=warnings.append))
    ink.segment((0.30, 0.0), (0.31, 0.0))
    # the ink is in Gazebo's model list, so it is there: no second ask, no warning
    assert ink.lay() is True
    assert asked == ["ttt_ink_4"] and warnings == []


def _markers(request):
    """the markers in a Marker_V request: (type, id, x, y, sx, sy) each."""
    found = re.findall(r"id: (\d+), type: (\w+), pose: \{position: \{x: ([-\d.e]+), y: ([-\d.e]+), z: ([-\d.e]+)\}"
                       r".*?scale: \{x: ([-\d.e]+), y: ([-\d.e]+)", request)
    return [(kind, int(i), float(x), float(y), float(z), float(sx), float(sy)) for i, kind, x, y, z, sx, sy in found]


def test_preview_of_one_move():
    """a strip along the move and a round end where it stopped, in gazebo's world frame, above the ink layer."""
    request = gazebo.preview_request("X", 4, 3, (0.30, 0.0), (0.31, 0.01))
    assert request.count("marker {") == 2 and request.count('ns: "ttt_preview_4"') == 2
    assert "\n" not in request and request.count('"') == 4
    (kind, i, x, y, z, sx, sy), (end_kind, end_i, ex, ey, ez, esx, esy) = _markers(request)
    assert (kind, i, end_kind, end_i) == ("BOX", 6, "CYLINDER", 7)
    assert (x, y) == pytest.approx((0.305, 0.005)) and (ex, ey) == pytest.approx((0.31, 0.01))
    assert z == pytest.approx(world.BOARD_TOP_Z + world.GAZEBO_BASE_HEIGHT + 1.5 * world.MARK_LAYER) == ez
    assert (sx, sy) == pytest.approx((math.dist((0.30, 0.0), (0.31, 0.01)), world.MARK_LINE_WIDTH))
    assert (esx, esy) == pytest.approx((world.MARK_LINE_WIDTH, world.MARK_LINE_WIDTH))
    r, g, b, _ = world.X_COLOR.split()
    assert f"diffuse: {{r: {r}, g: {g}, b: {b}, a: 1}}" in request


def test_first_move_preview_has_both_round_ends():
    kinds = [m[0] for m in _markers(gazebo.preview_request("O", 0, 0, (0.30, 0.0), (0.31, 0.0)))]
    assert kinds == ["BOX", "CYLINDER", "CYLINDER"]


def test_ink_previews_each_move_as_it_is_drawn(previews):
    ink = gazebo.Ink("O", 2)
    ink.segment(*SEGMENTS[0])
    assert len(previews) == 1
    ink.segment(*SEGMENTS[1])
    assert len(previews) == 2 and 'ns: "ttt_preview_2", id: 2,' in previews[1]


def test_a_retried_drawing_reuses_the_preview_ids(previews):
    """the retry's markers replace the failed drawing's, rather than piling up."""
    first, retry = gazebo.Ink("X", 5), gazebo.Ink("X", 5)
    first.segment(*SEGMENTS[0])
    retry.segment(*SEGMENTS[0])
    assert _markers(previews[0])[0][:2] == _markers(previews[1])[0][:2]


def test_clear_previews(previews):
    gazebo.clear_previews()
    assert previews == ["marker {action: DELETE_ALL}"]


def test_preview_without_gz_does_not_stop_the_arm(monkeypatch):
    monkeypatch.undo()           # the real _send_preview, with no gz command to run
    monkeypatch.setattr(gazebo.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("gz")))
    assert gazebo.show_preview("O", 0, 0, (0.30, 0.0), (0.31, 0.0)) is False

"""Tests of board_client.py with made-up messages. They need ROS to import it, so they run in the Kinova container."""

import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
from tictactoe import board_client  # noqa: E402  (after the skip)


class FakeNode:
    """Records the subscriptions a BoardClient asks for."""

    def __init__(self):
        self.topics = []

    def create_subscription(self, msg_type, topic, callback, qos):
        self.topics.append(topic)


def cells_msg(count=9, frame="base_link"):
    """A PoseArray-like message with `count` cells, cell i at (0.3 + i / 100, -i / 100)."""
    poses = [SimpleNamespace(position=SimpleNamespace(x=0.3 + i / 100, y=-i / 100, z=-0.06)) for i in range(count)]
    return SimpleNamespace(header=SimpleNamespace(frame_id=frame), poses=poses)


def state_msg(board):
    return SimpleNamespace(data=board)


def test_subscribes_to_the_detector():
    node = FakeNode()
    board_client.BoardClient(node)
    assert node.topics == ["/board/cells", "/board/state"]


def test_ready_once_cells_and_state_arrive():
    client = board_client.BoardClient(FakeNode())
    assert not client.ready
    client.on_cells(cells_msg())
    assert not client.ready
    client.on_state(state_msg("....O...."))
    assert client.ready
    assert client.cell_center(4) == pytest.approx((0.34, -0.04))
    assert client.state == "....O...."


def test_cell_center_before_the_board_is_found():
    with pytest.raises(RuntimeError):
        board_client.BoardClient(FakeNode()).cell_center(0)


def test_malformed_messages_are_ignored():
    client = board_client.BoardClient(FakeNode())
    client.on_cells(cells_msg(count=4))
    client.on_cells(cells_msg(frame="camera_link"))
    client.on_state(state_msg("XO"))
    client.on_state(state_msg("XO..?...."))
    assert client.cells is None and client.state is None


def test_wait_for_mark_sees_a_mark_already_there():
    client = board_client.BoardClient(FakeNode())
    client.on_state(state_msg("....O...."))
    assert client.wait_for_mark(4, "O", timeout_s=0.0)


def test_wait_for_mark_times_out():
    client = board_client.BoardClient(FakeNode())
    client.on_state(state_msg("........."))
    started = time.monotonic()
    assert not client.wait_for_mark(4, "O", timeout_s=0.3)
    assert 0.3 <= time.monotonic() - started < 1.0
    assert not client.wait_for_mark(4, "X", timeout_s=0.0)       # and an O is not an X
    assert not board_client.BoardClient(FakeNode()).wait_until_ready(timeout_s=0.0)


def test_wait_for_mark_sees_a_mark_that_arrives_later():
    """The state changes in another thread, as it does when the node is spinning."""
    client = board_client.BoardClient(FakeNode())
    client.on_state(state_msg("........."))
    threading.Timer(0.3, client.on_state, [state_msg("....O....")]).start()
    assert client.wait_for_mark(4, "O", timeout_s=3.0)

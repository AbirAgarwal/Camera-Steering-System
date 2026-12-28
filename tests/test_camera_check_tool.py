"""Automated tests for the drawing helpers of tools/camera_hand_check.py.

The live window itself needs a camera and a person, so it is verified manually
(see README). These tests cover the parts that can run headless.
"""
import numpy as np

from tools import camera_hand_check as tool


def test_skeleton_connections_use_valid_landmark_indices():
    for a, b in tool.CONNECTIONS:
        assert 0 <= a < 21 and 0 <= b < 21 and a != b


def test_skeleton_covers_every_landmark():
    used = {i for edge in tool.CONNECTIONS for i in edge}
    assert used == set(range(21))


def test_wheel_draws_placeholder_without_two_hands():
    panel = np.zeros((200, 220, 3), dtype=np.uint8)
    tool._draw_wheel(panel, None, (110, 100), 60)
    assert panel.any()  # outline and "no two hands" text are drawn


def test_wheel_needle_moves_with_angle():
    centre, radius = (110, 100), 60
    right = np.zeros((200, 220, 3), dtype=np.uint8)
    left = np.zeros((200, 220, 3), dtype=np.uint8)
    tool._draw_wheel(right, 40.0, centre, radius)
    tool._draw_wheel(left, -40.0, centre, radius)
    # the needle points to different sides, so the images differ
    assert not np.array_equal(right, left)


def test_wheel_angle_is_clamped_for_drawing():
    panel_a = np.zeros((200, 220, 3), dtype=np.uint8)
    panel_b = np.zeros((200, 220, 3), dtype=np.uint8)
    tool._draw_wheel(panel_a, 90.0, (110, 100), 60)
    tool._draw_wheel(panel_b, 500.0, (110, 100), 60)
    # both angles are clamped to 90 degrees, so the drawing is identical
    assert np.array_equal(panel_a, panel_b)

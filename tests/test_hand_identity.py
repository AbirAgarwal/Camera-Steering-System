"""Anatomical hand identity: mirrored coordinates, one-hand and two-hand
assignment, reassignment, temporary disappearance and crossing hands."""
import pytest

from core.hand_identity import (HandIdentityTracker, LEFT, RIGHT, SOURCE_POSITION,
                                SOURCE_TRACKED, SOURCE_UNIDENTIFIED)
from core.synthetic import OPEN_PALM, WHEEL_GRIP, raised_hand, synth_hand

ASPECT = 16 / 9


def wheel(x, y=0.5):
    return synth_hand((x, y), WHEEL_GRIP)


def pedal(x, y=0.30):
    return raised_hand((x, y), OPEN_PALM)


def both_on_wheel(tracker, t, left_x=0.30, right_x=0.70):
    return tracker.assign([wheel(left_x), wheel(right_x)], t, ASPECT)


# -------------------------------------------------------- mirrored coordinates
def test_mirrored_picture_puts_the_users_right_hand_on_the_right():
    """The user's right hand is on their right in the room. The camera mirrors the
    picture, so it appears at the right of the mirrored frame. Scene coordinates
    are mirrored (x -> 1 - x) exactly as core/camera.py does."""
    room_right_hand_x, room_left_hand_x = 0.30, 0.70     # room view, camera-facing: left/right swapped
    mirrored = [wheel(1.0 - room_right_hand_x), wheel(1.0 - room_left_hand_x)]
    a = HandIdentityTracker().assign(mirrored, 0.0, ASPECT)
    assert a.right.palm_xy[0] == pytest.approx(0.70, abs=0.02)
    assert a.left.palm_xy[0] == pytest.approx(0.30, abs=0.02)
    assert a.sources == {LEFT: SOURCE_POSITION, RIGHT: SOURCE_POSITION}


def test_two_hands_without_history_are_ordered_by_picture_position():
    a = HandIdentityTracker().assign([pedal(0.7), wheel(0.3)], 0.0, ASPECT)
    assert a.left.palm_xy[0] < a.right.palm_xy[0]
    assert a.right.palm_xy[0] == pytest.approx(0.7, abs=0.02)


# ------------------------------------------------------------- one hand
def test_lone_hand_with_no_history_is_unidentified():
    """The bug: a right hand alone in the left half must not become the left hand."""
    a = HandIdentityTracker().assign([pedal(0.25)], 0.0, ASPECT)
    assert a.left is None and a.right is None
    assert a.sources == {}


def test_lone_right_hand_sliding_into_the_left_half_stays_right():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)
    tracker.assign([wheel(0.70)], 0.05, ASPECT)            # left hand has left the picture
    t, x = 0.05, 0.70
    last = None
    for _ in range(8):                                      # right hand slides left in small steps
        x -= 0.05
        t += 0.1
        last = tracker.assign([wheel(x)], t, ASPECT)
        assert last.right is not None and last.left is None
    assert x < 0.5 and last.sources == {RIGHT: SOURCE_TRACKED}


def test_right_hand_that_swings_across_in_one_step_is_not_called_left():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)
    tracker.assign([wheel(0.70)], 0.05, ASPECT)            # left hand gone, right on track
    a = tracker.assign([pedal(0.36)], 0.10, ASPECT)        # right hand jumps to the left half
    assert a.left is None and a.right is None               # neutral, not brake


def test_returning_hand_gets_no_identity_until_both_hands_are_visible():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)
    tracker.assign([wheel(0.70)], 0.05, ASPECT)            # left hand leaves
    a = tracker.assign([wheel(0.31)], 0.10, ASPECT)        # a hand comes back, right absent
    assert a.left is None and a.right is None


def test_one_hand_keeps_its_side_and_the_other_hand_takes_the_other_side():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)
    tracker.assign([wheel(0.70)], 0.05, ASPECT)            # only the right hand
    a = tracker.assign([wheel(0.70), wheel(0.30)], 0.10, ASPECT)   # left comes back
    assert a.right.palm_xy[0] == pytest.approx(0.70, abs=0.01)
    assert a.left.palm_xy[0] == pytest.approx(0.30, abs=0.01)
    assert a.sources == {RIGHT: SOURCE_TRACKED, LEFT: SOURCE_POSITION}


# ----------------------------------------------------- disappearance / timeout
def test_identity_is_forgotten_after_the_timeout():
    tracker = HandIdentityTracker(timeout_s=1.0)
    both_on_wheel(tracker, 0.0)
    a = tracker.assign([wheel(0.30)], 5.0, ASPECT)
    assert a.left is None and a.right is None
    assert a.sources == {}


def test_two_hands_reseed_by_position_after_the_tracks_expire():
    tracker = HandIdentityTracker(timeout_s=1.0)
    both_on_wheel(tracker, 0.0)
    a = tracker.assign([wheel(0.70), wheel(0.30)], 5.0, ASPECT)
    assert a.left.palm_xy[0] < a.right.palm_xy[0]
    assert a.sources == {LEFT: SOURCE_POSITION, RIGHT: SOURCE_POSITION}


# --------------------------------------------------------------- crossing
def test_overlapping_hands_have_no_identity_while_they_overlap():
    """Hands passing each other cannot be told apart by position, so the frames
    where they overlap are neutral rather than guessed."""
    tracker = HandIdentityTracker()
    a_x, b_x = 0.40, 0.60                 # a starts left, b starts right
    tracker.assign([wheel(a_x), wheel(b_x)], 0.0, ASPECT)
    t = 0.0
    overlap_results = []
    for _ in range(10):
        a_x += 0.02
        b_x -= 0.02
        t += 0.1
        overlapping = abs(a_x - b_x) * ASPECT < 0.10
        r = tracker.assign([wheel(a_x), wheel(b_x)], t, ASPECT)
        if overlapping:
            overlap_results.append(r)
            assert r.left is None and r.right is None
    assert overlap_results, "the hands should have overlapped"


def test_identity_after_crossing_comes_from_picture_order_and_is_marked_so():
    """After the hands pass each other, identity is re-established by picture
    order (valid for the mirrored picture) and marked 'position', so the
    diagnostic panel shows it was not tracked through the crossing."""
    tracker = HandIdentityTracker()
    tracker.assign([wheel(0.40), wheel(0.60)], 0.0, ASPECT)
    tracker.assign([wheel(0.50), wheel(0.50)], 0.1, ASPECT)     # overlapping
    r = tracker.assign([wheel(0.62), wheel(0.38)], 0.2, ASPECT)  # separated again
    assert r.left.palm_xy[0] == pytest.approx(0.38, abs=0.01)
    assert r.right.palm_xy[0] == pytest.approx(0.62, abs=0.01)
    assert r.sources == {LEFT: SOURCE_POSITION, RIGHT: SOURCE_POSITION}


def test_ordinary_separated_frame_keeps_identity_from_track():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)                                  # L=0.30, R=0.70
    r = tracker.assign([wheel(0.30), wheel(0.70)], 0.05, ASPECT)
    assert r.sources == {LEFT: SOURCE_TRACKED, RIGHT: SOURCE_TRACKED}
    assert r.left.palm_xy[0] == pytest.approx(0.30, abs=0.01)


def test_reset_forgets_all_identities():
    tracker = HandIdentityTracker()
    both_on_wheel(tracker, 0.0)
    tracker.reset()
    assert tracker.track_palm(LEFT) is None and tracker.track_palm(RIGHT) is None

"""Input release: keys must never stay stuck, whatever happens."""
from __future__ import annotations

import pytest

from controllers.input_manager import ARM_COUNTDOWN_S, EXTERNAL, InputManager
from controllers.keyboard_controller import KeyboardController, RecordingKeySender
from core.controls import ControlFrame, NEUTRAL
from config.settings import KEY_DEFAULTS

MAPPING = dict(KEY_DEFAULTS)
LIVE = ControlFrame(steering=0.9, throttle=0.8, brake=0.0, tracking_ok=True)


def test_steering_and_throttle_press_expected_keys():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(LIVE)
    assert sender.down == {"d", "w"}


def test_neutral_frame_releases_everything():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(LIVE)
    ctl.apply(ControlFrame(tracking_ok=True))
    assert sender.down == set()
    assert ctl.held_keys == frozenset()


def test_tracking_lost_releases_even_with_pedals_reported():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(LIVE)
    ctl.apply(ControlFrame(steering=0.9, throttle=0.8, tracking_ok=False))
    assert sender.down == set()


def test_no_duplicate_presses_while_held():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    for _ in range(10):
        ctl.apply(LIVE)
    presses = [e for e in sender.events if e[0] == "press"]
    assert len(presses) == 2


def test_release_all_is_idempotent_and_clears_state():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(LIVE)
    ctl.release_all()
    ctl.release_all()
    assert sender.down == set() and ctl.held_keys == frozenset()


def test_release_all_continues_after_a_failing_release():
    class FlakySender(RecordingKeySender):
        def release(self, key):
            if key == "d":
                raise OSError("boom")
            super().release(key)

    sender = FlakySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(LIVE)
    ctl.release_all()
    assert "w" not in sender.down  # the other key was still released


def test_pause_and_resume_taps_are_balanced():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(ControlFrame(tracking_ok=True, pause=True))
    ctl.apply(ControlFrame(tracking_ok=True, pause=True))   # already paused: no second tap
    ctl.apply(ControlFrame(tracking_ok=True, resume=True))
    taps = [e for e in sender.events if e[0] == "tap"]
    assert len(taps) == 2


# ------------------------------------------------------------- input manager
class ClockStub:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def armed_manager(sender, clock):
    mgr = InputManager(MAPPING, sender_factory=lambda: sender, clock=clock)
    mgr.set_mode(EXTERNAL)
    mgr.request_arm()
    clock.now += ARM_COUNTDOWN_S + 0.1
    mgr.dispatch(NEUTRAL)
    assert mgr.armed
    return mgr


def test_builtin_mode_sends_no_keys():
    sender = RecordingKeySender()
    mgr = InputManager(MAPPING, sender_factory=lambda: sender, clock=ClockStub())
    out = mgr.dispatch(LIVE)
    assert out == LIVE and sender.events == []


def test_external_mode_requires_countdown_before_keys():
    sender = RecordingKeySender()
    clock = ClockStub()
    mgr = InputManager(MAPPING, sender_factory=lambda: sender, clock=clock)
    mgr.set_mode(EXTERNAL)
    mgr.request_arm()
    assert mgr.dispatch(LIVE) == NEUTRAL
    assert sender.events == []
    clock.now += ARM_COUNTDOWN_S + 0.01
    mgr.dispatch(LIVE)
    assert sender.down == {"d", "w"}


def test_disarm_releases_all_keys():
    sender = RecordingKeySender()
    clock = ClockStub()
    mgr = armed_manager(sender, clock)
    mgr.dispatch(LIVE)
    mgr.disarm()
    assert sender.down == set()


def test_switching_back_to_builtin_releases_keys():
    sender = RecordingKeySender()
    clock = ClockStub()
    mgr = armed_manager(sender, clock)
    mgr.dispatch(LIVE)
    mgr.set_mode("builtin")
    assert sender.down == set()


def test_tracking_loss_while_armed_releases_keys():
    sender = RecordingKeySender()
    clock = ClockStub()
    mgr = armed_manager(sender, clock)
    mgr.dispatch(LIVE)
    mgr.dispatch(ControlFrame(tracking_ok=False))
    assert sender.down == set()


def test_error_in_sender_releases_and_disarms():
    class ExplodingSender(RecordingKeySender):
        def press(self, key):
            raise RuntimeError("sendinput failed")

    sender = ExplodingSender()
    clock = ClockStub()
    mgr = InputManager(MAPPING, sender_factory=lambda: sender, clock=clock)
    mgr.set_mode(EXTERNAL)
    mgr.request_arm()
    clock.now += ARM_COUNTDOWN_S + 0.1
    mgr.dispatch(NEUTRAL)
    out = mgr.dispatch(LIVE)
    assert out == NEUTRAL
    assert not mgr.armed
    assert "failed" in mgr.last_error


def test_shutdown_always_releases_even_after_error():
    sender = RecordingKeySender()
    clock = ClockStub()
    mgr = armed_manager(sender, clock)
    mgr.dispatch(LIVE)
    mgr.shutdown()
    mgr.shutdown()
    assert sender.down == set()


def test_arming_outside_external_mode_is_refused():
    mgr = InputManager(MAPPING, clock=ClockStub())
    with pytest.raises(RuntimeError):
        mgr.request_arm()


def test_unavailable_keyboard_backend_reports_error_without_crashing():
    def broken_factory():
        raise ImportError("pyautogui missing")

    clock = ClockStub()
    mgr = InputManager(MAPPING, sender_factory=broken_factory, clock=clock)
    mgr.set_mode(EXTERNAL)
    mgr.request_arm()
    clock.now += ARM_COUNTDOWN_S + 0.1
    mgr.dispatch(NEUTRAL)
    assert not mgr.armed
    assert "Keyboard output unavailable" in mgr.last_error


def test_brake_presses_the_brake_key_and_nothing_else():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(ControlFrame(brake=0.8, tracking_ok=True))
    assert sender.down == {MAPPING["brake"]}
    assert "space" not in sender.down


def test_tracking_lost_during_braking_releases_the_brake_key():
    sender = RecordingKeySender()
    ctl = KeyboardController(sender, MAPPING)
    ctl.apply(ControlFrame(brake=0.8, tracking_ok=True))
    ctl.apply(ControlFrame(brake=0.8, tracking_ok=False))
    assert sender.down == set()

"""Guided gesture test: step progression, pass/fail, retry, skip, timeouts."""
from core.gesture_engine import ACCELERATE, BRAKE, PAUSE, RECALIBRATE, RESUME
from core.gesture_test import (DEFAULT_TIMEOUT_S, PASS_DISPLAY_S, STEPS, GestureTestSession,
                               StepStatus)


def test_steps_cover_each_gesture_exactly_once():
    names = [s.gesture for s in STEPS]
    assert names == [ACCELERATE, BRAKE, PAUSE, RESUME, RECALIBRATE]
    assert len(set(names)) == 5


def test_every_step_has_instructions_and_kind():
    for step in STEPS:
        assert step.title and step.instructions
        assert step.kind in ("held", "event")


def test_start_marks_first_step_testing():
    s = GestureTestSession()
    s.start(now=0.0)
    assert s.current.gesture == ACCELERATE
    assert s.statuses[0] is StepStatus.TESTING
    assert s.attempts[0] == 1


def test_held_gesture_passes_and_advances_after_display_time():
    s = GestureTestSession()
    s.start(0.0)
    s.update(1.0, active={ACCELERATE}, events=set())
    assert s.statuses[0] is StepStatus.PASSED
    assert s.feedback(1.0) == "passed"
    assert s.index == 0                       # still showing the pass
    s.update(1.0 + PASS_DISPLAY_S, active=set(), events=set())
    assert s.index == 1
    assert s.current.gesture == BRAKE


def test_event_gesture_passes_on_event_not_on_active():
    s = GestureTestSession(timeout_s=60)
    s.start(0.0)
    # walk to the pause step
    for _ in range(2):
        s.update(0.0, active=set(), events=set())
        s.skip(0.0)
    assert s.current.gesture == PAUSE
    s.update(1.0, active={PAUSE}, events=set())           # held but no event yet
    assert s.statuses[s.index] is StepStatus.TESTING
    s.update(1.5, active=set(), events={PAUSE})
    assert s.statuses[s.index] is StepStatus.PASSED


def test_no_gesture_fails_after_timeout_and_waits_for_user():
    s = GestureTestSession(timeout_s=DEFAULT_TIMEOUT_S)
    s.start(0.0)
    s.update(DEFAULT_TIMEOUT_S - 0.1, active=set(), events=set())
    assert s.statuses[0] is StepStatus.TESTING
    s.update(DEFAULT_TIMEOUT_S, active=set(), events=set())
    assert s.statuses[0] is StepStatus.FAILED
    assert s.index == 0                       # does not move on by itself
    assert s.feedback(DEFAULT_TIMEOUT_S) == "failed"


def test_retry_restarts_the_timer_and_counts_attempts():
    s = GestureTestSession(timeout_s=5.0)
    s.start(0.0)
    s.update(5.0, active=set(), events=set())
    assert s.statuses[0] is StepStatus.FAILED
    s.retry(6.0)
    assert s.statuses[0] is StepStatus.TESTING
    assert s.attempts[0] == 2
    assert s.time_left(6.0) == 5.0
    s.update(10.0, active=set(), events=set())   # 4 s into the retry: still testing
    assert s.statuses[0] is StepStatus.TESTING
    s.update(11.0, active={ACCELERATE}, events=set())
    assert s.statuses[0] is StepStatus.PASSED


def test_skip_marks_step_skipped_not_failed():
    s = GestureTestSession()
    s.start(0.0)
    s.skip(1.0)
    assert s.statuses[0] is StepStatus.SKIPPED
    assert s.failed_count == 0
    assert s.current.gesture == BRAKE


def test_finishes_after_all_steps_and_counts_results():
    s = GestureTestSession(timeout_s=1.0)
    s.start(0.0)
    t = 0.0
    passing = {ACCELERATE, BRAKE}
    events = {PAUSE, RESUME, RECALIBRATE}
    for step in STEPS:
        if step.gesture in passing:
            s.update(t, active={step.gesture}, events=set())
        else:
            s.update(t, active=set(), events={step.gesture})
        t += PASS_DISPLAY_S + 0.1
        s.update(t, active=set(), events=set())
        t += 0.01
    assert s.finished
    assert s.passed_count == 5 and s.failed_count == 0
    assert s.current is None
    assert s.feedback(t) == "passed"


def test_last_seen_reports_gestures_of_the_frame():
    s = GestureTestSession()
    s.start(0.0)
    s.update(0.1, active={BRAKE}, events={RESUME})
    assert s.last_seen == frozenset({BRAKE, RESUME})


def test_update_before_start_is_harmless():
    s = GestureTestSession()
    s.update(0.0, active={ACCELERATE}, events=set())
    assert s.current.gesture == ACCELERATE
    assert s.statuses[0] is StepStatus.WAITING

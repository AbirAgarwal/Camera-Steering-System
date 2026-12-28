import sys
sys.path.insert(0, ".")
from core.gesture_engine import GestureEngine
from core.landmarks import assign_sides
from core.synthetic import raised_hand, synth_hand, WHEEL_GRIP, OPEN_PALM, wheel_reference_y
from config.settings import GESTURE_DEFAULTS
import copy

ASPECT = 4 / 3
REF = wheel_reference_y(0.0)  # wrists at neutral height


def run(label, hands_fn, frames=40):
    eng = GestureEngine(copy.deepcopy(GESTURE_DEFAULTS), 1.0, neutral_y=0.5)
    t = 0.0
    last = None
    for _ in range(frames):
        hands = hands_fn()
        left, right = assign_sides(hands)
        last = eng.update(left, right, t, ASPECT, reference_y=REF)
        t += 1 / 30
    sides = ", ".join(f"{h.palm_xy[0]:.2f}" for h in hands)
    print(f"{label:<52} hands_x=[{sides}] -> active={sorted(last.active)} throttle={last.throttle:.2f} brake={last.brake:.2f}")


def both(right_y=0.25, left_y=0.5, right_x=0.70, left_x=0.30):
    return lambda: [synth_hand((left_x, left_y), WHEEL_GRIP, label="L"),
                    raised_hand((right_x, right_y), OPEN_PALM, label="R")]

print("--- A. two hands, normal positions")
run("A1 right raised high, left on wheel", both())
run("A2 right raised, left wrist sways up 0.07", both(left_y=0.43))
run("A3 right raised, left wrist sways up 0.12", both(left_y=0.38))
run("A4 right raised, left wrist up 0.12, right only 0.10 up", both(right_y=0.40, left_y=0.38))

print("--- B. only the right hand is visible")
run("B1 lone right hand, right half (x=0.70)", lambda: [raised_hand((0.70, 0.25), OPEN_PALM, label="R")])
run("B2 lone right hand, left half (x=0.35)", lambda: [raised_hand((0.35, 0.25), OPEN_PALM, label="R")])

print("--- C. right hand crossing the centre line")
for x in (0.42, 0.46, 0.50, 0.54, 0.58):
    run(f"C right hand alone at x={x:.2f}", lambda x=x: [raised_hand((x, 0.25), OPEN_PALM, label="R")], frames=3)

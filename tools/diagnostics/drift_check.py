import sys, json, math
sys.path.insert(0, ".")
from core.calibration import CalibrationStore
from core.steering import wheel_angle_deg
cal = CalibrationStore().load()
ASPECT = 4/3
LX, RX = 0.30, 0.70          # assumed palm x on the wheel (picture)
def angle(yl, yr):
    return wheel_angle_deg((LX, yl), (RX, yr), ASPECT)
neutral_y = cal.neutral_wrist_y
ref0_angle = cal.neutral_angle_deg
print("calibration neutral angle %.1f deg, neutral wrist y %.3f" % (cal.neutral_angle_deg, neutral_y))
print("hands at rest, angle:", round(angle(neutral_y, neutral_y), 2))
print()
print("Right hand raised by r (frame heights), left hand stays on the wheel")
print(" r    raw_angle  expected_R(frozen ref)  raise_R(frozen)  expected_R(tracking ref)  raise_R(tracking)  expected_L(tracking)  raise_L(tracking)")
ref_track = ref0_angle
for r in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20]:
    yr = neutral_y - r
    raw = angle(neutral_y, yr)
    eL_f, eR_f = cal.expected_hand_y(ref0_angle)
    eL_t, eR_t = cal.expected_hand_y(ref_track)
    print(f"{r:4.2f}  {raw:8.2f}     {eR_f:.3f}                  {eR_f - yr:+.3f}           {eR_t:.3f}                    {eR_t - yr:+.3f}              {eL_t:.3f}                {eL_t - neutral_y:+.3f}")
    ref_track = raw          # the live pipeline follows the raw angle while no pedal is active

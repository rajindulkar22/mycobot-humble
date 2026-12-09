#!/usr/bin/env python3
"""Drive the myCobot 280 (Jetson) from a gamepad plugged into a laptop.

Runs on the LAPTOP. The Jetson must be running Server_280_jetson.py (port 9000).

  pip install pygame pymycobot
  python joystick_teleop.py --ip 192.168.178.206

Controls (Xbox-style layout; button numbers can differ, use --debug to see them):
  Hold LB (deadman)  -> arm moves only while held
  Left stick  X / Y  -> J1 / J2
  Right stick X / Y  -> J4 / J3
  LT / RT            -> J5 - / +
  X / Y (or D-pad)   -> J6 - / +
  A / B              -> gripper open / close
  START              -> go to zero (all joints 0)
  Release LB         -> stop
"""
import argparse
import time

import pygame

try:
    from pymycobot import MyCobot280Socket as CobotSocket
except ImportError:  # older pymycobot
    from pymycobot import MyCobotSocket as CobotSocket

# Conservative joint limits for the 280 (degrees)
LIMITS = [(-165, 165), (-150, 150), (-150, 150), (-150, 150), (-160, 160), (-175, 175)]
DEADZONE = 0.15
RATE_HZ = 10
MAX_DEG_PER_S = 30  # joint speed at full stick deflection
MOVE_SPEED = 60     # pymycobot speed (1-100)

# Default Xbox mapping under SDL; override if --debug shows different numbers
BTN_A, BTN_B, BTN_X, BTN_Y, BTN_LB, BTN_START = 0, 1, 2, 3, 4, 7
AX_LX, AX_LY, AX_RX, AX_RY, AX_LT, AX_RT = 0, 1, 3, 4, 2, 5


def dz(v):
    return 0.0 if abs(v) < DEADZONE else v


def trigger(v):
    # Triggers rest at -1 and go to +1 when pressed
    return max(0.0, (v + 1) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.178.206")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--debug", action="store_true", help="print raw axes/buttons only")
    args = ap.parse_args()

    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise SystemExit("No joystick found on this computer.")
    js = pygame.joystick.Joystick(0)
    js.init()
    print(f"Joystick: {js.get_name()} ({js.get_numaxes()} axes, {js.get_numbuttons()} buttons)")

    if args.debug:
        print("Press buttons / move sticks one at a time. Ctrl-C to quit.")
        while True:
            for e in pygame.event.get():
                if e.type == pygame.JOYBUTTONDOWN:
                    print(f"BUTTON {e.button} pressed")
                elif e.type == pygame.JOYAXISMOTION and abs(e.value) > 0.6:
                    print(f"AXIS {e.axis} -> {e.value:+.2f}")
                elif e.type == pygame.JOYHATMOTION:
                    print(f"HAT {e.hat} -> {e.value}")
            time.sleep(0.02)

    mc = CobotSocket(args.ip, args.port)
    time.sleep(0.5)
    mc.power_on()
    angles = None
    for _ in range(5):
        angles = mc.get_angles()
        if isinstance(angles, list) and len(angles) == 6:
            break
        time.sleep(0.3)
    if not isinstance(angles, list) or len(angles) != 6:
        raise SystemExit(f"Could not read joint angles (got {angles!r}). Is another program (zero page / pickup page) using the arm?")
    target = list(angles)
    print("Connected. Start angles:", target)
    print("Hold LB to move. Ctrl-C to quit.")

    dt = 1.0 / RATE_HZ
    step = MAX_DEG_PER_S * dt
    was_enabled = False
    prev = {}

    def pressed(b):
        now = js.get_button(b)
        edge = now and not prev.get(b, 0)
        prev[b] = now
        return edge

    try:
        while True:
            t0 = time.time()
            pygame.event.pump()
            enabled = js.get_button(BTN_LB)

            if pressed(BTN_A):
                mc.set_gripper_state(0, 70)
            if pressed(BTN_B):
                mc.set_gripper_state(1, 70)
            if pressed(BTN_START) and enabled:
                print("\nGoing to zero...")
                mc.send_angles([0, 0, 0, 0, 0, 0], 40)
                target = [0.0] * 6
                time.sleep(3)
                continue

            if enabled:
                hat = js.get_hat(0) if js.get_numhats() else (0, 0)
                vel = [
                    dz(js.get_axis(AX_LX)),
                    -dz(js.get_axis(AX_LY)),
                    -dz(js.get_axis(AX_RY)),
                    dz(js.get_axis(AX_RX)),
                    trigger(js.get_axis(AX_RT)) - trigger(js.get_axis(AX_LT)),
                    float(hat[0]) + js.get_button(BTN_Y) - js.get_button(BTN_X),
                ]
                if any(abs(v) > 0 for v in vel):
                    for i, v in enumerate(vel):
                        lo, hi = LIMITS[i]
                        target[i] = min(hi, max(lo, target[i] + v * step))
                    mc.send_angles([round(a, 1) for a in target], MOVE_SPEED)
                    print("target:", [round(a, 1) for a in target], end="\r")
            elif was_enabled:
                mc.stop()  # deadman released
                print("\nStopped (LB released)")
            was_enabled = enabled

            time.sleep(max(0.0, dt - (time.time() - t0)))
    except KeyboardInterrupt:
        mc.stop()
        print("\nBye.")


if __name__ == "__main__":
    main()

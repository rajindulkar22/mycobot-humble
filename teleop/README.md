# Gamepad teleop

Drive the myCobot 280 (Jetson Nano) from an Xbox-style gamepad plugged into a laptop.

- `joystick_teleop.py` runs on the **laptop**: reads the gamepad, sends joint commands over Wi-Fi.
- `Server_280_jetson.py` runs on the **Jetson**: Elephant Robotics' socket server (port 9000) that forwards commands to the arm on `/dev/ttyTHS1`.

Only one program may use the arm at a time. Stop the zero-position page and the pickup page first.

## Run

On the Jetson:

    python3 Server_280_jetson.py

On the laptop:

    pip install pygame pymycobot
    python3 joystick_teleop.py --debug          # check button numbers
    python3 joystick_teleop.py --ip <jetson-ip>

## Controls (Xbox Series X)

| Input | Action |
|---|---|
| Hold LB | Enable; release stops the arm |
| Left stick | J1 / J2 |
| Right stick | J4 / J3 |
| LT / RT | J5 |
| X / Y (or D-pad) | J6 |
| A / B | Gripper open / close |
| START (with LB) | Go to zero |

## Credits

`Server_280_jetson.py` and the `pymycobot` library are by [Elephant Robotics](https://github.com/elephantrobotics) ([pymycobot](https://github.com/elephantrobotics/pymycobot)). The myCobot 280 is their robot.

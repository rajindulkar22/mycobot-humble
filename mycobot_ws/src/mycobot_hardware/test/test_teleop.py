"""Cartesian teleop checks that do not open the serial port."""

import math

from mycobot_hardware.mode_supervisor import ModeSupervisor
from mycobot_hardware.teleop_math import (
    GRIPPER_CLOSE,
    GRIPPER_HOLD,
    GRIPPER_OPEN,
    JOYSTICK_EVENT,
    JS_EVENT_AXIS,
    JS_EVENT_BUTTON,
    JS_EVENT_INIT,
    EpisodeRecorder,
    HandMapper,
    HandSample,
    JointHandMapper,
    JointHandPose,
    JointIntegrator,
    TeleopHold,
    ToolIntegrator,
    advance_joint_targets,
    arm_joint_targets,
    jog_target,
    joint_rates_from_gamepad,
    slider_targets,
    WorkspaceBox,
    apply_joystick_event,
    command_from_gamepad,
    decode_joystick_event,
    sample_from_landmarks,
)
from test_joint_feedback_cache import bare_node, load_driver


BOX = WorkspaceBox(50.0, 280.0, -200.0, 200.0, 60.0, 250.0)


class _Point:
    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z


def _landmarks(span=0.2, pinch=0.2, palm_x=0.5, palm_y=0.5):
    """Build 21 landmarks. Span is the wrist-to-middle image distance."""
    points = [_Point(palm_x, palm_y, 0.0) for _index in range(21)]
    points[0] = _Point(palm_x, palm_y, 0.0)
    points[5] = _Point(palm_x, palm_y, 0.0)
    points[17] = _Point(palm_x, palm_y, 0.0)
    points[9] = _Point(palm_x + span, palm_y, 0.0)
    points[4] = _Point(palm_x, palm_y, 0.0)
    points[8] = _Point(palm_x + pinch, palm_y, 0.0)
    return points


class _JogRequest:
    def __init__(self, x, y, z, speed=20, execute=True):
        self.x = x
        self.y = y
        self.z = z
        self.speed = speed
        self.execute = execute


class _JogResponse:
    def __init__(self):
        self.success = None
        self.message = ""
        self.commanded_xyz = None


class _JogRobot:
    """Fake controller whose joint 1 tracks the tool X change."""

    def __init__(self, solution=None, reject=False):
        self.coords = [180.0, 0.0, 120.0, -170.0, 0.0, -125.0]
        self.angles = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.calls = []
        self.sent = []
        self.fresh_mode = 0
        self.fixed_solution = solution
        self.reject = reject

    def is_controller_connected(self):
        self.calls.append("connected")
        return 1

    def is_power_on(self):
        return 1

    def get_error_information(self):
        return 0

    def is_moving(self):
        return 0

    def get_coords(self):
        self.calls.append("get_coords")
        return list(self.coords)

    def get_angles(self):
        self.calls.append("get_angles")
        return list(self.angles)

    def clear_error_information(self):
        self.calls.append("clear_error")

    def solve_inv_kinematics(self, coords, angles):
        self.calls.append("solve")
        if self.reject:
            return None
        if self.fixed_solution is not None:
            return self.fixed_solution
        solution = [float(value) for value in angles]
        solution[0] = float(coords[0]) - float(self.coords[0])
        return solution

    def set_fresh_mode(self, mode):
        self.fresh_mode = mode

    def get_fresh_mode(self):
        return self.fresh_mode

    def send_angles(self, angles, speed, _async=True):
        self.sent.append((list(angles), speed, _async))

    def stop(self):
        self.calls.append("stop")


def _jog_node():
    node = bare_node(load_driver())
    node.coord_motion_enabled = True
    node.multi_joint_motion_enabled = True
    node.replace_motion_enabled = True
    node.max_joint_step = 10.0
    node.max_speed = 20
    node.joint_limit_margin = 2.0
    node.coord_min_x = 50.0
    node.coord_max_x = 280.0
    node.coord_min_y = -200.0
    node.coord_max_y = 200.0
    node.coord_min_z = 20.0
    node.coord_max_z = 250.0
    node.coord_tool_tolerance = 25.0
    node.coord_angle_tolerance = 8.0
    node.coord_tolerance_mm = 8.0
    return node


def _jog(node, robot, x, y, z, execute=True):
    node.robot = robot
    response = _JogResponse()
    node.handle_jog_tool(_JogRequest(x, y, z, execute=execute), response)
    return response


def test_velocity_is_capped_and_clamped_to_the_box():
    tool = ToolIntegrator(BOX, max_speed_mm_s=40.0, timeout_s=0.2)
    first = tool.tick(
        1000.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.0, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert first["kind"] == "move"
    assert first["xyz"] == [100.0, 0.0, 100.0]

    second = tool.tick(
        1000.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.05, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert second["xyz"][0] == 102.0

    tool.xyz = [278.0, 0.0, 100.0]
    tool.last_tick = 1.05
    capped_x = tool.tick(
        40.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.10, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert capped_x["xyz"][0] == 280.0

    tool.xyz = [100.0, 198.0, 100.0]
    tool.last_tick = 1.10
    capped_y = tool.tick(
        0.0, 40.0, 0.0, True, GRIPPER_HOLD,
        now=1.15, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert capped_y["xyz"][1] == 200.0

    tool.xyz = [100.0, 0.0, 60.0]
    tool.last_tick = 1.15
    capped_z = tool.tick(
        0.0, 0.0, -40.0, True, GRIPPER_HOLD,
        now=1.20, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert capped_z["kind"] == "move"
    assert capped_z["xyz"][2] == 60.0


def test_deadman_release_and_timeout_need_a_new_press():
    tool = ToolIntegrator(BOX, max_speed_mm_s=40.0, timeout_s=0.2)
    tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.0, command_age=0.0, pose_xyz=(150.0, 0.0, 120.0),
    )
    released = tool.tick(
        10.0, 0.0, 0.0, False, GRIPPER_HOLD,
        now=1.05, command_age=0.0, pose_xyz=(150.0, 0.0, 120.0),
    )
    assert released["kind"] == "stop"
    assert tool.engaged is False

    tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=2.0, command_age=0.0, pose_xyz=(160.0, 0.0, 120.0),
    )
    stale = tool.tick(
        40.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=2.1, command_age=0.3, pose_xyz=(160.0, 0.0, 120.0),
    )
    assert stale["kind"] == "stop"
    ignored = tool.tick(
        40.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=2.2, command_age=0.0, pose_xyz=(130.0, 0.0, 90.0),
    )
    assert ignored["kind"] == "wait"
    tool.tick(
        0.0, 0.0, 0.0, False, GRIPPER_HOLD,
        now=2.3, command_age=0.0, pose_xyz=(130.0, 0.0, 90.0),
    )
    resumed = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=2.4, command_age=0.0, pose_xyz=(130.0, 0.0, 90.0),
    )
    assert resumed["kind"] == "move"
    assert resumed["xyz"] == [130.0, 0.0, 90.0]


def test_position_tracking_continues_after_the_hand_stops():
    tool = ToolIntegrator(BOX, max_speed_mm_s=40.0, timeout_s=0.2)
    tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.0, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
        track_position=True, offset_mm=(0.0, 0.0, 0.0),
    )
    first = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.05, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
        track_position=True, offset_mm=(0.0, 80.0, 0.0),
    )
    assert abs(first["xyz"][1] - 2.0) < 1.0e-6
    second = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=1.10, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
        track_position=True, offset_mm=(0.0, 80.0, 0.0),
    )
    assert abs(second["xyz"][1] - 4.0) < 1.0e-6


def test_gripper_press_is_edge_triggered():
    tool = ToolIntegrator(BOX)
    opened = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_OPEN,
        now=0.0, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert opened["gripper_edge"] == 0
    held = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_OPEN,
        now=0.05, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert held["gripper_edge"] is None
    closed = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_CLOSE,
        now=0.1, command_age=0.0, pose_xyz=(100.0, 0.0, 100.0),
    )
    assert closed["gripper_edge"] == 1


def test_low_tool_pose_is_lifted_to_the_box():
    tool = ToolIntegrator(BOX)
    decision = tool.tick(
        0.0, 0.0, 0.0, True, GRIPPER_HOLD,
        now=0.0, command_age=0.0, pose_xyz=(100.0, 0.0, 40.0),
    )
    assert decision["xyz"][2] == 60.0


def test_joystick_stick_maps_to_base_axes():
    up = command_from_gamepad(
        {0: 0, 1: -32767, 4: 0},
        {4: 1},
        max_speed_mm_s=40.0,
    )
    assert up.vx_mm_s == 40.0
    assert up.vy_mm_s == 0.0
    assert up.vz_mm_s == 0.0
    assert up.deadman is True

    right = command_from_gamepad({0: 32767, 1: 0, 4: 0}, {4: 1})
    assert right.vy_mm_s == 40.0
    assert right.vx_mm_s == 0.0

    lift = command_from_gamepad({0: 0, 1: 0, 4: -32767}, {4: 1})
    assert lift.vz_mm_s == 40.0


def test_joystick_deadzone_buttons_and_events():
    quiet = command_from_gamepad({0: 1000, 1: -1000, 4: 0}, {4: 0})
    assert quiet.vx_mm_s == 0.0
    assert quiet.vy_mm_s == 0.0
    assert quiet.deadman is False

    opened = command_from_gamepad({}, {4: 1, 0: 1})
    assert opened.gripper == GRIPPER_OPEN
    closed = command_from_gamepad({}, {4: 1, 1: 1})
    assert closed.gripper == GRIPPER_CLOSE
    both = command_from_gamepad({}, {4: 1, 0: 1, 1: 1})
    assert both.gripper == GRIPPER_HOLD
    stopped = command_from_gamepad(
        {1: -32767},
        {4: 1, 6: 1},
    )
    assert stopped.stop is True
    assert stopped.deadman is False
    assert stopped.vx_mm_s == 0.0

    packed = JOYSTICK_EVENT.pack(10, -32767, JS_EVENT_AXIS | JS_EVENT_INIT, 1)
    event = decode_joystick_event(packed)
    assert event == (JS_EVENT_AXIS | JS_EVENT_INIT, 1, -32767)
    axes = {}
    buttons = {}
    apply_joystick_event(axes, buttons, event[0], event[1], event[2])
    apply_joystick_event(axes, buttons, JS_EVENT_BUTTON, 4, 1)
    command = command_from_gamepad(axes, buttons)
    assert command.deadman is True
    assert command.vx_mm_s == 40.0


def test_hand_motion_and_pinch_hysteresis():
    mapper = HandMapper(travel_mm=150.0, close_pinch=0.05, open_pinch=0.09)
    clutch = mapper.update(HandSample(0.5, 0.5, 0.0, 0.2), 0.0)
    assert clutch.deadman is True
    assert clutch.vx_mm_s == 0.0
    assert clutch.gripper == GRIPPER_HOLD

    right = mapper.update(HandSample(0.7, 0.5, 0.0, 0.2), 0.5)
    assert right.track_position is True
    assert abs(right.offset_mm[1] - 30.0) < 1.0e-9
    assert right.offset_mm[0] == 0.0
    assert right.offset_mm[2] == 0.0
    held = mapper.update(HandSample(0.7, 0.5, 0.0, 0.2), 0.7)
    assert abs(held.offset_mm[1] - 30.0) < 1.0e-9

    fresh = HandMapper(travel_mm=150.0)
    fresh.update(HandSample(0.5, 0.5, 0.0, 0.2), 0.0)
    up = fresh.update(HandSample(0.5, 0.3, 0.0, 0.2), 1.0)
    assert abs(up.offset_mm[2] - 30.0) < 1.0e-9

    depth = HandMapper(travel_mm=150.0)
    depth.update(HandSample(0.5, 0.5, -0.1, 0.2), 0.0)
    closer = depth.update(HandSample(0.5, 0.5, -0.3, 0.2), 1.0)
    assert abs(closer.offset_mm[0] - 30.0) < 1.0e-6

    held_open = depth.update(None, 1.05)
    assert held_open.deadman is True
    assert held_open.offset_mm[0] == closer.offset_mm[0]
    lost = depth.update(None, 1.2)
    assert lost.deadman is False
    assert lost.vx_mm_s == 0.0

    pinch = HandMapper(travel_mm=150.0, close_pinch=0.05, open_pinch=0.09)
    pinch.update(HandSample(0.5, 0.5, 0.0, 0.2), 0.0)
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.2), 0.1).gripper == GRIPPER_OPEN
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.07), 0.2).gripper == GRIPPER_OPEN
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.04), 0.3).gripper == GRIPPER_CLOSE
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.07), 0.4).gripper == GRIPPER_CLOSE
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.10), 0.5).gripper == GRIPPER_OPEN
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.07), 0.6).gripper == GRIPPER_OPEN
    assert pinch.update(HandSample(0.5, 0.5, 0.0, 0.04), 0.7).gripper == GRIPPER_CLOSE


def test_full_image_travel_is_capped_and_span_means_depth():
    mapper = HandMapper(travel_mm=150.0)
    mapper.update(HandSample(0.0, 0.5, 0.0, 0.2), 0.0)
    command = mapper.update(HandSample(3.0, 0.5, 0.0, 0.2), 1.0)
    assert command.offset_mm[1] == 150.0

    far = sample_from_landmarks(_landmarks(span=0.1, palm_x=0.4, palm_y=0.6))
    near = sample_from_landmarks(_landmarks(span=0.3, palm_x=0.4, palm_y=0.6))
    assert near.z < far.z
    assert math.isclose(far.x, 0.4)
    tracker = HandMapper(travel_mm=150.0)
    tracker.update(far, 0.0)
    moved = tracker.update(near, 1.0)
    assert moved.offset_mm[0] > 0.0
    fist = _landmarks()
    fist[0] = _Point(0.5, 0.8, 0.0)
    for joint in (6, 10, 14, 18):
        fist[joint] = _Point(0.5, 0.5, 0.0)
    for tip in (8, 12, 16, 20):
        fist[tip] = _Point(0.5, 0.7, 0.0)
    assert sample_from_landmarks(fist).pinch < 1.0
    pinch = _landmarks()
    pinch[0] = _Point(0.5, 0.8, 0.0)
    for joint in (6, 10, 14, 18):
        pinch[joint] = _Point(0.5, 0.5, 0.0)
    for tip in (12, 16, 20):
        pinch[tip] = _Point(0.5, 0.7, 0.0)
    pinch[8] = _Point(0.5, 0.2, 0.0)
    assert sample_from_landmarks(pinch).pinch > 1.4


def test_jog_outside_the_box_is_rejected_before_kinematics():
    robot = _JogRobot()
    response = _jog(_jog_node(), robot, 10.0, 0.0, 120.0, execute=False)
    assert response.success is False
    assert "X" in response.message
    assert "solve" not in robot.calls


def test_jog_without_a_solution_or_inside_a_joint_limit_is_rejected():
    node = _jog_node()
    missing = _jog(node, _JogRobot(reject=True), 190.0, 0.0, 120.0)
    assert missing.success is False
    assert "No joint solution" in missing.message

    limited = _JogRobot(solution=[170.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    response = _jog(node, limited, 190.0, 0.0, 120.0)
    assert response.success is False
    assert "outside" in response.message
    assert limited.sent == []


def test_jog_shortens_a_large_step_and_then_streams_without_rereading():
    node = _jog_node()
    robot = _JogRobot()
    response = _jog(node, robot, 220.0, 0.0, 120.0)
    assert response.success is True
    assert response.commanded_xyz[0] == 190.0
    assert robot.sent[0][0][0] == 10.0
    assert robot.calls.count("solve") == 3
    coords_before = robot.calls.count("get_coords")

    follow = _jog(node, robot, 200.0, 0.0, 120.0)
    assert follow.success is True
    assert follow.commanded_xyz[0] == 200.0
    assert robot.calls.count("get_coords") == coords_before


def test_dry_run_does_not_send_and_closed_gates_do_not_solve():
    node = _jog_node()
    robot = _JogRobot()
    dry = _jog(node, robot, 185.0, 0.0, 120.0, execute=False)
    assert dry.success is True
    assert "DRY RUN" in dry.message
    assert robot.sent == []

    node.coord_motion_enabled = False
    blocked = _jog(node, robot, 185.0, 0.0, 120.0, execute=True)
    assert blocked.success is False
    assert "coord_motion_enabled" in blocked.message
    assert robot.calls.count("solve") == 1


def test_shortening_stops_at_the_coordinate_box():
    node = _jog_node()
    robot = _JogRobot(solution=[0.0, 0.0, 40.0, 0.0, 0.0, 0.0])
    robot.coords[2] = 10.0
    response = _jog(node, robot, 180.0, 0.0, 100.0)
    assert response.success is False
    assert "Z" in response.message
    assert robot.sent == []


def test_tilted_wrist_stays_latched_for_teleop():
    node = _jog_node()
    robot = _JogRobot()
    robot.coords[4] = 90.0
    response = _jog(node, robot, 185.0, 0.0, 120.0, execute=False)
    assert response.success is True
    assert "solve" in robot.calls


def test_teleop_cannot_start_while_feedback_owns_the_serial_port():
    class _Process:
        def __init__(self):
            self.pid = 7
            self.returncode = None
            self.stdout = None

        def poll(self):
            return self.returncode

    process = _Process()

    def popen(_command):
        return process

    supervisor = ModeSupervisor(popen=popen)
    assert supervisor.start("feedback")[0] is True
    ok, message = supervisor.start("teleop", confirmed=True)
    assert ok is False
    assert "serial" in message


def _joint_pose(**changes):
    """One clutch pose. Unnamed fields stay at the neutral hand."""
    values = {
        "x": 0.5,
        "y": 0.5,
        "z": -0.2,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "pinch": 1.5,
    }
    values.update(changes)
    return JointHandPose(**values)


def test_each_hand_direction_moves_one_joint():
    mapper = JointHandMapper()
    mapper.update(_joint_pose(), 0.0)

    right = mapper.update(_joint_pose(x=1.0), 0.2)
    assert abs(right.offset_degrees[0] - 30.0) < 1.0e-6
    assert right.offset_degrees[1:] == (0.0, 0.0, 0.0, 0.0, 0.0)

    fresh = JointHandMapper()
    fresh.update(_joint_pose(), 0.0)
    up = fresh.update(_joint_pose(y=0.3), 0.2)
    assert abs(up.offset_degrees[1] - 12.0) < 1.0e-6
    assert up.offset_degrees[0] == 0.0

    depth = JointHandMapper()
    depth.update(_joint_pose(), 0.0)
    closer = depth.update(_joint_pose(z=-0.45), 0.2)
    assert abs(closer.offset_degrees[2] - 60.0) < 1.0e-6
    assert closer.offset_degrees[3] == 0.0

    roll = JointHandMapper()
    roll.update(_joint_pose(), 0.0)
    twisted = roll.update(_joint_pose(roll=math.radians(20.0)), 0.2)
    assert abs(twisted.offset_degrees[3] - 20.0) < 1.0e-6
    assert twisted.offset_degrees[4] == 0.0

    pitch = JointHandMapper()
    pitch.update(_joint_pose(), 0.0)
    tilted = pitch.update(_joint_pose(pitch=-0.1), 0.2)
    assert abs(tilted.offset_degrees[4] - (-40.0)) < 1.0e-6
    assert tilted.offset_degrees[5] == 0.0

    yaw = JointHandMapper()
    yaw.update(_joint_pose(), 0.0)
    turned = yaw.update(_joint_pose(yaw=math.radians(-15.0)), 0.2)
    assert abs(turned.offset_degrees[5] - (-15.0)) < 1.0e-6
    assert turned.offset_degrees[2] == 0.0


def test_joint_offsets_clamp_at_sixty_degrees():
    mapper = JointHandMapper()
    mapper.update(_joint_pose(x=0.0), 0.0)
    command = mapper.update(_joint_pose(x=3.0), 0.2)
    assert command.offset_degrees[0] == 60.0


def test_joint_step_stays_within_ten_degrees():
    tool = JointIntegrator(max_deg_s=1000.0, max_step_deg=10.0, timeout_s=1.0)
    live = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tool.tick(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        True,
        GRIPPER_HOLD,
        now=1.0,
        command_age=0.0,
        live_degrees=live,
    )
    stepped = tool.tick(
        (80.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        True,
        GRIPPER_HOLD,
        now=1.05,
        command_age=0.0,
        live_degrees=live,
    )
    assert stepped["degrees"][0] == 10.0
    assert stepped["degrees"][1:] == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_hanging_arm_is_neutral():
    targets = arm_joint_targets((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0))
    assert targets == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_each_arm_motion_moves_one_joint():
    swing = arm_joint_targets((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0))
    assert abs(swing[0] - 45.0) < 1.0e-6
    assert swing[1] == 0.0
    assert swing[2] == 0.0

    lift = arm_joint_targets((0.0, 0.0, 0.0), (0.0, 1.0, -1.0), (0.0, 2.0, -2.0))
    assert lift[0] == 0.0
    assert abs(lift[1] - 45.0) < 1.0e-6
    assert lift[2] == 0.0

    bend = arm_joint_targets((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 1.0, -1.0))
    assert bend[0] == 0.0
    assert bend[1] == 0.0
    assert abs(bend[2] - 90.0) < 1.0e-6

    hanging = ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0))
    roll = arm_joint_targets(
        *hanging,
        JointHandPose(0.5, 0.5, -0.2, math.radians(20.0), 0.0, 0.0, 1.5),
    )
    assert abs(roll[3] - 20.0) < 1.0e-6
    assert roll[4] == 0.0
    assert roll[0] == 0.0

    pitch = arm_joint_targets(
        *hanging,
        JointHandPose(0.5, 0.5, -0.2, 0.0, -0.1, 0.0, 1.5),
    )
    assert abs(pitch[4] - (-40.0)) < 1.0e-6
    assert pitch[5] == 0.0
    assert pitch[2] == 0.0

    yaw = arm_joint_targets(
        *hanging,
        JointHandPose(0.5, 0.5, -0.2, 0.0, 0.0, math.radians(-15.0), 1.5),
    )
    assert abs(yaw[5] - (-15.0)) < 1.0e-6
    assert yaw[3] == 0.0


def test_arm_targets_clamp():
    raised = arm_joint_targets((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, -2.0, 0.0))
    assert raised[0] == 0.0
    assert raised[1] == 90.0
    folded = arm_joint_targets((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0))
    assert folded[2] == 120.0
    sideways = arm_joint_targets((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    assert sideways[0] == 90.0
    assert sideways[1] == 0.0


def test_absolute_target_steps_at_most_ten_degrees():
    tool = JointIntegrator(max_deg_s=1000.0, max_step_deg=10.0, timeout_s=1.0)
    live = [20.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    tool.tick(
        (20.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        True,
        GRIPPER_HOLD,
        now=1.0,
        command_age=0.0,
        live_degrees=live,
        absolute=True,
    )
    stepped = tool.tick(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        True,
        GRIPPER_HOLD,
        now=1.05,
        command_age=0.0,
        live_degrees=live,
        absolute=True,
    )
    assert stepped["degrees"][0] == 10.0
    assert stepped["degrees"][1:] == [0.0, 0.0, 0.0, 0.0, 0.0]


def test_slider_counts_are_joint_degrees():
    neutral = slider_targets((168, 140, 150, 150, 155, 180))
    assert neutral == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    lows = slider_targets((0, 0, 0, 0, 0, 0))
    assert lows[0] == -168.0
    assert lows[5] == -180.0
    highs = slider_targets((336, 280, 300, 300, 315, 360))
    assert highs[0] == 168.0
    assert highs[4] == 160.0
    assert highs[5] == 180.0
    clamped = slider_targets((999, -5, 0, 0, 0, 0))
    assert clamped[0] == 168.0
    assert clamped[1] == -140.0


def test_xbox_stick_moves_one_joint_at_a_time():
    rates, deadman, stop = joint_rates_from_gamepad(
        {0: 32767},
        {4: 1},
        max_deg_s=20.0,
    )
    assert deadman is True
    assert stop is False
    assert rates[0] == 20.0
    assert rates[1:] == (0.0, 0.0, 0.0, 0.0, 0.0)

    up, _deadman, _stop = joint_rates_from_gamepad(
        {1: -32767},
        {4: 1},
        max_deg_s=20.0,
    )
    assert up[1] == 20.0
    assert up[0] == 0.0

    elbow, _deadman, _stop = joint_rates_from_gamepad(
        {3: 32767},
        {4: 1},
        max_deg_s=20.0,
    )
    assert elbow[2] == 20.0
    assert elbow[3] == 0.0

    wrist, _deadman, _stop = joint_rates_from_gamepad(
        {7: -32767},
        {4: 1},
        max_deg_s=20.0,
    )
    assert wrist[5] == 20.0
    assert wrist[4] == 0.0

    idle, deadman, _stop = joint_rates_from_gamepad({0: 32767}, {4: 0})
    assert deadman is False
    assert idle == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_xbox_rate_stops_at_the_joint_limit():
    targets = advance_joint_targets(
        (160.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (20.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        1.0,
    )
    assert targets[0] == 168.0
    assert targets[1:] == (0.0, 0.0, 0.0, 0.0, 0.0)


def test_teleop_hold_expires_when_the_page_stops():
    hold = TeleopHold(timeout_s=0.3)
    assert hold.active(1.0) is False
    hold.hold((0, 0, 0, 0, 200, 0), 1.0)
    assert hold.targets[4] == 160.0
    assert hold.active(1.2) is True
    assert hold.active(1.4) is False
    hold.hold((10, 0, 0, 0, 0, 0), 2.0)
    hold.release()
    assert hold.active(2.0) is False


def test_jog_moves_only_the_selected_joint():
    target = jog_target((0, 10, 20, 30, 40, 50), 0, 1, lead_deg=8)
    assert target[0] == 8
    assert target[1:] == (10, 20, 30, 40, 50)
    back = jog_target((0, 0, 0, 0, 0, 0), 3, -1, lead_deg=8)
    assert back[3] == -8
    assert back[0] == 0


def test_episode_recorder_keeps_samples_until_save():
    recorder = EpisodeRecorder()
    recorder.add(1.0, (1, 2, 3, 4, 5, 6), "hold")
    assert recorder.samples == []
    recorder.start(5.0)
    recorder.add(5.2, (1, 2, 3, 4, 5, 6), "close")
    assert recorder.recording is True
    assert recorder.samples[0]["t"] == 0.2
    assert recorder.samples[0]["gripper"] == "close"
    saved = recorder.finish()
    assert len(saved) == 1
    assert recorder.recording is False


def test_one_euro_smooths_jitter_at_rest():
    """A still hand with tracking noise barely moves the output."""
    import random
    from mycobot_hardware.teleop_math import OneEuroFilter

    rng = random.Random(1)
    f = OneEuroFilter(min_cutoff=1.0, beta=8.0)
    raw, out = [], []
    for i in range(60):
        value = 0.5 + rng.uniform(-0.01, 0.01)
        raw.append(value)
        out.append(f(value, i / 30.0))
    spread = max(out[20:]) - min(out[20:])
    assert spread < (max(raw) - min(raw)) * 0.5


def test_one_euro_follows_fast_motion():
    """A fast sweep is tracked closely, not dragged behind."""
    from mycobot_hardware.teleop_math import OneEuroFilter

    f = OneEuroFilter(min_cutoff=1.0, beta=8.0)
    value = 0.0
    for i in range(30):
        value = f(i * 0.02, i / 30.0)
    assert abs(value - 29 * 0.02) < 0.05


def test_hand_mapper_deadband_holds_small_noise():
    """Offsets smaller than the deadband keep the previous target."""
    from mycobot_hardware.teleop_math import HandMapper, HandSample

    mapper = HandMapper(travel_mm=150.0, deadband_mm=2.0)
    mapper.update(HandSample(0.5, 0.5, -0.2, 1.5), 0.0)
    command = mapper.update(HandSample(0.505, 0.5, -0.2, 1.5), 0.03)
    assert command.offset_mm == (0.0, 0.0, 0.0)
    command = mapper.update(HandSample(0.6, 0.5, -0.2, 1.5), 0.06)
    assert abs(command.offset_mm[1] - 15.0) < 1e-6


def test_hand_mapper_smoother_resets_when_hand_lost():
    """Losing the hand clears the filter so a new grab starts fresh."""
    from mycobot_hardware.teleop_math import (
        HandMapper,
        HandSample,
        HandSmoother,
    )

    mapper = HandMapper(smoother=HandSmoother())
    mapper.update(HandSample(0.2, 0.2, -0.2, 1.5), 0.0)
    mapper.update(None, 1.0)
    mapper.update(HandSample(0.8, 0.8, -0.2, 1.5), 2.0)
    assert abs(mapper.reference.x - 0.8) < 1e-9

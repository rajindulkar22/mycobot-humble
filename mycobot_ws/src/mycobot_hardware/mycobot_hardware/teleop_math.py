"""Shared Cartesian teleop maths for the joystick and the hand tracker.

Both inputs publish a velocity. The integrator turns that velocity into a
tool position inside a box. The hand mapper turns a landmark sample into
the same velocity, using the pose where the hand appeared as the zero.
"""

import math
import struct


GRIPPER_HOLD = 0
GRIPPER_OPEN = 1
GRIPPER_CLOSE = 2

JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JOYSTICK_EVENT = struct.Struct("IhBB")

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


class Command:
    """One teleop sample, independent of the ROS message type."""

    def __init__(
        self,
        vx_mm_s,
        vy_mm_s,
        vz_mm_s,
        deadman,
        gripper,
        stop=False,
        track_position=False,
        offset_mm=(0.0, 0.0, 0.0),
    ):
        """Store a velocity, the deadman, and an optional stop edge."""
        self.vx_mm_s = float(vx_mm_s)
        self.vy_mm_s = float(vy_mm_s)
        self.vz_mm_s = float(vz_mm_s)
        self.deadman = bool(deadman)
        self.gripper = int(gripper)
        self.stop = bool(stop)
        self.track_position = bool(track_position)
        self.offset_mm = tuple(float(value) for value in offset_mm)


class HandSample:
    """One palm observation in normalized image coordinates."""

    def __init__(self, x, y, z, pinch):
        """Store the palm position and the thumb-index pinch distance.

        ``x`` grows to the right and ``y`` grows downward. ``z`` grows as
        the hand moves away from the camera. ``pinch`` is how extended the
        straightest of the four fingers is. A fist is at or below 1.
        """
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.pinch = float(pinch)


class OneEuroFilter:
    """Smooth a noisy signal: heavy at rest, light when it moves fast.

    Casiez et al., CHI 2012. ``min_cutoff`` (Hz) sets the smoothing when
    the hand is still; ``beta`` lowers the lag when it moves quickly.
    """

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        """Start empty. The first sample passes through unchanged."""
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self):
        """Forget the history."""
        self._value = None
        self._speed = 0.0
        self._time = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, value, now):
        """Return the filtered value for a sample taken at ``now``."""
        value = float(value)
        now = float(now)
        if self._value is None or self._time is None or now <= self._time:
            self._value = value
            self._time = now
            return value
        dt = now - self._time
        self._time = now
        speed = (value - self._value) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._speed = a_d * speed + (1.0 - a_d) * self._speed
        cutoff = self.min_cutoff + self.beta * abs(self._speed)
        a = self._alpha(cutoff, dt)
        self._value = a * value + (1.0 - a) * self._value
        return self._value


class HandSmoother:
    """Filter a palm sample. Depth (hand span) is noisier, so it gets more."""

    def __init__(self, min_cutoff=1.0, beta=8.0, depth_min_cutoff=0.5):
        """Use one filter per axis. The pinch score is left raw."""
        self._x = OneEuroFilter(min_cutoff, beta)
        self._y = OneEuroFilter(min_cutoff, beta)
        self._z = OneEuroFilter(depth_min_cutoff, beta)

    def reset(self):
        """Forget the history, e.g. when the hand leaves the frame."""
        self._x.reset()
        self._y.reset()
        self._z.reset()

    def __call__(self, sample, now):
        """Return a smoothed copy of ``sample``."""
        return HandSample(
            self._x(sample.x, now),
            self._y(sample.y, now),
            self._z(sample.z, now),
            sample.pinch,
        )


class WorkspaceBox:
    """Inclusive Cartesian limits for a teleop target, in millimetres."""

    def __init__(self, min_x, max_x, min_y, max_y, min_z, max_z):
        """Store the six faces of the box."""
        self.min_x = float(min_x)
        self.max_x = float(max_x)
        self.min_y = float(min_y)
        self.max_y = float(max_y)
        self.min_z = float(min_z)
        self.max_z = float(max_z)


def clamp_xyz(xyz, box):
    """Return a copy of ``xyz`` held inside ``box``."""
    return [
        min(max(float(xyz[0]), box.min_x), box.max_x),
        min(max(float(xyz[1]), box.min_y), box.max_y),
        min(max(float(xyz[2]), box.min_z), box.max_z),
    ]


def limit_speed(vx, vy, vz, max_speed_mm_s):
    """Scale a velocity so its magnitude stays within the cap."""
    values = []
    for value in (vx, vy, vz):
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = 0.0
        if not math.isfinite(number):
            number = 0.0
        values.append(number)
    speed = math.sqrt(sum(value * value for value in values))
    if speed <= max_speed_mm_s or speed == 0.0:
        return tuple(values)
    scale = max_speed_mm_s / speed
    return tuple(value * scale for value in values)


def gripper_edge(previous, requested):
    """Return 0 to open, 1 to close, or None when the gripper should stay."""
    if requested not in (GRIPPER_OPEN, GRIPPER_CLOSE):
        return None
    if requested == previous:
        return None
    if requested == GRIPPER_OPEN:
        return 0
    return 1


class ToolIntegrator:
    """Integrate a capped tool velocity and keep the target inside a box."""

    def __init__(self, box, max_speed_mm_s=40.0, timeout_s=0.2):
        """Start disengaged. The next deadman press latches the tool pose."""
        self.box = box
        self.max_speed_mm_s = float(max_speed_mm_s)
        self.timeout_s = float(timeout_s)
        self.xyz = None
        self.origin = None
        self.engaged = False
        self.requires_release = False
        self.last_tick = 0.0
        self.last_gripper = GRIPPER_HOLD

    def tick(
        self,
        vx,
        vy,
        vz,
        deadman,
        gripper,
        now,
        command_age,
        pose_xyz,
        track_position=False,
        offset_mm=(0.0, 0.0, 0.0),
    ):
        """Advance one control cycle.

        ``pose_xyz`` is the live tool position used when the deadman turns
        on. It is ignored while a session is already engaged. A stale
        command, or a gap longer than the timeout, stops the arm and
        requires the deadman to be released before another session.
        """
        if command_age > self.timeout_s:
            if self.engaged:
                return self._stop(True)
            self.requires_release = True
            return self._result("wait", reason="stale")

        if self.requires_release:
            if not deadman:
                self.requires_release = False
                self.last_gripper = GRIPPER_HOLD
            return self._result("wait", reason="release")

        if not deadman:
            self.last_gripper = GRIPPER_HOLD
            if self.engaged:
                return self._stop(False)
            return self._result("idle")

        if not self.engaged:
            if pose_xyz is None:
                return self._result("wait", reason="pose")
            self.xyz = clamp_xyz(pose_xyz, self.box)
            self.origin = list(self.xyz)
            self.engaged = True
            self.last_tick = float(now)
            edge = gripper_edge(self.last_gripper, gripper)
            self.last_gripper = gripper
            return self._result("move", edge)

        dt = float(now) - self.last_tick
        if dt < 0.0:
            dt = 0.0
        if dt > self.timeout_s:
            return self._stop(True)
        self.last_tick = float(now)
        if track_position and self.origin is not None:
            offset = tuple(float(value) for value in offset_mm)
            goal = clamp_xyz(
                [
                    self.origin[0] + offset[0],
                    self.origin[1] + offset[1],
                    self.origin[2] + offset[2],
                ],
                self.box,
            )
            self.xyz = self._move_toward(goal, dt)
        else:
            speed = limit_speed(vx, vy, vz, self.max_speed_mm_s)
            stepped = [
                self.xyz[0] + speed[0] * dt,
                self.xyz[1] + speed[1] * dt,
                self.xyz[2] + speed[2] * dt,
            ]
            self.xyz = clamp_xyz(stepped, self.box)
        edge = gripper_edge(self.last_gripper, gripper)
        self.last_gripper = gripper
        return self._result("move", edge)

    def _stop(self, require_release):
        """Drop the latched target. Optionally demand a deadman release."""
        self.engaged = False
        self.xyz = None
        self.origin = None
        self.last_gripper = GRIPPER_HOLD
        if require_release:
            self.requires_release = True
        return self._result("stop")

    def _move_toward(self, goal, dt):
        """Step toward ``goal`` without exceeding the speed cap."""
        delta = [goal[index] - self.xyz[index] for index in range(3)]
        distance = math.sqrt(sum(value * value for value in delta))
        if distance <= 1.0e-6:
            return list(goal)
        step = min(distance, self.max_speed_mm_s * dt)
        scale = step / distance
        return clamp_xyz(
            [
                self.xyz[index] + delta[index] * scale
                for index in range(3)
            ],
            self.box,
        )

    def _result(self, kind, gripper_edge_value=None, reason=""):
        """Build the decision the control node executes."""
        xyz = None if self.xyz is None else list(self.xyz)
        return {
            "kind": kind,
            "xyz": xyz,
            "gripper_edge": gripper_edge_value,
            "reason": reason,
        }


def _axis_unit(value, deadzone):
    """Map a joystick axis to -1..1, with the deadzone removed."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    unit = max(-1.0, min(1.0, number / 32767.0))
    if abs(unit) < deadzone:
        return 0.0
    sign = 1.0 if unit > 0.0 else -1.0
    return sign * (abs(unit) - deadzone) / (1.0 - deadzone)


def command_from_gamepad(
    axes,
    buttons,
    max_speed_mm_s=40.0,
    deadzone=0.15,
    axis_x=0,
    axis_y=1,
    axis_z=4,
    deadman_button=4,
    open_button=0,
    close_button=1,
    stop_button=6,
):
    """Map a gamepad snapshot to a base-frame velocity.

    Left stick up is +X and left stick right is +Y. Right stick up is +Z.
    The left bumper is the deadman. A opens the gripper, B closes it, and
    Back requests a stop.
    """
    vx = -_axis_unit(axes.get(axis_y, 0), deadzone) * max_speed_mm_s
    vy = _axis_unit(axes.get(axis_x, 0), deadzone) * max_speed_mm_s
    vz = -_axis_unit(axes.get(axis_z, 0), deadzone) * max_speed_mm_s
    deadman = int(buttons.get(deadman_button, 0)) != 0
    open_pressed = int(buttons.get(open_button, 0)) != 0
    close_pressed = int(buttons.get(close_button, 0)) != 0
    stop = int(buttons.get(stop_button, 0)) != 0
    if open_pressed and close_pressed:
        gripper = GRIPPER_HOLD
    elif open_pressed:
        gripper = GRIPPER_OPEN
    elif close_pressed:
        gripper = GRIPPER_CLOSE
    else:
        gripper = GRIPPER_HOLD
    if stop:
        deadman = False
        vx = 0.0
        vy = 0.0
        vz = 0.0
    return Command(vx, vy, vz, deadman, gripper, stop)


def _trigger_unit(value, deadzone):
    """Map a trigger to 0..1. Rest may be 0 or -32767."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number):
        return 0.0
    if number < 0.0:
        unit = (number + 32767.0) / 65534.0
    else:
        unit = number / 32767.0
    if unit < deadzone:
        return 0.0
    return min(1.0, (unit - deadzone) / (1.0 - deadzone))


def joint_rates_from_gamepad(
    axes,
    buttons,
    max_deg_s=20.0,
    deadzone=0.15,
    axis_j1=0,
    axis_j2=1,
    axis_j3=3,
    axis_j4=4,
    axis_j5=6,
    axis_j6=7,
    deadman_button=4,
    stop_button=6,
):
    """Map an Xbox pad to six joint rates in degrees per second.

    Left stick moves joints 1 and 2. Right stick moves joints 3 and 4.
    The D-pad moves joints 5 and 6. The left bumper is the deadman.
    The gripper is not on the controller.
    """
    stop = int(buttons.get(stop_button, 0)) != 0
    deadman = int(buttons.get(deadman_button, 0)) != 0 and not stop
    if not deadman:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), False, stop
    speed = float(max_deg_s)
    rates = (
        _axis_unit(axes.get(axis_j1, 0), deadzone) * speed,
        -_axis_unit(axes.get(axis_j2, 0), deadzone) * speed,
        _axis_unit(axes.get(axis_j3, 0), deadzone) * speed,
        -_axis_unit(axes.get(axis_j4, 0), deadzone) * speed,
        _axis_unit(axes.get(axis_j5, 0), deadzone) * speed,
        -_axis_unit(axes.get(axis_j6, 0), deadzone) * speed,
    )
    return rates, True, False


def advance_joint_targets(targets, rates, dt, limits=None):
    """Step joint targets by a rate and hold them inside the driver limits."""
    if limits is None:
        limits = JOINT_LIMITS_DEGREES
    if dt < 0.0:
        dt = 0.0
    stepped = []
    for current, rate, bounds in zip(targets, rates, limits):
        low, high = bounds
        value = float(current) + float(rate) * float(dt)
        stepped.append(min(max(value, low), high))
    return tuple(stepped)


def decode_joystick_event(data):
    """Return ``(type, number, value)`` from one Linux joystick event."""
    if len(data) != JOYSTICK_EVENT.size:
        return None
    _time_ms, value, event_type, number = JOYSTICK_EVENT.unpack(data)
    return event_type, number, value


def apply_joystick_event(axes, buttons, event_type, number, value):
    """Update axis and button maps. Init events count as the current state."""
    kind = event_type & ~JS_EVENT_INIT
    if kind == JS_EVENT_AXIS:
        axes[number] = value
    elif kind == JS_EVENT_BUTTON:
        buttons[number] = 1 if value else 0


# Index, middle, ring, and little finger: middle joint, then tip.
_FINGERS = (
    (INDEX_PIP, INDEX_TIP),
    (MIDDLE_PIP, MIDDLE_TIP),
    (RING_PIP, RING_TIP),
    (PINKY_PIP, PINKY_TIP),
)


def _curl_ratio(wrist, joint, tip):
    """Return how far the fingertip is beyond its middle joint.

    A straight finger is well above 1. A curled finger folds the tip back
    toward the wrist, so the ratio falls to 1 or below.
    """
    base = math.hypot(joint.x - wrist.x, joint.y - wrist.y)
    if base < 1.0e-4:
        return 1.0
    return math.hypot(tip.x - wrist.x, tip.y - wrist.y) / base


def fist_openness(landmarks):
    """Return the most extended of the four fingers.

    A thumb-index pinch leaves the other fingers straight, so this stays
    high. It drops only when every finger has curled in.
    """
    wrist = landmarks[WRIST]
    return max(
        _curl_ratio(wrist, landmarks[joint], landmarks[tip])
        for joint, tip in _FINGERS
    )


def sample_from_landmarks(landmarks):
    """Build a hand sample from 21 MediaPipe landmarks.

    MediaPipe's landmark z is relative to the hand, so it does not say how
    far the whole hand is from the camera. The wrist-to-middle span does:
    a larger span means a closer hand, and that span is stored as a smaller
    ``z`` so the mapper's closer-is-positive-X rule stays uniform.
    """
    palm_x = (
        landmarks[WRIST].x
        + landmarks[INDEX_MCP].x
        + landmarks[PINKY_MCP].x
    ) / 3.0
    palm_y = (
        landmarks[WRIST].y
        + landmarks[INDEX_MCP].y
        + landmarks[PINKY_MCP].y
    ) / 3.0
    span = math.hypot(
        landmarks[MIDDLE_MCP].x - landmarks[WRIST].x,
        landmarks[MIDDLE_MCP].y - landmarks[WRIST].y,
    )
    pinch = fist_openness(landmarks)
    return HandSample(palm_x, palm_y, -span, pinch)


class HandMapper:
    """Turn hand motion relative to a clutch pose into a tool velocity."""

    def __init__(
        self,
        travel_mm=150.0,
        close_pinch=1.05,
        open_pinch=1.20,
        lost_grace_s=0.15,
        smoother=None,
        deadband_mm=2.0,
    ):
        """Set the full-image travel and the pinch hysteresis band.

        ``smoother`` filters each palm sample (None turns it off).
        ``deadband_mm`` holds the target until the offset moves this far,
        so the arm does not chase the last bit of tracking noise.
        """
        self.travel_mm = float(travel_mm)
        self.smoother = smoother
        self.deadband_mm = float(deadband_mm)
        self.close_pinch = float(close_pinch)
        self.open_pinch = float(open_pinch)
        self.lost_grace_s = float(lost_grace_s)
        self.reference = None
        self.previous_offset = (0.0, 0.0, 0.0)
        self.previous_time = None
        self.closed = False
        self.seen_pinch = False
        self._last_gripper = GRIPPER_HOLD

    def update(self, sample, now):
        """Return a command. ``sample`` is None when the hand leaves the frame."""
        if sample is None:
            if self._within_grace(now):
                return self._tracked(self._last_gripper)
            self.reference = None
            self.previous_offset = (0.0, 0.0, 0.0)
            self.previous_time = None
            self.closed = False
            self.seen_pinch = False
            self._last_gripper = GRIPPER_HOLD
            if self.smoother is not None:
                self.smoother.reset()
            return Command(0.0, 0.0, 0.0, False, GRIPPER_HOLD)

        if self.smoother is not None:
            sample = self.smoother(sample, now)

        if self.reference is None:
            self.reference = sample
            self.previous_offset = (0.0, 0.0, 0.0)
            self.previous_time = float(now)
            self._last_gripper = GRIPPER_HOLD
            return self._tracked(GRIPPER_HOLD)

        offset = self._offset(sample)
        moved = math.sqrt(sum(
            (offset[i] - self.previous_offset[i]) ** 2 for i in range(3)
        ))
        if moved >= self.deadband_mm:
            self.previous_offset = offset
        self.previous_time = float(now)
        self._last_gripper = self._pinch(sample.pinch)
        return self._tracked(self._last_gripper)

    def _within_grace(self, now):
        """Keep the clutch through one missed camera frame."""
        if self.reference is None or self.previous_time is None:
            return False
        return float(now) - self.previous_time < self.lost_grace_s

    def _tracked(self, gripper):
        """Command the palm offset directly so the arm can catch up."""
        return Command(
            0.0,
            0.0,
            0.0,
            True,
            gripper,
            track_position=True,
            offset_mm=self.previous_offset,
        )

    def _offset(self, sample):
        """Map a palm displacement to millimetres, clamped to one image width."""
        reference = self.reference
        dx = -(sample.z - reference.z) * self.travel_mm
        dy = (sample.x - reference.x) * self.travel_mm
        dz = -(sample.y - reference.y) * self.travel_mm
        limit = self.travel_mm
        return tuple(
            max(-limit, min(limit, value))
            for value in (dx, dy, dz)
        )

    def _pinch(self, distance):
        """Close for a fist and open again when the hand is clearly open.

        A score at or below the close threshold curls all four fingers.
        A score at or above the open threshold is an open palm, and that
        opens the gripper even if no fist has been seen yet. Scores in
        between keep the last command.
        """
        if distance >= self.open_pinch:
            self.closed = False
            self.seen_pinch = True
            return GRIPPER_OPEN
        if distance <= self.close_pinch:
            self.closed = True
            self.seen_pinch = True
            return GRIPPER_CLOSE
        if self.closed:
            return GRIPPER_CLOSE
        if self.seen_pinch:
            return GRIPPER_OPEN
        return GRIPPER_HOLD


JOINT_LIMITS_DEGREES = (
    (-168.0, 168.0),
    (-140.0, 140.0),
    (-150.0, 150.0),
    (-150.0, 150.0),
    (-155.0, 160.0),
    (-180.0, 180.0),
)
_JOINT_TRAVEL_DEG = 60.0
_DEPTH_TO_DEG = 240.0
_PITCH_TO_DEG = 400.0


def slider_targets(positions):
    """Turn six slider counts into joint angles inside the driver limits.

    Count 0 is the low limit. One count is one degree.
    """
    targets = []
    for position, limits in zip(positions, JOINT_LIMITS_DEGREES):
        low, high = limits
        span = int(round(high - low))
        count = int(round(position))
        if count < 0:
            count = 0
        if count > span:
            count = span
        targets.append(low + count)
    return tuple(targets)


class SliderCommand:
    """Joint targets chosen on the sliders, with the hand's gripper command."""

    def __init__(self, deadman, gripper, target_degrees):
        """Store the deadman and the six slider targets."""
        self.deadman = bool(deadman)
        self.gripper = int(gripper)
        self.absolute = True
        self.sliders = True
        self.offset_degrees = tuple(float(value) for value in target_degrees)


class JointHandPose:
    """Palm position plus the roll, pitch, and yaw of one hand."""

    def __init__(self, x, y, z, roll, pitch, yaw, pinch):
        """Store the clutch fields. Angles are in radians except pitch.

        ``pitch`` is the MediaPipe depth of the middle fingertip relative
        to the wrist. A smaller value means the fingertips are closer to
        the camera.
        """
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.roll = float(roll)
        self.pitch = float(pitch)
        self.yaw = float(yaw)
        self.pinch = float(pinch)


class JointCommand:
    """Six joint offsets and the gripper command for one hand sample."""

    def __init__(self, deadman, gripper, offset_degrees):
        """Store the deadman and six degree offsets from the clutch."""
        self.deadman = bool(deadman)
        self.gripper = int(gripper)
        self.offset_degrees = tuple(float(value) for value in offset_degrees)


def _clamp_deg(value, limit=_JOINT_TRAVEL_DEG):
    """Hold one joint offset inside ±``limit`` degrees."""
    return max(-limit, min(limit, float(value)))


def _wrap_deg(radians):
    """Convert an angle delta to degrees in (-180, 180]."""
    degrees = math.degrees(float(radians))
    return (degrees + 180.0) % 360.0 - 180.0


def joint_pose_from_landmarks(landmarks):
    """Read the palm and the three palm angles from 21 landmarks."""
    sample = sample_from_landmarks(landmarks)
    wrist = landmarks[WRIST]
    index = landmarks[INDEX_MCP]
    pinky = landmarks[PINKY_MCP]
    middle = landmarks[MIDDLE_MCP]
    roll = math.atan2(pinky.y - index.y, pinky.x - index.x)
    yaw = math.atan2(middle.y - wrist.y, middle.x - wrist.x)
    pitch = landmarks[MIDDLE_TIP].z - wrist.z
    return JointHandPose(
        sample.x,
        sample.y,
        sample.z,
        roll,
        pitch,
        yaw,
        sample.pinch,
    )


class JointHandMapper:
    """Turn one hand pose into six joint offsets and the fist gripper."""

    def __init__(self, close_pinch=1.05, open_pinch=1.20, lost_grace_s=0.15):
        """Reuse the Cartesian clutch timing for the gripper and the deadman."""
        self._grip = HandMapper(
            close_pinch=close_pinch,
            open_pinch=open_pinch,
            lost_grace_s=lost_grace_s,
        )
        self.reference = None
        self.offsets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    def update(self, pose, now):
        """Return a joint command. ``pose`` is None when the hand is gone."""
        sample = None
        if pose is not None:
            sample = HandSample(pose.x, pose.y, pose.z, pose.pinch)
        grip = self._grip.update(sample, now)
        if pose is None:
            if grip.deadman:
                return JointCommand(True, grip.gripper, self.offsets)
            self.reference = None
            self.offsets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return JointCommand(False, GRIPPER_HOLD, self.offsets)
        if self.reference is None:
            self.reference = pose
            self.offsets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return JointCommand(True, GRIPPER_HOLD, self.offsets)
        self.offsets = self._offsets(pose)
        return JointCommand(True, grip.gripper, self.offsets)

    def _offsets(self, pose):
        """Map one clutch-relative pose onto joints 1 through 6."""
        reference = self.reference
        return (
            _clamp_deg((pose.x - reference.x) * _JOINT_TRAVEL_DEG),
            _clamp_deg(-(pose.y - reference.y) * _JOINT_TRAVEL_DEG),
            _clamp_deg(-(pose.z - reference.z) * _DEPTH_TO_DEG),
            _clamp_deg(_wrap_deg(pose.roll - reference.roll)),
            _clamp_deg((pose.pitch - reference.pitch) * _PITCH_TO_DEG),
            _clamp_deg(_wrap_deg(pose.yaw - reference.yaw)),
        )


class JointIntegrator:
    """Step latched joint angles toward a hand offset, one safe step at a time."""

    def __init__(self, max_deg_s=20.0, max_step_deg=10.0, timeout_s=0.2):
        """Start disengaged. The next deadman press latches the live joints."""
        self.max_deg_s = float(max_deg_s)
        self.max_step_deg = float(max_step_deg)
        self.timeout_s = float(timeout_s)
        self.latch = None
        self.commanded = None
        self.engaged = False
        self.requires_release = False
        self.last_tick = 0.0
        self.last_gripper = GRIPPER_HOLD

    def tick(
        self,
        offsets,
        deadman,
        gripper,
        now,
        command_age,
        live_degrees,
        absolute=False,
    ):
        """Advance one cycle. ``live_degrees`` is used only when engaging.

        When ``absolute`` is true, ``offsets`` are the desired joint angles.
        """
        if command_age > self.timeout_s:
            if self.engaged:
                return self._stop(True)
            self.requires_release = True
            return self._result("wait", reason="stale")
        if self.requires_release:
            if not deadman:
                self.requires_release = False
                self.last_gripper = GRIPPER_HOLD
            return self._result("wait", reason="release")
        if not deadman:
            self.last_gripper = GRIPPER_HOLD
            if self.engaged:
                return self._stop(False)
            return self._result("idle")
        if not self.engaged:
            if live_degrees is None:
                return self._result("wait", reason="pose")
            self.latch = [float(value) for value in live_degrees]
            self.commanded = list(self.latch)
            self.engaged = True
            self.last_tick = float(now)
            edge = gripper_edge(self.last_gripper, gripper)
            self.last_gripper = gripper
            return self._result("move", edge)
        dt = float(now) - self.last_tick
        if dt < 0.0:
            dt = 0.0
        if dt > self.timeout_s:
            return self._stop(True)
        self.last_tick = float(now)
        self.commanded = self._step(self._goal(offsets, absolute), dt)
        edge = gripper_edge(self.last_gripper, gripper)
        self.last_gripper = gripper
        return self._result("move", edge)

    def _goal(self, offsets, absolute):
        """Build the six target angles and hold each joint in range.

        Absolute targets are used as they are. An offset is added to the
        latch captured when the deadman engaged.
        """
        goal = []
        pairs = zip(offsets, JOINT_LIMITS_DEGREES)
        for index, (offset, limits) in enumerate(pairs):
            low, high = limits
            base = 0.0 if absolute else self.latch[index]
            goal.append(min(max(base + float(offset), low), high))
        return goal

    def _step(self, goal, dt):
        """Move toward ``goal`` without exceeding the rate or the step cap."""
        allowance = min(self.max_step_deg, self.max_deg_s * dt)
        stepped = []
        for current, target in zip(self.commanded, goal):
            delta = target - current
            if delta > allowance:
                delta = allowance
            elif delta < -allowance:
                delta = -allowance
            stepped.append(current + delta)
        return stepped

    def _stop(self, require_release):
        """Drop the latched joints. Optionally demand a deadman release."""
        self.engaged = False
        self.latch = None
        self.commanded = None
        self.last_gripper = GRIPPER_HOLD
        if require_release:
            self.requires_release = True
        return self._result("stop")

    def _result(self, kind, gripper_edge_value=None, reason=""):
        """Build the decision the joint node executes."""
        degrees = None if self.commanded is None else list(self.commanded)
        return {
            "kind": kind,
            "degrees": degrees,
            "gripper_edge": gripper_edge_value,
            "reason": reason,
        }


class Point3:
    """One camera point. ``y`` grows downward and ``z`` grows with distance."""

    def __init__(self, x, y, z=0.0):
        """Store a normalized image point."""
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)


class ArmLimb:
    """Shoulder, elbow, and wrist of the arm being mirrored."""

    def __init__(self, shoulder, elbow, wrist):
        """Store the three arm points."""
        self.shoulder = _as_point(shoulder)
        self.elbow = _as_point(elbow)
        self.wrist = _as_point(wrist)


class ArmCommand:
    """Six absolute joint targets and the gripper command for one arm sample."""

    def __init__(self, deadman, gripper, target_degrees):
        """Store the deadman and the desired joint angles."""
        self.deadman = bool(deadman)
        self.gripper = int(gripper)
        self.absolute = True
        self.offset_degrees = tuple(float(value) for value in target_degrees)


def _as_point(point):
    """Accept a ``Point3`` or an ``(x, y, z)`` sequence."""
    if isinstance(point, Point3):
        return point
    return Point3(point[0], point[1], point[2] if len(point) > 2 else 0.0)


def _vec(start, end):
    """Return the vector from ``start`` to ``end``."""
    return (end.x - start.x, end.y - start.y, end.z - start.z)


def _length(vector):
    """Return the length of a 3-vector."""
    return math.sqrt(vector[0] ** 2 + vector[1] ** 2 + vector[2] ** 2)


def _clamp_limits(values):
    """Hold each joint target inside the driver limits."""
    clamped = []
    for value, limits in zip(values, JOINT_LIMITS_DEGREES):
        low, high = limits
        clamped.append(min(max(float(value), low), high))
    return tuple(clamped)


def clamp_joint_targets(values):
    """Return six joint targets held inside the driver limits."""
    if len(tuple(values)) != 6:
        raise ValueError("expected six joint targets")
    return _clamp_limits(values)


def jog_target(degrees, index, direction, lead_deg=8.0):
    """Aim one joint a short step ahead of where it is now."""
    joint = int(index)
    if joint < 0 or joint > 5:
        raise ValueError("joint index must be from 0 to 5")
    values = [float(value) for value in degrees]
    if len(values) != 6:
        raise ValueError("expected six joint targets")
    sign = 1.0 if float(direction) > 0.0 else -1.0
    values[joint] += sign * float(lead_deg)
    return clamp_joint_targets(values)


class EpisodeRecorder:
    """Collect timed joint samples for one demonstration."""

    def __init__(self):
        """Start with no episode."""
        self.samples = []
        self.started_at = None

    @property
    def recording(self):
        """Return true after start and before save or discard."""
        return self.started_at is not None

    def start(self, now):
        """Begin a new episode at ``now``."""
        self.samples = []
        self.started_at = float(now)

    def add(self, now, joints, gripper):
        """Append one sample. Does nothing when recording is off."""
        if self.started_at is None:
            return
        self.samples.append(
            {
                "t": round(float(now) - self.started_at, 3),
                "joints_deg": [round(float(value), 2) for value in joints],
                "gripper": str(gripper),
            }
        )

    def discard(self):
        """Drop the episode without saving it."""
        count = len(self.samples)
        self.samples = []
        self.started_at = None
        return count

    def finish(self):
        """Return the samples and clear the recorder."""
        samples = list(self.samples)
        self.discard()
        return samples


class TeleopHold:
    """Remember the latest slider targets until the browser stops refreshing."""

    def __init__(self, timeout_s=0.3):
        """Start released. ``timeout_s`` is how long a hold stays valid."""
        self.timeout_s = float(timeout_s)
        self.targets = None
        self.held_at = None

    def hold(self, targets, now):
        """Store a fresh six-joint target."""
        self.targets = clamp_joint_targets(targets)
        self.held_at = float(now)

    def release(self):
        """Drop the hold immediately."""
        self.held_at = None

    def active(self, now):
        """Return true while the last hold is still fresh."""
        if self.held_at is None or self.targets is None:
            return False
        return float(now) - self.held_at <= self.timeout_s


def _elbow_bend(upper, forearm):
    """Return how far the elbow is from straight, in degrees, at most 120."""
    upper_length = _length(upper)
    forearm_length = _length(forearm)
    if upper_length < 1.0e-6 or forearm_length < 1.0e-6:
        return 0.0
    dot = (
        upper[0] * forearm[0]
        + upper[1] * forearm[1]
        + upper[2] * forearm[2]
    ) / (upper_length * forearm_length)
    dot = max(-1.0, min(1.0, dot))
    bend = math.degrees(math.acos(dot))
    if bend < 0.05:
        return 0.0
    return min(120.0, bend)


def _wrist_targets(hand_pose):
    """Map palm roll, pitch, and yaw onto joints 4 through 6."""
    if hand_pose is None:
        return (0.0, 0.0, 0.0)
    return (
        _clamp_deg(_wrap_deg(hand_pose.roll)),
        _clamp_deg(hand_pose.pitch * _PITCH_TO_DEG),
        _clamp_deg(_wrap_deg(hand_pose.yaw)),
    )


def arm_joint_targets(shoulder, elbow, wrist, hand_pose=None):
    """Turn one arm into six joint targets.

    A hanging arm is neutral. Swinging the upper arm left or right moves
    joint 1, lifting it moves joint 2, and bending the elbow moves joint 3.
    ``hand_pose`` supplies joints 4 through 6.
    """
    upper = _vec(_as_point(shoulder), _as_point(elbow))
    forearm = _vec(_as_point(elbow), _as_point(wrist))
    lateral, down, depth = upper
    span = math.hypot(down, depth)
    if math.hypot(lateral, span) < 1.0e-6:
        joint_1 = 0.0
        joint_2 = 0.0
    else:
        joint_1 = _clamp_deg(math.degrees(math.atan2(lateral, span)), 90.0)
        forward = 0.0 if depth == 0.0 else -depth
        joint_2 = _clamp_deg(math.degrees(math.atan2(forward, down)), 90.0)
    wrist_targets = _wrist_targets(hand_pose)
    return _clamp_limits(
        (joint_1, joint_2, _elbow_bend(upper, forearm)) + wrist_targets
    )


class ArmMirror:
    """Turn a visible arm into absolute joint targets and the fist gripper."""

    def __init__(self, close_pinch=1.05, open_pinch=1.20, lost_grace_s=0.15):
        """Reuse the hand clutch for the gripper. The arm is the deadman."""
        self._grip = HandMapper(
            close_pinch=close_pinch,
            open_pinch=open_pinch,
            lost_grace_s=lost_grace_s,
        )
        self.lost_grace_s = float(lost_grace_s)
        self.reference = None
        self.targets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self._seen = None

    def update(self, limb, hand_pose, now):
        """Return an absolute command. ``limb`` is None when the arm is gone."""
        sample = None
        if hand_pose is not None:
            sample = HandSample(
                hand_pose.x,
                hand_pose.y,
                hand_pose.z,
                hand_pose.pinch,
            )
        grip = self._grip.update(sample, now)
        if limb is None:
            if (
                self._seen is not None
                and float(now) - self._seen <= self.lost_grace_s
            ):
                return ArmCommand(True, grip.gripper, self.targets)
            self.targets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            return ArmCommand(False, GRIPPER_HOLD, self.targets)
        self._seen = float(now)
        body = arm_joint_targets(limb.shoulder, limb.elbow, limb.wrist)
        if hand_pose is None:
            wrist = self.targets[3:]
        else:
            wrist = _wrist_targets(hand_pose)
        self.targets = body[:3] + wrist
        return ArmCommand(True, grip.gripper, self.targets)

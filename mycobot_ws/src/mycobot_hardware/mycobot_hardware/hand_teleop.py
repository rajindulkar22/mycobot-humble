#!/usr/bin/env python3
"""Publish /teleop/command from a webcam hand pose.

Run this on the laptop, not in the Jetson container. The laptop already
shares ROS_DOMAIN_ID 0 with the arm. Install the camera packages there:

    pip install mediapipe opencv-python
"""

import math
import threading
import time
import urllib.request
from pathlib import Path

import rclpy
from mycobot_hardware.teleop_math import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    INDEX_MCP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    WRIST,
    JOINT_LIMITS_DEGREES,
    ArmLimb,
    ArmMirror,
    HandMapper,
    HandSmoother,
    JointHandMapper,
    Point3,
    SliderCommand,
    joint_pose_from_landmarks,
    sample_from_landmarks,
    slider_targets,
)
from mycobot_interfaces.msg import JointTeleopCommand, TeleopCommand
from rclpy.node import Node
from sensor_msgs.msg import JointState


_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)
_POSE_JOINTS = {
    "right": (12, 14, 16),
    "left": (11, 13, 15),
}
_DETECT_LONG_SIDE = 320
_FINGER_LINKS = (
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)
_ARM_JOINTS = (
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
)
_HAND_CONNECTIONS = (
    (0, 1), (0, 5), (9, 13), (13, 17), (5, 9), (0, 17),
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)


def _cached_model(name, url):
    """Return one MediaPipe model file, downloading it on first use."""
    path = Path.home() / ".cache" / "mycobot" / name
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, path)
    except Exception as error:
        raise SystemExit(
            f"Could not download the MediaPipe model {name}. {error}"
        ) from error
    return path


def _hand_model():
    """Return the hand-landmarker file, downloading it on first use."""
    return _cached_model("hand_landmarker.task", _MODEL_URL)


def _pose_model():
    """Return the pose-landmarker file, downloading it on first use."""
    return _cached_model("pose_landmarker_lite.task", _POSE_URL)


def _limb_visible(landmark):
    """Return false when MediaPipe marks an arm joint as unseen."""
    visibility = getattr(landmark, "visibility", None)
    if visibility is None:
        return True
    return float(visibility) >= 0.5


class _HandDetector:
    """One-hand tracker for MediaPipe 1.x, which no longer has solutions."""

    def __init__(self):
        """Load the hand landmarker in video mode."""
        import mediapipe as mp

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(_hand_model())
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self._landmarker = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )
        self._image = mp.Image
        self._srgb = mp.ImageFormat.SRGB
        self._started = time.monotonic()
        self._last_ms = -1

    def sample(self, frame):
        """Return the palm sample and its 21 landmarks, or Nones."""
        import cv2
        import numpy as np

        height, width = frame.shape[:2]
        long_side = max(width, height)
        if long_side > _DETECT_LONG_SIDE:
            scale = _DETECT_LONG_SIDE / float(long_side)
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        stamp = int((time.monotonic() - self._started) * 1000)
        if stamp <= self._last_ms:
            stamp = self._last_ms + 1
        self._last_ms = stamp
        result = self._landmarker.detect_for_video(
            self._image(image_format=self._srgb, data=rgb),
            stamp,
        )
        if not result.hand_landmarks:
            return None, None
        landmarks = result.hand_landmarks[0]
        return sample_from_landmarks(landmarks), landmarks

    def close(self):
        """Release the landmarker."""
        self._landmarker.close()


class _PoseDetector:
    """Upper-body tracker for the shoulder, elbow, and wrist."""

    def __init__(self, side):
        """Load the lite pose landmarker in video mode."""
        import mediapipe as mp

        if side not in _POSE_JOINTS:
            raise ValueError("arm_side must be right or left")
        self._indexes = _POSE_JOINTS[side]
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(_pose_model())
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = (
            mp.tasks.vision.PoseLandmarker.create_from_options(options)
        )
        self._image = mp.Image
        self._srgb = mp.ImageFormat.SRGB
        self._started = time.monotonic()
        self._last_ms = -1

    def sample(self, frame):
        """Return the tracked arm, or None when it is not visible."""
        import cv2
        import numpy as np

        height, width = frame.shape[:2]
        long_side = max(width, height)
        if long_side > _DETECT_LONG_SIDE:
            scale = _DETECT_LONG_SIDE / float(long_side)
            frame = cv2.resize(
                frame,
                (max(1, int(width * scale)), max(1, int(height * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        stamp = int((time.monotonic() - self._started) * 1000)
        if stamp <= self._last_ms:
            stamp = self._last_ms + 1
        self._last_ms = stamp
        result = self._landmarker.detect_for_video(
            self._image(image_format=self._srgb, data=rgb),
            stamp,
        )
        if not result.pose_landmarks:
            return None
        landmarks = result.pose_landmarks[0]
        chosen = [landmarks[index] for index in self._indexes]
        if any(not _limb_visible(point) for point in chosen):
            return None
        return ArmLimb(
            Point3(chosen[0].x, chosen[0].y, chosen[0].z),
            Point3(chosen[1].x, chosen[1].y, chosen[1].z),
            Point3(chosen[2].x, chosen[2].y, chosen[2].z),
        )

    def close(self):
        """Release the landmarker."""
        self._landmarker.close()


class HandTeleop(Node):
    """Track one hand and publish the shared Cartesian command."""

    def __init__(self):
        """Store the camera and the clutch-relative hand mapper."""
        super().__init__("hand_teleop")
        self.declare_parameter("camera_index", 0)
        self.declare_parameter("travel_mm", 150.0)
        self.declare_parameter("close_pinch", 1.05)
        self.declare_parameter("open_pinch", 1.20)
        self.declare_parameter("control_mode", "cartesian")
        self.declare_parameter("smooth_min_cutoff", 1.0)
        self.declare_parameter("smooth_beta", 8.0)
        self.declare_parameter("smooth_depth_min_cutoff", 0.5)
        self.declare_parameter("deadband_mm", 2.0)
        self.declare_parameter("arm_side", "right")
        self._camera_index = int(self.get_parameter("camera_index").value)
        self._mode = str(self.get_parameter("control_mode").value)
        if self._mode not in ("cartesian", "joints", "arm", "sliders", "gripper"):
            raise ValueError(
                "control_mode must be cartesian, joints, arm, sliders, or gripper"
            )
        close_pinch = float(self.get_parameter("close_pinch").value)
        open_pinch = float(self.get_parameter("open_pinch").value)
        self._arm_side = str(self.get_parameter("arm_side").value)
        if self._mode == "arm":
            self._mapper = ArmMirror(
                close_pinch=close_pinch,
                open_pinch=open_pinch,
            )
        elif self._mode == "joints":
            self._mapper = JointHandMapper(
                close_pinch=close_pinch,
                open_pinch=open_pinch,
            )
        else:
            self._mapper = HandMapper(
                travel_mm=float(self.get_parameter("travel_mm").value),
                close_pinch=close_pinch,
                open_pinch=open_pinch,
                smoother=HandSmoother(
                    float(self.get_parameter("smooth_min_cutoff").value),
                    float(self.get_parameter("smooth_beta").value),
                    float(
                        self.get_parameter("smooth_depth_min_cutoff").value
                    ),
                ),
                deadband_mm=float(self.get_parameter("deadband_mm").value),
            )
        if self._mode == "cartesian":
            self._publisher = self.create_publisher(
                TeleopCommand,
                "/teleop/command",
                10,
            )
        elif self._mode == "gripper":
            self._publisher = self.create_publisher(
                JointTeleopCommand,
                "/teleop/gripper",
                10,
            )
        else:
            self._publisher = self.create_publisher(
                JointTeleopCommand,
                "/teleop/joints",
                10,
            )
            self.create_subscription(
                JointState,
                "joint_states",
                self._on_arm_joints,
                10,
            )
        self._sliders_ready = False
        self._logged_sliders = False
        self._arm_degrees = None
        if self._mode == "arm":
            deadman = "A visible arm is the deadman."
        elif self._mode == "sliders":
            deadman = (
                "Drag J1 to J6 to move the joints. "
                "A visible hand is the deadman."
            )
        elif self._mode == "gripper":
            deadman = "The hand only opens and closes the gripper."
        else:
            deadman = "A visible hand is the deadman."
        self.get_logger().info(
            "Hand teleop uses the laptop webcam. "
            f"{deadman} "
            "Close all four fingers to close the gripper. "
            f"Mode is {self._mode}."
        )

    def _on_arm_joints(self, message):
        """Remember the six measured arm angles, in degrees."""
        positions = dict(zip(message.name, message.position))
        if any(name not in positions for name in _ARM_JOINTS):
            return
        self._arm_degrees = [
            math.degrees(float(positions[name])) for name in _ARM_JOINTS
        ]

    def _slider_positions(self, window):
        """Read the six joint sliders. One count is one degree."""
        import cv2

        return [
            cv2.getTrackbarPos(f"J{index}", window) for index in range(1, 7)
        ]

    def _sync_sliders(self, window):
        """Start the sliders at the arm's current joints, once."""
        import cv2

        if self._sliders_ready or self._arm_degrees is None or window is None:
            return
        for index, (angle, limits) in enumerate(
            zip(self._arm_degrees, JOINT_LIMITS_DEGREES),
            start=1,
        ):
            low, high = limits
            span = int(round(high - low))
            position = int(round(angle - low))
            if position < 0:
                position = 0
            if position > span:
                position = span
            cv2.setTrackbarPos(f"J{index}", window, position)
        self._sliders_ready = True

    def loop(self, capture, hands, window, pose=None):
        """Read frames until the camera closes or the node is interrupted."""
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.0)
            ok, frame = capture.read()
            if not ok:
                self.get_logger().error("The webcam stopped returning frames")
                break
            sample, landmarks = hands.sample(frame)
            now = time.monotonic()
            arm_points = None
            if self._mode == "arm":
                if pose is not None:
                    arm_points = pose.sample(frame)
                hand_pose = None
                if landmarks is not None:
                    hand_pose = joint_pose_from_landmarks(landmarks)
                command = self._mapper.update(arm_points, hand_pose, now)
                message = JointTeleopCommand()
                message.offset_degrees = list(command.offset_degrees)
                message.deadman = command.deadman
                message.gripper = command.gripper
                message.absolute = True
            elif self._mode == "gripper":
                command = self._mapper.update(sample, now)
                message = JointTeleopCommand()
                message.offset_degrees = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                message.deadman = False
                message.gripper = command.gripper
                message.absolute = False
            elif self._mode == "sliders":
                grip = self._mapper.update(sample, now)
                self._sync_sliders(window)
                if window is None:
                    targets = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                else:
                    targets = slider_targets(self._slider_positions(window))
                command = SliderCommand(
                    grip.deadman and self._sliders_ready,
                    grip.gripper,
                    targets,
                )
                if grip.deadman and not self._sliders_ready and not self._logged_sliders:
                    self._logged_sliders = True
                    self.get_logger().warning(
                        "Waiting for the arm joint positions "
                        "before the sliders take control"
                    )
                message = JointTeleopCommand()
                message.offset_degrees = list(command.offset_degrees)
                message.deadman = command.deadman
                message.gripper = command.gripper
                message.absolute = True
            elif self._mode == "joints":
                hand_pose = None
                if landmarks is not None:
                    hand_pose = joint_pose_from_landmarks(landmarks)
                command = self._mapper.update(hand_pose, now)
                message = JointTeleopCommand()
                message.offset_degrees = list(command.offset_degrees)
                message.deadman = command.deadman
                message.gripper = command.gripper
                message.absolute = False
            else:
                command = self._mapper.update(sample, now)
                message = TeleopCommand()
                message.vx_mm_s = command.vx_mm_s
                message.vy_mm_s = command.vy_mm_s
                message.vz_mm_s = command.vz_mm_s
                message.track_position = command.track_position
                message.x_mm = command.offset_mm[0]
                message.y_mm = command.offset_mm[1]
                message.z_mm = command.offset_mm[2]
                message.deadman = command.deadman
                message.gripper = command.gripper
            self._publisher.publish(message)
            if window is not None and _show(
                window,
                frame,
                command,
                landmarks,
                sample,
                self._mapper,
                self._arm_degrees,
                arm_points,
            ):
                break


class _LatestCamera:
    """Keep the newest webcam frame and drop the ones waiting behind it."""

    def __init__(self, capture):
        """Start a reader so detection never sits on a buffered frame."""
        self._capture = capture
        self._condition = threading.Condition()
        self._frame = None
        self._sequence = 0
        self._seen = 0
        self._failed = False
        self._running = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        """Read continuously. A slow detector then sees the latest frame."""
        while self._running:
            ok, frame = self._capture.read()
            with self._condition:
                if not ok:
                    self._failed = True
                    self._condition.notify_all()
                    return
                self._frame = frame
                self._sequence += 1
                self._condition.notify_all()

    def read(self):
        """Return a copy of the newest frame, waiting only when none is new."""
        with self._condition:
            while (
                self._sequence == self._seen
                and not self._failed
                and self._running
            ):
                self._condition.wait(timeout=1.0)
            if self._frame is None or self._failed:
                return False, None
            self._seen = self._sequence
            return True, self._frame.copy()

    def close(self):
        """Stop the reader and release the webcam."""
        self._running = False
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=1.0)
        self._capture.release()


def _create_sliders(window):
    """Add one slider per joint. The middle of each slider is zero degrees."""
    import cv2

    for index, limits in enumerate(JOINT_LIMITS_DEGREES, start=1):
        low, high = limits
        span = int(round(high - low))
        cv2.createTrackbar(
            f"J{index}",
            window,
            int(round(-low)),
            span,
            lambda _value: None,
        )


def _open_camera(index):
    """Open a small, low-buffer webcam stream."""
    import cv2

    capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture.release()
        capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        return capture
    capture.set(
        cv2.CAP_PROP_FOURCC,
        cv2.VideoWriter_fourcc(*"MJPG"),
    )
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    capture.set(cv2.CAP_PROP_FPS, 30)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


def _pixel(point, width, height):
    """Turn a normalized image point into a frame pixel."""
    return (
        int(point.x * width),
        int(point.y * height),
    )


def _mark(frame, point, text, color, shift=(10, -8)):
    """Draw one labeled joint point."""
    import cv2

    cv2.circle(frame, point, 8, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        text,
        (point[0] + shift[0], point[1] + shift[1]),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def _draw_wrist_points(frame, landmarks, width, height):
    """Mark the palm points that drive joints 4 through 6."""
    import cv2

    index = _pixel(landmarks[INDEX_MCP], width, height)
    pinky = _pixel(landmarks[PINKY_MCP], width, height)
    cv2.line(frame, index, pinky, (0, 220, 255), 2, cv2.LINE_AA)
    _mark(frame, index, "J4", (0, 220, 255), (8, -10))
    _mark(frame, pinky, "J4", (0, 220, 255), (8, 16))
    wrist = _pixel(landmarks[WRIST], width, height)
    middle = _pixel(landmarks[MIDDLE_MCP], width, height)
    tip = _pixel(landmarks[MIDDLE_TIP], width, height)
    cv2.line(frame, wrist, middle, (255, 80, 180), 2, cv2.LINE_AA)
    cv2.line(frame, wrist, tip, (255, 180, 40), 2, cv2.LINE_AA)
    _mark(frame, middle, "J6", (255, 80, 180), (-28, -12))
    _mark(frame, tip, "J5", (255, 180, 40), (8, -10))


def _draw_joint_points(frame, landmarks, sample, width, height):
    """Mark the hand points that drive joints 1 through 6."""
    palm = _pixel(sample, width, height)
    _mark(frame, palm, "J1 J2 J3", (0, 220, 0), (12, 22))
    _draw_wrist_points(frame, landmarks, width, height)


def _draw_arm_points(frame, limb, width, height):
    """Mark the shoulder, elbow, and wrist that drive joints 1 through 3."""
    import cv2

    shoulder = _pixel(limb.shoulder, width, height)
    elbow = _pixel(limb.elbow, width, height)
    wrist = _pixel(limb.wrist, width, height)
    cv2.line(frame, shoulder, elbow, (0, 220, 0), 2, cv2.LINE_AA)
    cv2.line(frame, elbow, wrist, (0, 220, 255), 2, cv2.LINE_AA)
    _mark(frame, shoulder, "J1", (0, 220, 0), (10, -12))
    _mark(frame, elbow, "J2", (0, 220, 255), (10, -12))
    _mark(frame, wrist, "J3", (255, 180, 40), (10, 16))


def _joint_lines(values, start):
    """Format three joint numbers, starting at joint ``start``."""
    return "  ".join(
        f"J{index} {value:+.0f}"
        for index, value in enumerate(values, start=start)
    )


def _show(
    window,
    frame,
    command,
    landmarks,
    sample,
    mapper,
    arm_degrees=None,
    arm_points=None,
):
    """Draw the tracked pose and return true when the operator presses q."""
    import cv2

    height, width = frame.shape[:2]
    if landmarks is not None:
        for start, end in _HAND_CONNECTIONS:
            cv2.line(
                frame,
                _pixel(landmarks[start], width, height),
                _pixel(landmarks[end], width, height),
                (255, 180, 0),
                2,
                cv2.LINE_AA,
            )
        for landmark in landmarks:
            cv2.circle(
                frame,
                _pixel(landmark, width, height),
                3,
                (255, 255, 255),
                -1,
                cv2.LINE_AA,
            )
        if command.gripper == GRIPPER_CLOSE:
            for start, end in _FINGER_LINKS:
                cv2.line(
                    frame,
                    _pixel(landmarks[start], width, height),
                    _pixel(landmarks[end], width, height),
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )
    if mapper.reference is not None:
        origin = _pixel(mapper.reference, width, height)
        cv2.line(
            frame,
            (origin[0] - 14, origin[1]),
            (origin[0] + 14, origin[1]),
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (origin[0], origin[1] - 14),
            (origin[0], origin[1] + 14),
            (0, 140, 255),
            2,
            cv2.LINE_AA,
        )
    joint_mode = getattr(command, "offset_degrees", None) is not None
    slider_mode = getattr(command, "sliders", False)
    if sample is not None and not (
        joint_mode and landmarks is not None and not slider_mode
    ):
        cv2.circle(
            frame,
            _pixel(sample, width, height),
            8,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    if arm_points is not None:
        _draw_arm_points(frame, arm_points, width, height)
        if landmarks is not None:
            _draw_wrist_points(frame, landmarks, width, height)
    elif (
        joint_mode
        and not slider_mode
        and landmarks is not None
        and sample is not None
    ):
        _draw_joint_points(frame, landmarks, sample, width, height)
    label = "deadman off"
    detail = ""
    arm_line = ""
    if joint_mode:
        if command.deadman:
            offsets = command.offset_degrees
            label = _joint_lines(offsets[:3], 1)
            detail = _joint_lines(offsets[3:], 4)
        if arm_degrees is not None:
            arm_line = "arm  " + _joint_lines(arm_degrees[:3], 1)
    elif command.deadman:
        label = (
            f"X {command.vx_mm_s:+.0f}  "
            f"Y {command.vy_mm_s:+.0f}  "
            f"Z {command.vz_mm_s:+.0f}"
        )
        offset = mapper.previous_offset
        detail = (
            f"from clutch  X {offset[0]:+.0f}  "
            f"Y {offset[1]:+.0f}  Z {offset[2]:+.0f} mm"
        )
    if command.deadman:
        if command.gripper == GRIPPER_CLOSE:
            label += "  close"
        elif command.gripper == GRIPPER_OPEN:
            label += "  open"
    if sample is not None:
        detail = f"{detail}   fist {sample.pinch:.2f}".strip()
    cv2.putText(
        frame,
        label,
        (16, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        detail,
        (16, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 0),
        2,
        cv2.LINE_AA,
    )
    if arm_line:
        cv2.putText(
            frame,
            arm_line,
            (16, 96),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            _joint_lines(arm_degrees[3:], 4),
            (16, 124),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.imshow(window, frame)
    return (cv2.waitKey(1) & 0xFF) == ord("q")


def main(args=None):
    """Open the webcam and publish until the window or the process closes."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as error:
        raise SystemExit(
            "Hand teleop needs mediapipe and opencv-python on the laptop. "
            f"Import failed: {error}"
        ) from error

    rclpy.init(args=args)
    node = HandTeleop()
    capture = _open_camera(node._camera_index)
    if not capture.isOpened():
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit(
            f"Could not open webcam index {node._camera_index}"
        )
    camera = _LatestCamera(capture)
    window = "hand teleop"
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        if node._mode == "sliders":
            _create_sliders(window)
    except cv2.error:
        window = None
    del mp
    hands = _HandDetector()
    pose = _PoseDetector(node._arm_side) if node._mode == "arm" else None
    try:
        node.loop(camera, hands, window, pose)
    except KeyboardInterrupt:
        pass
    finally:
        hands.close()
        if pose is not None:
            pose.close()
        camera.close()
        if window is not None:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

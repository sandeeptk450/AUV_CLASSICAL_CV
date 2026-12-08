"""Minimal stand-ins for rclpy and ROS message packages.

They let the real node code (classical_vision_node, guidance_servo_server,
bt_mission_planner, buoy_task_tree) be imported and exercised on a machine
WITHOUT ROS 2.  They are NOT a replacement for
`colcon build && colcon test` on the Ubuntu / ROS 2 Jazzy machine.
"""
import sys
import types
from typing import Any, Callable, Dict, List


# ----------------------------------------------------------------- messages
def _msg(name: str, **defaults):
    """Create a simple message class with default field values."""

    def __init__(self, **kwargs):
        for key, value in defaults.items():
            setattr(self, key, value() if callable(value) else value)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __eq__(self, other):
        return type(self) is type(other) and vars(self) == vars(other)

    return type(name, (), {"__init__": __init__, "__eq__": __eq__, "__hash__": None,
                           "__repr__": lambda s: f"{name}({vars(s)})"})


Time = _msg("Time", sec=0, nanosec=0)
Header = _msg("Header", stamp=Time, frame_id="")
Vector3 = _msg("Vector3", x=0.0, y=0.0, z=0.0)
Point = _msg("Point", x=0.0, y=0.0, z=0.0)
Quaternion = _msg("Quaternion", x=0.0, y=0.0, z=0.0, w=1.0)
Pose = _msg("Pose", position=Point, orientation=Quaternion)
PoseWithCovariance = _msg("PoseWithCovariance", pose=Pose, covariance=lambda: [0.0] * 36)
Twist = _msg("Twist", linear=Vector3, angular=Vector3)
TwistWithCovariance = _msg("TwistWithCovariance", twist=Twist, covariance=lambda: [0.0] * 36)
PoseStamped = _msg("PoseStamped", header=Header, pose=Pose)
Odometry = _msg("Odometry", header=Header, child_frame_id="", pose=PoseWithCovariance,
                twist=TwistWithCovariance)
Bool = _msg("Bool", data=False)
String = _msg("String", data="")
Float32 = _msg("Float32", data=0.0)
Float32MultiArray = _msg("Float32MultiArray", data=list)
Float64MultiArray = _msg("Float64MultiArray", data=list)
Int32MultiArray = _msg("Int32MultiArray", data=list)
Image = _msg("Image", header=Header, height=0, width=0, encoding="", frame=None)

ControlStatus = _msg("ControlStatus", header=Header, enabled=False, fault=False, active_mode="",
                     thruster_saturated=False, status_msg="")
MotionSetpoint = _msg("MotionSetpoint", header=Header, valid=False, mode="", vx_des=0.0, vy_des=0.0,
                      z_des=0.0, yaw_des=0.0, yaw_rate_des=0.0)
TargetDetection = _msg("TargetDetection", class_name="", confidence=0.0, center_u_px=0.0,
                       center_v_px=0.0, err_u_px=0.0, err_v_px=0.0, area_px=0.0,
                       relative_offset_body=Vector3)
TargetDetectionArray = _msg("TargetDetectionArray", header=Header, image_width=0, image_height=0,
                            detections=list)
BinDetection = _msg("BinDetection", header=Header, detected=False, marker_detected=False,
                    marker_label="", x=0.0, y=0.0, z=0.0, yaw=0.0, confidence=0.0)


class _Action:
    """Mimics a generated action type (Goal / Result / Feedback inner classes)."""


ExecuteGuidance = type("ExecuteGuidance", (_Action,), {
    "Goal": _msg("ExecuteGuidance_Goal", mode="", target_pose=PoseStamped, target_class="",
                 timeout_sec=0.0, pos_tolerance=0.0, yaw_tolerance=0.0, desired_area_px=0.0,
                 hold_duration_sec=0.0, pass_distance_m=0.0, pass_surge_mps=0.0, pass_timeout_sec=0.0),
    "Result": _msg("ExecuteGuidance_Result", success=False, outcome_code="", final_pos_error=0.0,
                   final_yaw_error=0.0),
    "Feedback": _msg("ExecuteGuidance_Feedback", position_error=0.0, yaw_error=0.0, elapsed_sec=0.0,
                     target_visible=False),
})
ExecutePayload = type("ExecutePayload", (_Action,), {
    "Goal": _msg("ExecutePayload_Goal", action_type="", hold_timeout_sec=0.0),
    "Result": _msg("ExecutePayload_Result", success=False, status_msg=""),
    "Feedback": _msg("ExecutePayload_Feedback", phase="", elapsed_sec=0.0),
})
Trigger = type("Trigger", (), {
    "Request": _msg("Trigger_Request"),
    "Response": _msg("Trigger_Response", success=False, message=""),
})


# --------------------------------------------------------------------- rclpy
class _Param:
    def __init__(self, value):
        self.value = value

    def get_parameter_value(self):
        return types.SimpleNamespace(string_value=str(self.value))


class _Logger:
    def __init__(self):
        self.lines: List[str] = []

    def _log(self, level, msg, **_):
        self.lines.append(f"{level}: {msg}")

    def info(self, msg, **kw): self._log("INFO", msg, **kw)
    def warn(self, msg, **kw): self._log("WARN", msg, **kw)
    def warning(self, msg, **kw): self._log("WARN", msg, **kw)
    def error(self, msg, **kw): self._log("ERROR", msg, **kw)
    def debug(self, msg, **kw): pass


class _Clock:
    now_ns = 0

    def now(self):
        return types.SimpleNamespace(nanoseconds=_Clock.now_ns,
                                     to_msg=lambda: Time(sec=_Clock.now_ns // 10**9))


class Publisher:
    def __init__(self, topic):
        self.topic = topic
        self.messages: List[Any] = []

    def publish(self, msg):
        self.messages.append(msg)


class Node:
    """Fake rclpy Node. Parameter overrides: fake_ros.PARAM_OVERRIDES[node_name][param] = value."""

    def __init__(self, name: str):
        self.name = name
        self._params: Dict[str, _Param] = {}
        self.publishers: Dict[str, Publisher] = {}
        self.subscriptions: Dict[str, Callable] = {}
        self.timers: List[Callable] = []
        self.services: Dict[str, Callable] = {}
        self._logger = _Logger()
        self._clock = _Clock()

    def declare_parameter(self, name, default=None):
        value = PARAM_OVERRIDES.get(self.name, {}).get(name, default)
        self._params[name] = _Param(value)
        return self._params[name]

    def get_parameter(self, name):
        return self._params[name]

    def create_publisher(self, _type, topic, _qos=10, **_):
        pub = Publisher(topic)
        self.publishers[topic] = pub
        return pub

    def create_subscription(self, _type, topic, callback, _qos=10, **_):
        self.subscriptions[topic] = callback
        return object()

    def create_timer(self, _period, callback, **_):
        self.timers.append(callback)
        return object()

    def create_service(self, _type, name, callback, **_):
        self.services[name] = callback
        return object()

    def create_rate(self, _hz):
        return types.SimpleNamespace(sleep=lambda: None)

    def destroy_rate(self, _rate):
        pass

    def get_logger(self):
        return self._logger

    def get_clock(self):
        return self._clock

    def destroy_node(self):
        pass


PARAM_OVERRIDES: Dict[str, Dict[str, Any]] = {}


class GoalResponse:
    ACCEPT, REJECT = "ACCEPT", "REJECT"


class CancelResponse:
    ACCEPT, REJECT = "ACCEPT", "REJECT"


class ActionServer:
    def __init__(self, node, action_type, name, execute_callback=None, goal_callback=None,
                 cancel_callback=None, **_):
        self.execute_callback = execute_callback
        self.goal_callback = goal_callback


class _Future:
    def __init__(self, value=None, done=True):
        self._value, self._done = value, done

    def done(self):
        return self._done

    def result(self):
        return self._value


class ActionClient:
    """Fake action client. A test sets ActionClient.handler(action_name, goal) -> result msg
    (or None to keep the goal running forever)."""
    handler: Callable = None
    sent: List[Any] = []
    server_available = True

    def __init__(self, node, action_type, action_name):
        self.action_name = action_name

    def wait_for_server(self, timeout_sec=None):
        return ActionClient.server_available

    def send_goal_async(self, goal):
        ActionClient.sent.append((self.action_name, goal))
        result = ActionClient.handler(self.action_name, goal) if ActionClient.handler else None
        handle = types.SimpleNamespace(
            accepted=True,
            get_result_async=lambda: _Future(types.SimpleNamespace(result=result), done=result is not None),
            cancel_goal_async=lambda: None,
        )
        return _Future(handle)


class CvBridgeError(Exception):
    """Stand-in for cv_bridge.CvBridgeError."""


class CvBridge:
    """Fake bridge: the fake Image message simply carries the numpy frame."""

    def imgmsg_to_cv2(self, msg, desired_encoding="bgr8"):
        if getattr(msg, "frame", None) is None:
            raise CvBridgeError("image message has no frame")
        return msg.frame

    def cv2_to_imgmsg(self, frame, encoding="bgr8"):
        return Image(frame=frame, height=frame.shape[0], width=frame.shape[1], encoding=encoding)


def install() -> None:
    """Register the fake modules in sys.modules (idempotent)."""
    if "rclpy" in sys.modules and getattr(sys.modules["rclpy"], "_is_fake", False):
        return

    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod
        return mod

    rclpy = module("rclpy", _is_fake=True, init=lambda **_: None, shutdown=lambda: None,
                   ok=lambda: True, spin=lambda node: None)
    rclpy.node = module("rclpy.node", Node=Node)
    rclpy.action = module("rclpy.action", ActionServer=ActionServer, ActionClient=ActionClient,
                          GoalResponse=GoalResponse, CancelResponse=CancelResponse)
    rclpy.callback_groups = module("rclpy.callback_groups", ReentrantCallbackGroup=lambda: None)
    rclpy.executors = module("rclpy.executors", MultiThreadedExecutor=lambda **_: None)
    rclpy.qos = module("rclpy.qos", qos_profile_sensor_data=1, qos_profile_system_default=10)

    module("std_msgs"); module("std_msgs.msg", Bool=Bool, String=String, Float32=Float32,
                                Float32MultiArray=Float32MultiArray, Float64MultiArray=Float64MultiArray,
                                Int32MultiArray=Int32MultiArray, Header=Header)
    module("geometry_msgs"); module("geometry_msgs.msg", Vector3=Vector3, Twist=Twist, PoseStamped=PoseStamped,
                                     Quaternion=Quaternion)
    module("nav_msgs"); module("nav_msgs.msg", Odometry=Odometry)
    module("sensor_msgs"); module("sensor_msgs.msg", Image=Image)
    module("std_srvs"); module("std_srvs.srv", Trigger=Trigger)
    module("auv_interfaces")
    module("auv_interfaces.msg", ControlStatus=ControlStatus, MotionSetpoint=MotionSetpoint,
           TargetDetection=TargetDetection, TargetDetectionArray=TargetDetectionArray,
           BinDetection=BinDetection)
    module("auv_interfaces.action", ExecuteGuidance=ExecuteGuidance, ExecutePayload=ExecutePayload)
    module("cv_bridge", CvBridge=CvBridge, CvBridgeError=CvBridgeError)

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def vision_backend_is(backend):
    """True when vision is launched AND vision_backend == backend."""
    return IfCondition(PythonExpression([
        "'", LaunchConfiguration("launch_vision"), "'.lower() == 'true' and '",
        LaunchConfiguration("vision_backend"), "'.lower() == '", backend, "'",
    ]))


def generate_launch_description():
    mission_config = DeclareLaunchArgument(
        "mission_config",
        default_value=os.path.join(
            get_package_share_directory("auv_mission_planner"),
            "mission_config.yaml",
        ),
    )
    pi_ip = DeclareLaunchArgument("pi_ip", default_value="192.168.10.2")
    odom_udp_port = DeclareLaunchArgument("odom_udp_port", default_value="5005")
    pi_cmd_port = DeclareLaunchArgument("pi_cmd_port", default_value="5006")

    # Object detection: "classical" = OpenCV colour/shape detector (default,
    # no GPU or model file needed), "yolo" = the old YOLO node.
    vision_backend = DeclareLaunchArgument(
        "vision_backend",
        default_value="classical",
        description="classical (OpenCV, default) or yolo",
    )
    vision_config = DeclareLaunchArgument(
        "vision_config",
        default_value=os.path.join(
            get_package_share_directory("auv_vision"), "config", "classical_vision.yaml"
        ),
        description="HSV/shape settings for the classical detector",
    )
    target_buoy_color = DeclareLaunchArgument(
        "target_buoy_color", default_value="red", description="red, yellow or green"
    )
    bin_marker = DeclareLaunchArgument(
        "bin_marker", default_value="X", description="bin marker to drop into: X or O"
    )
    yolo_model_path = DeclareLaunchArgument("yolo_model_path", default_value="best.pt")
    yolo_conf = DeclareLaunchArgument("yolo_conf", default_value="0.45")
    yolo_device = DeclareLaunchArgument("yolo_device", default_value="0")

    launch_bridge = DeclareLaunchArgument("launch_bridge", default_value="true")
    launch_guidance = DeclareLaunchArgument("launch_guidance", default_value="true")
    launch_payload = DeclareLaunchArgument("launch_payload", default_value="true")
    launch_vision = DeclareLaunchArgument("launch_vision", default_value="true")
    launch_bin_detection = DeclareLaunchArgument("launch_bin_detection", default_value="false")

    pi_bridge = Node(
        package="auv_navigation",
        executable="jetson_pi_bridge",
        name="jetson_pi_bridge",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_bridge")),
        parameters=[
            {
                "pi_ip": LaunchConfiguration("pi_ip"),
                "odom_udp_port": LaunchConfiguration("odom_udp_port"),
                "pi_cmd_port": LaunchConfiguration("pi_cmd_port"),
            }
        ],
    )

    guidance_config = os.path.join(
        get_package_share_directory("auv_guidance"),
        "config",
        "guidance_params.yaml",
    )

    guidance = Node(
        package="auv_guidance",
        executable="guidance_servo_server",
        name="guidance_servo_server",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_guidance")),
        parameters=[guidance_config],
    )

    payload = Node(
        package="auv_actuation",
        executable="payload_action_server",
        name="payload_action_server",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_payload")),
    )

    camera = Node(
        package="auv_vision",
        executable="camera_publisher",
        name="camera_publisher",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_vision")),
    )

    classical_detector = Node(
        package="auv_vision",
        executable="classical_vision",
        name="classical_vision_node",
        output="screen",
        condition=vision_backend_is("classical"),
        parameters=[
            {
                "config_file": LaunchConfiguration("vision_config"),
                "target_buoy_color": LaunchConfiguration("target_buoy_color"),
                "target_marker": LaunchConfiguration("bin_marker"),
            }
        ],
    )

    yolo_detector = Node(
        package="auv_vision",
        executable="yolo_vision",
        name="yolo_vision_node",
        output="screen",
        condition=vision_backend_is("yolo"),
        parameters=[
            {
                "model_path": LaunchConfiguration("yolo_model_path"),
                "conf_threshold": LaunchConfiguration("yolo_conf"),
                "device": LaunchConfiguration("yolo_device"),
            }
        ],
    )

    bin_det = Node(
        package="auv_vision",
        executable="bin_detection",
        name="bin_detection_node",
        output="screen",
        condition=IfCondition(LaunchConfiguration("launch_bin_detection")),
    )

    return LaunchDescription(
        [
            mission_config,
            pi_ip,
            odom_udp_port,
            pi_cmd_port,
            vision_backend,
            vision_config,
            target_buoy_color,
            bin_marker,
            yolo_model_path,
            yolo_conf,
            yolo_device,
            launch_bridge,
            launch_guidance,
            launch_payload,
            launch_vision,
            launch_bin_detection,
            pi_bridge,
            guidance,
            payload,
            camera,
            classical_detector,
            yolo_detector,
            bin_det,
        ]
    )

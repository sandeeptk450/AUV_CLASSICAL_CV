"""ROS 2 node: classical OpenCV vision for the AUV (no YOLO, no GPU).

It is a drop-in replacement for ``yolo_vision`` (and for the older
``object_detector``): the mission planner, guidance and task nodes do not
need any change.

Subscribes
    image_topic (default /camera/image_raw)      sensor_msgs/Image
    /mission/target_buoy_color                   std_msgs/String  red|yellow|green
    /vision/bin_marker                           std_msgs/String  X|O
    /vision/active_targets                       std_msgs/String  which detectors run,
                                                 e.g. "bin" during the bin-drop task
                                                 (published by the BT planner), "all"
    /vision/mode                                 std_msgs/String  same, from the
                                                 mission sequencer ("dropper_full", ...)

Publishes
    /vision/targets       auv_interfaces/TargetDetectionArray  (BT planner + guidance)
    /vision/debug_image   sensor_msgs/Image                    (boxes drawn on the frame)
    /vision/path_angle    std_msgs/Float32  path angle in rad, + = path turns left

    When publish_legacy_topics is true, also the topics of object_detector:
    /vision/detections (JSON String), /vision/<marker|gate|bin|target|torpedo>_found
    (Bool), /vision/marker_pose (Vector3: norm_x, norm_y, path angle) and
    /vision/<gate|bin|target|torpedo>_pose (Float32MultiArray: norm_x, norm_y, range).

All colours and shape limits live in config/classical_vision.yaml.
"""

import json
import math
import os
import time

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Vector3
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, Float32MultiArray, String

from auv_interfaces.msg import TargetDetection, TargetDetectionArray
from auv_vision.classical_config import load_config
from auv_vision.classical_detectors import ClassicalDetector, annotate

LEGACY_TOPICS = ('marker', 'gate', 'bin', 'target', 'torpedo')


def default_config_path():
    """Return the installed classical_vision.yaml, or '' if not installed."""
    try:
        from ament_index_python.packages import get_package_share_directory
        share = get_package_share_directory('auv_vision')
    except Exception:  # not installed with colcon (e.g. offline tests)
        return ''
    path = os.path.join(share, 'config', 'classical_vision.yaml')
    return path if os.path.isfile(path) else ''


class ClassicalVisionNode(Node):
    """Run ClassicalDetector on every camera frame and publish the results."""

    def __init__(self):
        """Read parameters, load the YAML config and set up topics."""
        super().__init__('classical_vision_node')
        self.declare_parameter('config_file', '')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('target_buoy_color', '')   # '' = value in the YAML
        self.declare_parameter('target_marker', '')       # '' = value in the YAML
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('publish_legacy_topics', True)
        self.declare_parameter('max_rate_hz', 0.0)        # 0 = every frame
        self.declare_parameter('active_targets', 'all')   # e.g. "bin" or "buoy,gate"

        config_file = str(self.get_parameter('config_file').value).strip()
        config_file = config_file or default_config_path()
        self.detector = ClassicalDetector(load_config(config_file or None))
        self.cfg = self.detector.cfg
        names = self.cfg['class_names']

        color = str(self.get_parameter('target_buoy_color').value).strip()
        if color:
            self.detector.set_target_buoy_color(color)
        marker = str(self.get_parameter('target_marker').value).strip()
        if marker:
            self.detector.set_target_marker(marker)

        self.detector.set_active_targets(str(self.get_parameter('active_targets').value))
        self._debug = bool(self.get_parameter('publish_debug_image').value)
        self._legacy = bool(self.get_parameter('publish_legacy_topics').value)
        rate = float(self.get_parameter('max_rate_hz').value)
        self._min_period = 1.0 / rate if rate > 0 else 0.0
        self._last_run = None
        self._fps = 0.0

        self._bridge = CvBridge()
        self._targets_pub = self.create_publisher(TargetDetectionArray, '/vision/targets', 10)
        self._debug_pub = self.create_publisher(Image, '/vision/debug_image', 10)
        self._path_angle_pub = self.create_publisher(Float32, '/vision/path_angle', 10)

        self._legacy_names = {
            'marker': names['path'], 'gate': names['gate'], 'bin': names['bin'],
            'target': names['buoy'], 'torpedo': names['torpedo'],
        }
        if self._legacy:
            self._json_pub = self.create_publisher(String, '/vision/detections', 10)
            self._found_pubs = {key: self.create_publisher(Bool, f'/vision/{key}_found', 10)
                                for key in LEGACY_TOPICS}
            self._pose_pubs = {
                key: self.create_publisher(Vector3 if key == 'marker' else Float32MultiArray,
                                           f'/vision/{key}_pose', 10)
                for key in LEGACY_TOPICS}

        self.create_subscription(Image, str(self.get_parameter('image_topic').value),
                                 self._image_cb, qos_profile_sensor_data)
        self.create_subscription(String, '/mission/target_buoy_color', self._buoy_color_cb, 10)
        self.create_subscription(String, '/vision/bin_marker', self._bin_marker_cb, 10)
        self.create_subscription(String, '/vision/active_targets', self._active_targets_cb, 10)
        self.create_subscription(String, '/vision/mode', self._active_targets_cb, 10)

        self.get_logger().info(
            f"Classical CV vision ready (config: {config_file or 'built-in defaults'}, "
            f'buoy colour: {self.detector.target_buoy_color}, '
            f"bin marker: {self.detector.target_marker or 'any'}, "
            f'detecting: {self._active_text()})')

    # ------------------------------------------------------------ inputs --
    def _buoy_color_cb(self, msg):
        try:
            self.detector.set_target_buoy_color(msg.data)
            self.get_logger().info(f'Target buoy colour is now {self.detector.target_buoy_color}')
        except ValueError as exc:
            self.get_logger().warning(str(exc))

    def _bin_marker_cb(self, msg):
        try:
            self.detector.set_target_marker(msg.data)
            marker = self.detector.target_marker or 'any'
            self.get_logger().info(f'Target bin marker is now {marker}')
        except ValueError as exc:
            self.get_logger().warning(str(exc))

    def _active_text(self):
        active = self.detector.active_targets
        return 'all' if active is None else (', '.join(sorted(active)) or 'nothing')

    def _active_targets_cb(self, msg):
        before = self.detector.active_targets
        try:
            self.detector.set_active_targets(msg.data)
        except ValueError as exc:
            self.get_logger().warning(str(exc))
            return
        if self.detector.active_targets != before:
            self.get_logger().info(f'Now detecting: {self._active_text()}')

    def _image_cb(self, msg):
        now = time.monotonic()
        if self._min_period and self._last_run is not None and (
                now - self._last_run) < self._min_period:
            return
        if self._last_run is not None and now > self._last_run:
            fps = 1.0 / (now - self._last_run)
            self._fps = fps if self._fps == 0 else 0.9 * self._fps + 0.1 * fps
        self._last_run = now

        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except (CvBridgeError, cv2.error) as exc:
            self.get_logger().error(f'cv_bridge conversion failed: {exc}')
            return
        try:
            detections = self.detector.process(frame)
        except Exception as exc:  # never let one bad frame kill the node
            self.get_logger().error(f'classical detector failed on a frame: {exc}',
                                    throttle_duration_sec=2.0)
            return

        height, width = frame.shape[:2]
        header = msg.header
        if header.stamp.sec == 0 and header.stamp.nanosec == 0:
            header.stamp = self.get_clock().now().to_msg()
        self._targets_pub.publish(self.to_target_array(detections, header, width, height))

        path = next((d for d in detections if d.class_name == self.cfg['class_names']['path']),
                    None)
        if path is not None:
            self._path_angle_pub.publish(Float32(data=float(path.angle_rad)))
        if self._legacy:
            self._publish_legacy(detections, header, width, height)
        if self._debug:
            try:
                drawn = annotate(frame, detections, self._fps)
                cv2.putText(drawn, f'detecting: {self._active_text()}', (10, 46),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
                debug = self._bridge.cv2_to_imgmsg(drawn, encoding='bgr8')
                debug.header = header
                self._debug_pub.publish(debug)
            except (CvBridgeError, cv2.error):
                pass

    # ----------------------------------------------------------- outputs --
    def to_target_array(self, detections, header, width, height):
        """Build the TargetDetectionArray used by the planner and guidance."""
        fx = float(self.cfg['fx_px'])
        out = TargetDetectionArray()
        out.header = header
        out.image_width = int(width)
        out.image_height = int(height)
        for det in detections:
            u, v = det.center
            item = TargetDetection()
            item.class_name = det.class_name
            item.confidence = float(det.confidence)
            item.center_u_px = float(u)
            item.center_v_px = float(v)
            item.err_u_px = float(u - width / 2.0)
            item.err_v_px = float(v - height / 2.0)
            item.area_px = float(det.area)
            if det.range_m > 0 and fx > 0:
                # same body convention as object_detector: x forward,
                # y = -(camera X), z = -(camera Y)
                item.relative_offset_body = Vector3(
                    x=float(det.range_m),
                    y=float(-(u - width / 2.0) * det.range_m / fx),
                    z=float(-(v - height / 2.0) * det.range_m / fx))
            else:
                item.relative_offset_body = Vector3()
            out.detections.append(item)
        return out

    def _publish_legacy(self, detections, header, width, height):
        stamp = header.stamp.sec + header.stamp.nanosec / 1e9
        boxes = [{
            'x1': float(d.bbox[0]), 'y1': float(d.bbox[1]),
            'x2': float(d.bbox[0] + d.bbox[2]), 'y2': float(d.bbox[1] + d.bbox[3]),
            'confidence': float(d.confidence), 'class_id': -1,
            'class_name': d.class_name, 'track_id': None,
        } for d in detections]
        self._json_pub.publish(String(data=json.dumps({
            'stamp': stamp, 'frame_width': int(width), 'frame_height': int(height),
            'detections': boxes})))

        by_name = {d.class_name: d for d in detections}
        for key in LEGACY_TOPICS:
            det = by_name.get(self._legacy_names[key])
            self._found_pubs[key].publish(Bool(data=det is not None))
            if det is None:
                continue
            norm_x = (det.center[0] - width / 2.0) / (width / 2.0)
            norm_y = (det.center[1] - height / 2.0) / (height / 2.0)
            if key == 'marker':
                angle = det.angle_rad if math.isfinite(det.angle_rad) else 0.0
                self._pose_pubs[key].publish(Vector3(x=norm_x, y=norm_y, z=float(angle)))
            else:
                self._pose_pubs[key].publish(
                    Float32MultiArray(data=[float(norm_x), float(norm_y), float(det.range_m)]))


def main(args=None):
    """Start the node."""
    rclpy.init(args=args)
    node = ClassicalVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

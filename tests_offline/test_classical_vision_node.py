"""The classical vision ROS node, and that the rest of the stack accepts its output."""
import json
import math
import os
import sys
import types

import fake_ros
import pytest
import scene_builder as sb
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
POOL_YAML = os.path.join(ROOT, 'src', 'auv_vision', 'config', 'classical_vision.yaml')
MISSION_YAML = os.path.join(ROOT, 'src', 'auv_mission_planner', 'mission_config.yaml')


@pytest.fixture
def make_node():
    def _make(**params):
        fake_ros.PARAM_OVERRIDES['classical_vision_node'] = {'config_file': POOL_YAML, **params}
        from auv_vision import classical_vision_node as mod
        return mod.ClassicalVisionNode()
    yield _make
    fake_ros.PARAM_OVERRIDES.pop('classical_vision_node', None)


def image_msg(img, sec=7):
    return fake_ros.Image(frame=img, header=fake_ros.Header(stamp=fake_ros.Time(sec=sec)))


def send(node, img, times=3):          # 3 of 4 frames confirm a target
    for _ in range(times):
        node.subscriptions['/camera/image_raw'](image_msg(img))


def targets(node):
    msg = node.publishers['/vision/targets'].messages[-1]
    return msg, {d.class_name: d for d in msg.detections}


def buoy_scene(u=400, v=240, radius=40, color=sb.RED):
    img = sb.water()
    sb.buoy(img, (u, v), radius, color)
    return img


# ----------------------------------------------------------- the node --
def test_publishes_target_detections_for_the_planner(make_node):
    node = make_node()
    send(node, buoy_scene())
    msg, found = targets(node)
    assert msg.image_width == 640 and msg.image_height == 480
    assert msg.header.stamp.sec == 7                      # camera time stamp kept
    buoy = found['buoy']
    assert buoy.confidence >= 0.55                        # guidance minimum
    assert buoy.err_u_px == pytest.approx(80, abs=4)      # 400 - 640/2
    assert buoy.err_v_px == pytest.approx(0, abs=4)
    assert 5500 < buoy.area_px < 7500                     # bounding box, like YOLO
    off = buoy.relative_offset_body
    assert off.x > 0                                      # range in front
    assert off.y < 0                                      # target on the right
    assert off.x == pytest.approx(620.5 * 0.20 / math.sqrt(buoy.area_px), rel=0.05)


def test_first_frames_are_held_back_until_confirmed(make_node):
    node = make_node()
    send(node, buoy_scene(), times=2)
    assert node.publishers['/vision/targets'].messages[-1].detections == []
    send(node, buoy_scene(), times=1)
    assert 'buoy' in targets(node)[1]


def test_target_buoy_colour_follows_the_mission_topic(make_node):
    node = make_node()
    img = sb.water()
    sb.buoy(img, (150, 240), 40, sb.RED)
    sb.buoy(img, (480, 240), 40, sb.YELLOW)
    send(node, img)
    assert targets(node)[1]['buoy'].err_u_px < 0          # red, on the left
    node.subscriptions['/mission/target_buoy_color'](fake_ros.String(data='yellow'))
    send(node, img)
    assert targets(node)[1]['buoy'].err_u_px > 0          # now yellow, on the right
    node.subscriptions['/mission/target_buoy_color'](fake_ros.String(data='blue'))
    assert any('blue' in line for line in node.get_logger().lines)


def test_launch_parameters_set_buoy_colour_and_marker(make_node):
    node = make_node(target_buoy_color='green', target_marker='O')
    assert node.detector.target_buoy_color == 'green'
    assert node.detector.target_marker == 'O'


def test_bin_marker_topic(make_node):
    node = make_node()
    img = sb.water()
    sb.bin_with_marker(img, 220, 150, 180, 'O')
    send(node, img)
    assert 'bin' not in targets(node)[1]                  # wants X by default
    node.subscriptions['/vision/bin_marker'](fake_ros.String(data='O'))
    send(node, img)
    assert targets(node)[1]['bin'].confidence > 0.9


def test_path_angle_and_legacy_topics(make_node):
    node = make_node()
    img = sb.water()
    sb.path(img, (320, 300), 260, 40, 25)
    send(node, img)
    angle = node.publishers['/vision/path_angle'].messages[-1].data
    assert math.degrees(angle) == pytest.approx(25, abs=3)
    marker = node.publishers['/vision/marker_pose'].messages[-1]
    assert marker.z == pytest.approx(angle)               # path_behaviors reads z
    assert node.publishers['/vision/marker_found'].messages[-1].data is True
    assert node.publishers['/vision/gate_found'].messages[-1].data is False
    payload = json.loads(node.publishers['/vision/detections'].messages[-1].data)
    assert payload['frame_width'] == 640 and payload['stamp'] == 7
    assert payload['detections'][0]['class_name'] == 'orange_path'


def test_legacy_topics_can_be_turned_off(make_node):
    node = make_node(publish_legacy_topics=False)
    assert '/vision/detections' not in node.publishers
    send(node, buoy_scene())
    assert 'buoy' in targets(node)[1]


def test_debug_image_is_published(make_node):
    node = make_node()
    send(node, buoy_scene())
    debug = node.publishers['/vision/debug_image'].messages[-1]
    assert debug.frame.shape == (480, 640, 3)
    assert debug.header.stamp.sec == 7


def test_bad_image_does_not_kill_the_node(make_node):
    node = make_node()
    node.subscriptions['/camera/image_raw'](fake_ros.Image())   # no pixels
    assert node.publishers['/vision/targets'].messages == []
    assert any('cv_bridge' in line for line in node.get_logger().lines)
    send(node, buoy_scene())
    assert 'buoy' in targets(node)[1]


def test_max_rate_skips_extra_frames(make_node):
    node = make_node(max_rate_hz=1.0)
    send(node, buoy_scene(), times=5)                    # all within one second
    assert len(node.publishers['/vision/targets'].messages) == 1


def test_missing_config_file_is_an_error(make_node):
    with pytest.raises(FileNotFoundError):
        make_node(config_file='/no/such/file.yaml')


# ------------------------------------- the rest of the stack accepts it --
def test_guidance_server_uses_classical_detections(make_node):
    node = make_node()
    send(node, buoy_scene())
    msg, _ = targets(node)
    import guidance_servo_server
    guidance = guidance_servo_server.GuidanceServoServer()
    guidance.subscriptions['/vision/targets'](msg)
    det = guidance._find_best_detection('buoy')
    assert det is not None                                 # passes min confidence
    vx, _vy, _z, _yaw, _rate = guidance._compute_servo_commands(det, 1.0, 0.0)
    assert vx > 0                                          # small (far) buoy: move closer


def test_bt_planner_sees_the_objective_target(make_node):
    node = make_node()
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380)
    send(node, img)
    msg, _ = targets(node)
    fake_ros.PARAM_OVERRIDES['bt_mission_planner'] = {'mission_config_path': MISSION_YAML}
    from auv_mission_planner.bt_pytrees import bt_mission_planner_pytrees as mod
    planner = mod.BTPyTreesPlannerNode()
    planner.subscriptions['/vision/targets'](msg)
    gate_objective = next(o for o in yaml.safe_load(open(MISSION_YAML))
                          ['bt_mission_planner']['ros__parameters']['objectives']
                          if o['type'] == 'GATE')
    planner._bb['current_objective'] = gate_objective
    assert planner._target_visible(planner._bb)
    planner._bb['current_objective'] = {'target_class': 'torpedo_target'}
    assert not planner._target_visible(planner._bb)


def test_buoy_task_tree_reads_the_legacy_json(make_node, monkeypatch):
    node = make_node()
    send(node, buoy_scene(u=200, color=sb.GREEN))
    payload_msg = node.publishers['/vision/detections'].messages[-1]

    monkeypatch.setitem(sys.modules, 'py_trees_ros', types.ModuleType('py_trees_ros'))
    from auv_mission_planner import buoy_task_tree as mod
    colour_names = {color: {mod._normalise_class_name(n) for n in names.split(',')}
                    for color, names in mod.DEFAULT_COLOR_CLASS_NAMES.items()}
    tree = types.SimpleNamespace(color_class_names=colour_names, target_color='green',
                                 blackboard=types.SimpleNamespace(),
                                 _warned_unlabeled_buoy=False,
                                 get_logger=lambda: fake_ros._Logger())
    tree._set_missing_detection = lambda stamp=None: mod.BuoyMissionNode._set_missing_detection(
        tree, stamp)
    mod.BuoyMissionNode._detections_cb(tree, payload_msg)
    assert tree.blackboard.target_found is True
    assert tree.blackboard.detected_color == 'green'
    assert tree.blackboard.norm_x == pytest.approx(-0.375, abs=0.03)   # (200-320)/320


# ------------------------------------------- only the current task's object --
def test_only_the_active_task_object_is_published(make_node):
    node = make_node()
    img = sb.water()
    sb.buoy(img, (90, 90), 35, sb.RED)
    sb.bin_with_marker(img, 250, 200, 160, 'X')
    send(node, img)
    assert {'buoy', 'bin'} <= set(targets(node)[1])
    node.subscriptions['/vision/active_targets'](fake_ros.String(data='bin'))
    send(node, img)
    assert set(targets(node)[1]) == {'bin'}
    node.subscriptions['/vision/mode'](fake_ros.String(data='buoy_full'))
    send(node, img)
    assert set(targets(node)[1]) == {'buoy', 'red_buoy'}
    node.subscriptions['/vision/active_targets'](fake_ros.String(data='all'))
    send(node, img)
    assert {'buoy', 'bin'} <= set(targets(node)[1])


def test_active_targets_parameter_and_bad_words(make_node):
    node = make_node(active_targets='bin')
    assert node.detector.active_targets == {'bin'}
    node.subscriptions['/vision/active_targets'](fake_ros.String(data='spaceship'))
    assert node.detector.active_targets == {'bin'}            # unchanged
    assert any('spaceship' in line for line in node.get_logger().lines)


def test_bt_planner_tells_vision_the_current_task():
    fake_ros.PARAM_OVERRIDES['bt_mission_planner'] = {'mission_config_path': MISSION_YAML}
    from auv_mission_planner.bt_pytrees import bt_mission_planner_pytrees as mod
    planner = mod.BTPyTreesPlannerNode()
    pub = planner.publishers['/vision/active_targets']
    planner._publish_active_targets()
    assert pub.messages[-1].data == 'all'                      # no mission yet
    planner._bb['mission_active'] = True
    planner._bb['current_objective'] = {'target_class': 'bin'}
    planner._publish_active_targets()
    assert pub.messages[-1].data == 'bin'
    count = len(pub.messages)
    planner._publish_active_targets()                          # same, within 1 s
    assert len(pub.messages) == count

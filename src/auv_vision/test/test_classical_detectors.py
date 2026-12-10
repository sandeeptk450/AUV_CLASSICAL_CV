"""Tests for the classical (OpenCV) detectors on drawn test scenes."""

import math
import os

from auv_vision.classical_config import DEFAULT_CONFIG, deep_merge, load_config
from auv_vision.classical_detectors import (ClassicalDetector, Detection, DetectionTracker,
                                            annotate)
import cv2
import numpy as np
import pytest
import scene_builder as sb

CONFIG_DIR = os.path.join(os.path.dirname(__file__), '..', 'config')
POOL_YAML = os.path.join(CONFIG_DIR, 'classical_vision.yaml')
SIM_YAML = os.path.join(CONFIG_DIR, 'classical_vision_sim.yaml')


def detect(img, **overrides):
    return {d.class_name: d for d in ClassicalDetector(overrides).detect(img)}


def names(img, **overrides):
    return set(detect(img, **overrides))


# ------------------------------------------------------------------ buoys --
def test_each_buoy_colour_gets_its_own_class():
    img = sb.water()
    sb.buoy(img, (150, 200), 40, sb.RED)
    sb.buoy(img, (330, 220), 35, sb.YELLOW)
    sb.buoy(img, (500, 240), 30, sb.GREEN)
    found = detect(img)
    assert {'red_buoy', 'yellow_buoy', 'green_buoy', 'buoy'} <= set(found)
    assert abs(found['red_buoy'].center[0] - 150) < 5
    assert abs(found['yellow_buoy'].center[0] - 330) < 5
    assert abs(found['green_buoy'].center[0] - 500) < 5
    # plain "buoy" (used by the BT planner) is the target colour, red by default
    assert found['buoy'].bbox == found['red_buoy'].bbox
    assert all(d.confidence >= 0.55 for d in found.values())   # guidance minimum


def test_target_buoy_colour_can_change():
    img = sb.water()
    sb.buoy(img, (150, 200), 40, sb.RED)
    sb.buoy(img, (450, 220), 35, sb.YELLOW)
    detector = ClassicalDetector()
    detector.set_target_buoy_color('yellow')
    found = {d.class_name: d for d in detector.detect(img)}
    assert found['buoy'].bbox == found['yellow_buoy'].bbox
    with pytest.raises(ValueError):
        detector.set_target_buoy_color('purple')


def test_buoys_still_found_in_murky_water():
    img = sb.water()
    sb.buoy(img, (140, 220), 45, sb.RED)
    sb.buoy(img, (330, 230), 40, sb.YELLOW)       # yellow drifts towards green
    sb.buoy(img, (510, 250), 35, sb.GREEN)
    found = detect(sb.underwater(img, strength=0.5))
    assert abs(found['buoy'].center[0] - 140) < 6
    assert abs(found['yellow_buoy'].center[0] - 330) < 6
    assert abs(found['green_buoy'].center[0] - 510) < 6


def test_buoy_range_from_its_size():
    img = sb.water()
    sb.buoy(img, (320, 240), 50, sb.RED)          # about 100 px wide
    found = detect(img)
    expected = 620.5 * 0.20 / found['buoy'].bbox[2]
    assert found['buoy'].range_m == pytest.approx(expected, rel=1e-6)
    assert 1.0 < found['buoy'].range_m < 1.5


def test_red_buoy_is_not_a_torpedo_board_even_with_a_highlight():
    img = sb.water()
    sb.buoy(img, (320, 240), 60, sb.RED)          # the white highlight looks like a hole
    found = names(img)
    assert 'buoy' in found and 'torpedo_target' not in found


def test_square_red_board_is_not_a_buoy():
    img = sb.water()
    cv2.rectangle(img, (220, 140), (420, 340), sb.RED, -1)
    assert 'red_buoy' not in names(img)
    assert 'torpedo_target' in names(img, torpedo={'require_hole': False})


# ------------------------------------------------------------------- gate --
def test_gate_from_two_posts():
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380)
    gate = detect(img)['gate']
    assert gate.kind == 'posts'
    assert abs(gate.center[0] - 315) < 5          # half way between the posts
    assert gate.confidence >= 0.55


def test_gate_from_one_hollow_frame():
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380, top_bar=True)
    gate = detect(img)['gate']
    assert gate.kind == 'frame'
    assert abs(gate.center[0] - 315) < 5


def test_one_post_alone_is_not_a_gate():
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380)
    img[:, 400:] = sb.water()[:, 400:]              # remove the right post
    assert 'gate' not in names(img)


def test_posts_of_very_different_height_are_not_a_gate():
    img = sb.water()
    cv2.rectangle(img, (150, 100), (164, 380), sb.ORANGE, -1)
    cv2.rectangle(img, (466, 330), (480, 380), sb.ORANGE, -1)
    assert 'gate' not in names(img)


# ------------------------------------------------------------------- path --
@pytest.mark.parametrize('angle', [0.0, 25.0, -30.0, 60.0])
def test_path_angle(angle):
    img = sb.water()
    sb.path(img, (320, 300), 260, 40, angle)
    path = detect(img)['orange_path']
    assert math.degrees(path.angle_rad) == pytest.approx(angle, abs=3.0)


def test_path_seen_through_the_gate_is_still_found():
    img = sb.water()
    sb.gate(img, 40, 620, 60, 460)
    sb.path(img, (320, 400), 150, 30, 10)
    found = detect(img)
    assert 'gate' in found and 'orange_path' in found
    assert abs(found['orange_path'].center[0] - 320) < 25


def test_gate_posts_are_not_reported_as_path():
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380)
    assert 'orange_path' not in names(img)


# ---------------------------------------------------------------- torpedo --
def test_torpedo_board_with_cut_out():
    img = sb.water()
    sb.torpedo_board(img, 180, 120, 280, 220)
    board = detect(img)['torpedo_target']
    assert board.kind == 'hole'
    assert abs(board.center[0] - 320) < 5 and abs(board.center[1] - 230) < 5
    assert board.range_m == pytest.approx(620.5 * 1.8 / board.bbox[2], rel=1e-6)


def test_plain_red_rectangle_is_not_the_board_by_default():
    img = sb.water()
    sb.torpedo_board(img, 180, 120, 280, 220, hole=False)   # like a red shirt or box
    assert 'torpedo_target' not in names(img)
    assert 'torpedo_target' in names(img, torpedo={'require_hole': False})


def test_dull_red_is_not_the_board():
    img = sb.water()
    sb.torpedo_board(img, 180, 120, 280, 220, color=(60, 60, 120))   # brick/maroon cloth
    assert 'torpedo_target' not in names(img)
    loose = {'min_mean_saturation': 0,
             'colors': [{'lo': [0, 80, 50], 'hi': [8, 255, 255]},
                        {'lo': [165, 80, 50], 'hi': [179, 255, 255]}]}
    assert 'torpedo_target' in names(img, torpedo=loose)


def test_face_is_not_a_buoy():
    img = sb.room()
    sb.buoy(img, (320, 200), 45, (140, 170, 220))   # round, skin coloured
    assert ClassicalDetector().detect(img) == []


# -------------------------------------------------------------------- bin --
def test_bin_with_the_wanted_marker():
    img = sb.water()
    sb.bin_with_marker(img, 220, 150, 180, 'X')
    found = detect(img)
    assert found['bin'].marker == 'X'
    assert found['bin'].confidence >= 0.9
    # the red X must not be taken for a buoy or a torpedo board
    assert not {'buoy', 'red_buoy', 'torpedo_target'} & set(found)


def test_bin_with_the_wrong_marker_gets_another_name():
    img = sb.water()
    sb.bin_with_marker(img, 220, 150, 180, 'O')
    found = detect(img)
    assert 'bin' not in found
    assert found['bin_other_marker'].marker == 'O'
    assert 'red_buoy' not in found                 # the red O ring is not a buoy
    assert 'bin' in names(img, bin={'target_marker': ''})


def test_bin_without_readable_marker_is_ignored_by_default():
    img = sb.water()
    sb.bin_with_marker(img, 220, 150, 180, marker='none')
    assert 'bin' not in names(img)
    found = detect(img, bin={'require_marker': False})
    assert found['bin'].confidence == pytest.approx(0.60)


# ------------------------------------------- things seen in a lab/room --
@pytest.mark.parametrize('shirt', [(215, 215, 215), (150, 150, 150)])
def test_person_is_not_a_bin(shirt):
    img = sb.room()
    sb.person(img, 280, 60, shirt=shirt)          # skin is reddish, but not red tape
    assert ClassicalDetector().detect(img) == []


@pytest.mark.parametrize('color', [(70, 120, 175), (90, 140, 200)])
def test_wooden_table_is_not_gate_or_path(color):
    img = sb.room()
    sb.wooden_table(img, 120, 260, 400, 60, color=color)
    assert not {'gate', 'orange_path'} & names(img)


def test_big_orange_area_is_not_a_path():
    img = sb.room()
    cv2.rectangle(img, (0, 120), (640, 480), sb.ORANGE, -1)   # orange floor/wall
    assert 'orange_path' not in names(img)


def test_orange_tape_in_a_room_is_still_a_path():
    img = sb.room()
    sb.path(img, (320, 330), 260, 40, 20)
    assert 'orange_path' in names(img)


def test_bin_still_found_next_to_a_person():
    img = sb.water()                               # pool-blue background
    sb.person(img, 40, 60)
    sb.bin_with_marker(img, 360, 200, 170, 'X')
    found = detect(img)
    assert found['bin'].marker == 'X'
    assert abs(found['bin'].center[0] - 445) < 15


def test_frame_with_no_white_pixels_does_not_crash():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:] = (200, 40, 0)                          # strong blue, nothing grey/white
    assert ClassicalDetector().detect(img) == []


# ----------------------------------------------------------- whole frame --
def test_empty_water_gives_nothing():
    assert ClassicalDetector().detect(sb.water()) == []


def test_results_are_in_original_image_pixels():
    img = sb.water(1280, 960)
    sb.buoy(img, (400, 300), 80, sb.RED)
    found = detect(img)                               # processed at 640 px wide
    assert abs(found['buoy'].center[0] - 400) < 8
    assert abs(found['buoy'].center[1] - 300) < 8
    assert 140 < found['buoy'].bbox[2] < 180


def test_mixed_scene():
    img = sb.water()
    sb.buoy(img, (110, 110), 40, sb.RED)
    sb.torpedo_board(img, 300, 150, 250, 200)
    sb.gate(img, 40, 620, 60, 460)
    sb.path(img, (320, 420), 150, 30, 10)
    assert {'buoy', 'red_buoy', 'gate', 'orange_path', 'torpedo_target'} <= names(img)


def test_disabled_detectors_are_skipped():
    img = sb.water()
    sb.buoy(img, (320, 240), 45, sb.RED)
    assert names(img, buoy={'enabled': False}) == set()


def test_annotate_draws_on_a_copy():
    img = sb.water()
    sb.path(img, (320, 300), 200, 30, 20)
    dets = ClassicalDetector().detect(img)
    out = annotate(img, dets, fps=12.0)
    assert out.shape == img.shape and not np.array_equal(out, img)


# --------------------------------------------------------------- tracker --
def _det(u=100.0, name='buoy'):
    return Detection(name, 0.9, (int(u) - 10, 90, 20, 20), (u, 100.0))


def test_tracker_jump_starts_a_new_track():
    tracker = DetectionTracker(window=4, min_hits=3, smoothing=0.0, max_jump_fraction=0.25)
    size = (640, 480)                                   # diagonal 800 px, limit 200 px
    tracker.update([_det(100.0)], size)
    tracker.update([_det(110.0)], size)
    assert len(tracker.update([_det(120.0)], size)) == 1   # 3 hits close together
    assert tracker.update([_det(500.0)], size) == []        # jumped 380 px: new object
    tracker.update([_det(505.0)], size)
    assert len(tracker.update([_det(510.0)], size)) == 1


def test_tracker_ignores_two_blobs_taking_turns():
    tracker = DetectionTracker(window=4, min_hits=3, smoothing=0.0, max_jump_fraction=0.25)
    size = (640, 480)
    out = [tracker.update([_det(u)], size) for u in (80.0, 560.0, 80.0, 560.0, 80.0, 560.0)]
    assert all(o == [] for o in out)


def test_tracker_needs_two_of_three_frames():
    tracker = DetectionTracker(window=3, min_hits=2, smoothing=0.0)
    assert tracker.update([_det()]) == []             # first sighting: wait
    assert len(tracker.update([_det()])) == 1          # second: publish
    assert tracker.update([]) == []                    # missing now: not published
    assert len(tracker.update([_det()])) == 1          # 2 of last 3 frames


def test_tracker_ignores_a_one_frame_flicker():
    tracker = DetectionTracker(window=3, min_hits=2)
    assert tracker.update([_det()]) == []
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    assert tracker.update([_det()]) == []


def test_tracker_smooths_the_centre():
    tracker = DetectionTracker(window=3, min_hits=1, smoothing=0.5)
    tracker.update([_det(100.0)])
    out = tracker.update([_det(200.0)])
    assert out[0].center[0] == pytest.approx(150.0)


# ---------------------------------------------------------------- config --
def test_yaml_files_load():
    pool = load_config(POOL_YAML)
    sim = load_config(SIM_YAML)
    assert pool['class_names']['torpedo'] == 'torpedo_target'
    assert sim['gate']['colors'][0]['lo'][0] == 135     # magenta gate in Gazebo
    assert sim['torpedo']['require_hole'] is True


def test_pool_yaml_matches_the_built_in_defaults():
    # the YAML documents the defaults; they must not drift apart
    assert load_config(POOL_YAML) == load_config(None)


def test_bad_hsv_value_is_rejected(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('classical_vision:\n  gate:\n    colors:\n'
                   '      - {lo: [0, 0, 0], hi: [200, 255, 255]}\n')
    with pytest.raises(ValueError):
        load_config(str(bad))
    with pytest.raises(ValueError):
        ClassicalDetector(deep_merge(DEFAULT_CONFIG, {'buoy': {'target_color': 'blue'}}))


# ------------------------------------------------------ Gazebo colours --
def _sdf_bgr(r, g, b):
    """Colour from the .sdf file (0..1 RGB) as an 8-bit BGR pixel."""
    return tuple(int(round(255 * c ** (1 / 2.2))) for c in (b, g, r))


def test_sim_profile_on_gazebo_colours():
    cfg = load_config(SIM_YAML)
    img = np.full((480, 640, 3), (90, 70, 40), dtype=np.uint8)
    magenta, green = _sdf_bgr(0.85, 0.02, 0.7), _sdf_bgr(0.1, 0.85, 0.08)
    sb.gate(img, 30, 250, 60, 420, thickness=10, color=magenta, top_bar=True)
    cv2.rectangle(img, (330, 80), (560, 280), green, 14)        # hollow torpedo frame
    sb.buoy(img, (420, 380), 35, _sdf_bgr(0.02, 0.9, 0.05))     # green buoy
    sb.buoy(img, (590, 400), 30, _sdf_bgr(0.95, 0.02, 0.02))    # red buoy
    found = {d.class_name: d for d in ClassicalDetector(cfg).detect(img)}
    assert {'gate', 'torpedo_target', 'green_buoy', 'red_buoy', 'buoy'} <= set(found)
    assert abs(found['torpedo_target'].center[0] - 445) < 6
    assert abs(found['green_buoy'].center[0] - 420) < 6        # not the frame


# ------------------------------------------- only the current task's object --
def _everything_scene():
    img = sb.water()
    sb.buoy(img, (90, 90), 35, sb.RED)
    sb.gate(img, 20, 620, 20, 460)
    sb.torpedo_board(img, 360, 60, 220, 160)
    sb.bin_with_marker(img, 200, 260, 150, 'X')
    return img


def test_all_objects_found_when_no_task_is_set():
    assert {'buoy', 'gate', 'torpedo_target', 'bin'} <= names(_everything_scene())


@pytest.mark.parametrize('task, expected', [
    ('bin', {'bin'}),
    ('dropper_full', {'bin'}),                       # mission sequencer's /vision/mode
    ('torpedo_target', {'torpedo_target'}),          # BT planner's target_class
    ('buoy', {'buoy', 'red_buoy'}),
    ('gate', {'gate'}),
    ('none', set()),
])
def test_only_the_current_task_is_detected(task, expected):
    detector = ClassicalDetector()
    detector.set_active_targets(task)
    assert {d.class_name for d in detector.detect(_everything_scene())} == expected


def test_path_only_still_ignores_gate_posts():
    img = sb.water()
    sb.gate(img, 150, 480, 100, 380)
    detector = ClassicalDetector()
    detector.set_active_targets('path')
    assert detector.detect(img) == []


def test_parse_active_targets():
    from auv_vision.classical_detectors import parse_active_targets
    assert parse_active_targets('all') is None
    assert parse_active_targets('') is None
    assert parse_active_targets('octagon_scan') is None
    assert parse_active_targets('path_and_buoy_scan') == {'path', 'buoy'}
    assert parse_active_targets('Buoy, gate') == {'buoy', 'gate'}
    assert parse_active_targets('orange_path') == {'path'}
    with pytest.raises(ValueError):
        parse_active_targets('submarine')

"""Tests for the offline runner and the non-GUI parts of hsv_tuner."""

import csv
import os

from auv_vision import classical_vision_offline, hsv_tuner
from auv_vision.classical_config import load_config
import cv2
import numpy as np
import pytest
import scene_builder as sb


def _buoy_image():
    img = sb.water()
    sb.buoy(img, (320, 240), 45, sb.RED)
    return img


def test_offline_runner_on_a_folder(tmp_path):
    frames = tmp_path / 'frames'
    frames.mkdir()
    for i in range(3):
        cv2.imwrite(str(frames / f'img_{i}.png'), _buoy_image())
    out = tmp_path / 'out'
    counts, n, fps = classical_vision_offline.run(str(frames), out_dir=str(out))
    assert n == 3 and fps > 0
    assert counts['buoy'] == 1                    # frames 1-2 wait for confirmation (3 of 4)
    rows = list(csv.DictReader(open(out / 'detections.csv')))
    assert {r['class_name'] for r in rows} >= {'buoy', 'red_buoy'}
    assert (out / 'img_2_det.png').exists()


def test_offline_runner_on_a_video(tmp_path):
    video = str(tmp_path / 'clip.avi')
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 480))
    if not writer.isOpened():
        pytest.skip('this OpenCV build cannot write video')
    for _ in range(5):
        writer.write(_buoy_image())
    writer.release()
    out = tmp_path / 'out'
    assert classical_vision_offline.main([video, '--out', str(out), '--no-tracking']) == 0
    assert (out / 'annotated.mp4').exists() or (out / 'detections.csv').exists()


def test_offline_runner_saves_raw_frames(tmp_path):
    frames = tmp_path / 'frames'
    frames.mkdir()
    for i in range(4):
        cv2.imwrite(str(frames / f'img_{i}.png'), _buoy_image())
    out = tmp_path / 'out'
    classical_vision_offline.run(str(frames), out_dir=str(out), save_raw_every=2)
    assert sorted(p.name for p in (out / 'raw').iterdir()) == ['img_0.jpg', 'img_2.jpg']


def test_offline_runner_reports_missing_input(tmp_path):
    assert classical_vision_offline.main([str(tmp_path / 'nothing.mp4')]) == 1


def test_tuner_lists_and_edits_every_range():
    cfg = load_config(None)
    entries = hsv_tuner.range_entries(cfg)
    labels = [e[0] for e in entries]
    assert labels[0] == 'buoy red #1' and 'buoy red #2' in labels
    assert 'gate #1' in labels and 'torpedo #2' in labels
    gate = entries[labels.index('gate #1')]
    hsv_tuner.set_values(gate, [10, 100, 60, 25, 255, 250])
    assert cfg['gate']['colors'][0] == {'lo': [10, 100, 60], 'hi': [25, 255, 250]}
    assert hsv_tuner.get_values(gate) == [10, 100, 60, 25, 255, 250]


def test_tuner_click_sets_a_range_around_the_colour():
    patch = np.zeros((9, 9, 3), dtype=np.uint8)
    patch[:] = (14, 230, 200)                   # orange tape
    patch[0, 0] = (90, 30, 30)                  # one odd pixel is ignored
    assert hsv_tuner.range_from_patch(patch) == [6, 160, 120, 22, 255, 255]
    patch[:] = (2, 200, 150)                    # red near H = 0
    assert hsv_tuner.range_from_patch(patch)[0] == 0


def test_tuner_saves_next_to_the_original(tmp_path):
    assert hsv_tuner.default_out_path('/x/classical_vision.yaml') == \
        '/x/classical_vision.tuned.yaml'
    cfg = load_config(None)
    hsv_tuner.set_values(hsv_tuner.range_entries(cfg)[0], [1, 2, 3, 4, 5, 6])
    path = str(tmp_path / 'tuned.yaml')
    hsv_tuner.save_config(cfg, path)
    again = load_config(path)
    assert again['buoy']['colors']['red'][0] == {'lo': [1, 2, 3], 'hi': [4, 5, 6]}


def test_tuner_picture_is_frame_plus_mask():
    cfg = load_config(None)
    picture = hsv_tuner.render(cfg, _buoy_image(), hsv_tuner.range_entries(cfg)[0])
    assert picture.shape == (480, 1280, 3)
    mask_side = picture[:, 640:, 0]
    assert mask_side[240, 320] == 255             # the red buoy is white in the mask


def test_frame_source_errors(tmp_path):
    from auv_vision.frame_source import FrameSource
    with pytest.raises(FileNotFoundError):
        FrameSource(str(tmp_path / 'missing.png'))
    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        FrameSource(str(empty))
    assert os.path.isdir(empty)

"""Tune the HSV colour ranges of the classical detector with sliders.

Usage::

    ros2 run auv_vision hsv_tuner pool_run.mp4 --config classical_vision.yaml
    ros2 run auv_vision hsv_tuner snapshot.png
    ros2 run auv_vision hsv_tuner 0            # live USB camera

The window shows the frame with the detections on the left and the mask of
the selected colour range on the right (white = inside the range).
Move the sliders until only the object is white.

Mouse:
    click     on the object in the LEFT picture: the selected range is set
              around that colour (then fine-tune with the sliders)

Keys:
    n / p     next / previous colour range (buoy red, buoy yellow, gate, ...)
    space     pause / play a video
    .         one frame forward (while paused)
    s         save to the --out file (default: <config>.tuned.yaml)
    q / Esc   quit

Needs a screen (it opens an OpenCV window). Copy the saved values into
config/classical_vision.yaml when you are happy with them.
"""

import argparse
import os
import sys

import cv2
import numpy as np

from auv_vision.classical_config import load_config, save_config
from auv_vision.classical_detectors import (ClassicalDetector, annotate, color_mask, preprocess,
                                            resize_for_processing)
from auv_vision.frame_source import FrameSource

WINDOW = 'hsv_tuner'
SLIDERS = (('H lo', 179), ('S lo', 255), ('V lo', 255), ('H hi', 179), ('S hi', 255),
           ('V hi', 255))


def range_entries(cfg):
    """List every HSV range as (label, list-it-lives-in, index)."""
    entries = []
    for color, ranges in cfg['buoy']['colors'].items():
        for i in range(len(ranges)):
            entries.append((f'buoy {color} #{i + 1}', ranges, i))
    for key in ('gate', 'path', 'torpedo'):
        ranges = cfg[key]['colors']
        for i in range(len(ranges)):
            entries.append((f'{key} #{i + 1}', ranges, i))
    return entries


def get_values(entry):
    """Return [H lo, S lo, V lo, H hi, S hi, V hi] of one entry."""
    _, ranges, i = entry
    return list(ranges[i]['lo']) + list(ranges[i]['hi'])


def set_values(entry, values):
    """Write [H lo, S lo, V lo, H hi, S hi, V hi] into the config."""
    _, ranges, i = entry
    values = [int(v) for v in values]
    ranges[i]['lo'] = values[:3]
    ranges[i]['hi'] = values[3:]


def range_from_patch(hsv_patch, hue_margin=8, sat_margin=70, val_margin=80):
    """Suggest [H lo, S lo, V lo, H hi, S hi, V hi] around a clicked colour.

    Uses the median of the patch so one odd pixel does not matter. Red near
    H = 0/179 cannot be one range: the side the click is on is used.
    """
    pixels = np.asarray(hsv_patch).reshape(-1, 3)
    h, s, v = (int(np.median(pixels[:, i])) for i in range(3))
    return [max(0, h - hue_margin), max(0, s - sat_margin), max(0, v - val_margin),
            min(179, h + hue_margin), 255, 255]


def default_out_path(config_path):
    """``foo.yaml`` -> ``foo.tuned.yaml`` (never overwrite the original)."""
    if not config_path:
        return 'classical_vision.tuned.yaml'
    root, ext = os.path.splitext(config_path)
    return f'{root}.tuned{ext or ".yaml"}'


def render(cfg, frame, entry):
    """Return the side-by-side picture: detections | mask of ``entry``."""
    detector = ClassicalDetector(cfg)
    small, _ = resize_for_processing(frame, int(cfg['process_width']))
    hsv = cv2.cvtColor(preprocess(small, cfg), cv2.COLOR_BGR2HSV)
    _, ranges, i = entry
    mask = color_mask(hsv, [ranges[i]], cfg['morph_kernel'])
    left = annotate(small, [_shrink(d, small, frame) for d in detector.detect(frame)])
    right = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cv2.putText(right, entry[0], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return np.hstack([left, right])


def _shrink(det, small, frame):
    scale = small.shape[1] / float(frame.shape[1])
    x, y, w, h = (int(v * scale) for v in det.bbox)
    det.bbox = (x, y, w, h)
    det.center = (det.center[0] * scale, det.center[1] * scale)
    return det


def main(argv=None):
    """Open the tuner window."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='video file, image, folder of images or camera index')
    parser.add_argument('--config', default=None, help='YAML to start from')
    parser.add_argument('--out', default=None, help='where "s" saves (default: *.tuned.yaml)')
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_path = args.out or default_out_path(args.config)
    entries = range_entries(cfg)
    try:
        source = FrameSource(args.source)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    frames = iter(source)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    for name, top in SLIDERS:
        cv2.createTrackbar(name, WINDOW, 0, top, lambda _v: None)

    def load_sliders(entry):
        for (name, _), value in zip(SLIDERS, get_values(entry)):
            cv2.setTrackbarPos(name, WINDOW, int(value))

    current = 0
    load_sliders(entries[current])
    state = {'hsv': None}

    def on_click(event, x, y, _flags, _param):
        hsv = state['hsv']
        if event != cv2.EVENT_LBUTTONDOWN or hsv is None:
            return
        if x >= hsv.shape[1] or y >= hsv.shape[0]:
            return                               # clicked on the mask side
        patch = hsv[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
        values = range_from_patch(patch)
        set_values(entries[current], values)
        load_sliders(entries[current])
        print(f'{entries[current][0]}: lo {values[:3]} hi {values[3:]}')

    cv2.setMouseCallback(WINDOW, on_click)
    paused = not source.is_video
    frame = None
    step = True
    while True:
        if step or not paused:
            try:
                _, new_frame = next(frames)
                frame = new_frame
            except StopIteration:
                paused = True
            step = False
        if frame is None:
            print('error: no frames', file=sys.stderr)
            return 1
        set_values(entries[current], [cv2.getTrackbarPos(n, WINDOW) for n, _ in SLIDERS])
        small, _ = resize_for_processing(frame, int(cfg['process_width']))
        state['hsv'] = cv2.cvtColor(preprocess(small, cfg), cv2.COLOR_BGR2HSV)
        cv2.imshow(WINDOW, render(cfg, frame, entries[current]))
        key = cv2.waitKey(30 if not paused else 60) & 0xFF
        if key in (ord('q'), 27):
            break
        if key in (ord('n'), ord('p')):
            current = (current + (1 if key == ord('n') else -1)) % len(entries)
            load_sliders(entries[current])
        elif key == ord(' '):
            paused = not paused
        elif key == ord('.'):
            step = True
        elif key == ord('s'):
            save_config(cfg, out_path)
            print(f'saved {out_path}')
    source.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == '__main__':
    sys.exit(main())

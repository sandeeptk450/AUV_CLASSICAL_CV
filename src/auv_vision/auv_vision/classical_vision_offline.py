"""Run the classical detector on recorded footage, without ROS.

Examples::

    ros2 run auv_vision classical_vision_offline pool_run.mp4 --out results/
    ros2 run auv_vision classical_vision_offline snapshots/ --config my_tuned.yaml
    python3 -m auv_vision.classical_vision_offline 0 --show      # live camera

It writes an annotated copy (video or images) and detections.csv, then
prints how often each object was found and the average speed.
"""

import argparse
import csv
import math
import os
import sys
import time
from collections import Counter

import cv2

from auv_vision.classical_config import load_config
from auv_vision.classical_detectors import ClassicalDetector, annotate
from auv_vision.frame_source import FrameSource

CSV_FIELDS = ('frame', 'class_name', 'confidence', 'u', 'v', 'x', 'y', 'w', 'h',
              'area_px', 'range_m', 'angle_deg', 'marker')


def run(source, config=None, out_dir='classical_vision_out', tracking=True, show=False,
        max_frames=0, save_annotated=True, save_raw_every=0):
    """Process ``source`` and return (per-class Counter, frames, mean FPS)."""
    detector = ClassicalDetector(load_config(config))
    frames = FrameSource(source)
    os.makedirs(out_dir, exist_ok=True)
    counts = Counter()
    writer = None
    n = 0
    total_time = 0.0
    with open(os.path.join(out_dir, 'detections.csv'), 'w', newline='') as handle:
        table = csv.writer(handle)
        table.writerow(CSV_FIELDS)
        for name, frame in frames:
            start = time.perf_counter()
            detections = detector.process(frame) if tracking else detector.detect(frame)
            total_time += time.perf_counter() - start
            n += 1
            if save_raw_every and (n - 1) % save_raw_every == 0:
                raw_dir = os.path.join(out_dir, 'raw')
                os.makedirs(raw_dir, exist_ok=True)
                cv2.imwrite(os.path.join(raw_dir, f'{name}.jpg'), frame)
            for det in detections:
                counts[det.class_name] += 1
                x, y, w, h = det.bbox
                table.writerow((name, det.class_name, f'{det.confidence:.3f}',
                                f'{det.center[0]:.1f}', f'{det.center[1]:.1f}', x, y, w, h,
                                f'{det.area:.0f}', f'{det.range_m:.2f}',
                                f'{math.degrees(det.angle_rad):.1f}', det.marker))
            drawn = annotate(frame, detections, n / total_time if total_time else None)
            if save_annotated:
                if frames.is_video:
                    if writer is None:
                        height, width = drawn.shape[:2]
                        writer = cv2.VideoWriter(os.path.join(out_dir, 'annotated.mp4'),
                                                 cv2.VideoWriter_fourcc(*'mp4v'),
                                                 frames.fps(), (width, height))
                    writer.write(drawn)
                else:
                    cv2.imwrite(os.path.join(out_dir, f'{name}_det.png'), drawn)
            if show:
                cv2.imshow('classical_vision_offline', drawn)
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
            if max_frames and n >= max_frames:
                break
    frames.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    return counts, n, (n / total_time if total_time else 0.0)


def main(argv=None):
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', help='video file, image, folder of images or camera index')
    parser.add_argument('--config', default=None, help='YAML file (default: built-in values)')
    parser.add_argument('--out', default='classical_vision_out', help='output folder')
    parser.add_argument('--no-tracking', action='store_true',
                        help='judge every frame on its own (no 2-of-3 filter)')
    parser.add_argument('--show', action='store_true', help='show a live window')
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--no-save', action='store_true', help='do not write annotated output')
    parser.add_argument('--save-raw-every', type=int, default=0, metavar='N',
                        help='also save every Nth camera frame unmarked to OUT/raw/ '
                             '(for tuning colours later)')
    args = parser.parse_args(argv)
    try:
        counts, frames, fps = run(args.source, args.config, args.out, not args.no_tracking,
                                  args.show, args.max_frames, not args.no_save,
                                  args.save_raw_every)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(f'{frames} frames, {fps:.1f} frames/s on this computer')
    for name, count in sorted(counts.items()):
        print(f'  {name:20s} found in {count:5d} frames ({100.0 * count / max(frames, 1):.0f}%)')
    print(f'results in {os.path.abspath(args.out)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())

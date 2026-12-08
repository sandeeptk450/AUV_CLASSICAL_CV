"""Redraw docs/classical_vision_demo.jpg (drawn test scenes, not pool footage).

Run from the repository root:  python3 docs/make_demo_image.py
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'auv_vision'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'auv_vision', 'test'))

import scene_builder as sb  # noqa: E402
from auv_vision.classical_config import load_config  # noqa: E402
from auv_vision.classical_detectors import ClassicalDetector, annotate  # noqa: E402

SIM_YAML = os.path.join(ROOT, 'src', 'auv_vision', 'config', 'classical_vision_sim.yaml')


def panel(img, cfg, title):
    out = annotate(img, ClassicalDetector(cfg).detect(img))
    cv2.rectangle(out, (0, 452), (640, 480), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 472), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                cv2.LINE_AA)
    return out


def sdf(r, g, b):
    return tuple(int(round(255 * c ** (1 / 2.2))) for c in (b, g, r))


def main():
    a = sb.water()
    sb.buoy(a, (110, 110), 40, sb.RED)
    sb.torpedo_board(a, 300, 140, 250, 190)
    sb.gate(a, 40, 620, 40, 440)
    sb.path(a, (330, 400), 130, 28, 15)

    b = sb.water()
    sb.buoy(b, (140, 220), 45, sb.RED)
    sb.buoy(b, (330, 230), 40, sb.YELLOW)
    sb.buoy(b, (510, 250), 35, sb.GREEN)
    b = sb.underwater(b, 0.5)

    c = np.full((480, 640, 3), (90, 70, 40), np.uint8)
    sb.gate(c, 30, 250, 60, 420, 10, sdf(0.85, 0.02, 0.7), True)
    cv2.rectangle(c, (330, 80), (560, 280), sdf(0.1, 0.85, 0.08), 14)
    sb.buoy(c, (420, 380), 35, sdf(0.02, 0.9, 0.05))
    sb.buoy(c, (590, 400), 30, sdf(0.95, 0.02, 0.02))

    d = sb.water()
    sb.bin_with_marker(d, 90, 140, 170, 'X')
    sb.bin_with_marker(d, 370, 140, 170, 'O')
    sb.path(d, (320, 410), 140, 30, -35)

    grid = np.vstack([
        np.hstack([panel(a, None, 'pool settings: buoy, gate posts, torpedo board, path'),
                   panel(b, None, 'pool settings: three buoys in murky water')]),
        np.hstack([panel(c, load_config(SIM_YAML),
                         'sim settings: Gazebo colours (magenta gate, green frame)'),
                   panel(d, None, 'pool settings: bins X (wanted) and O, path turning right')]),
    ])
    cv2.imwrite(os.path.join(ROOT, 'docs', 'classical_vision_demo.jpg'), grid,
                [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == '__main__':
    main()

"""Draw simple fake pool scenes for the classical vision tests.

Nothing here is used on the vehicle. Colours are BGR.
"""

import math

import cv2
import numpy as np

RED = (30, 30, 215)
ORANGE = (0, 120, 255)
YELLOW = (30, 215, 225)
GREEN = (40, 190, 40)
WHITE = (235, 235, 235)


def water(width=640, height=480, seed=0):
    """Blue-green water with a soft vertical gradient and a little noise."""
    rng = np.random.RandomState(seed)   # works on old NumPy too (Jetson)
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[..., 0] = 150 - 40 * rows      # B
    img[..., 1] = 110 - 30 * rows      # G
    img[..., 2] = 40 - 10 * rows       # R
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def buoy(img, center, radius, color):
    """Shaded ball with a small white highlight."""
    cx, cy = center
    for r in range(radius, 0, -1):
        shade = 0.65 + 0.35 * (1 - r / radius)
        cv2.circle(img, (cx, cy), r, tuple(int(c * shade) for c in color), -1)
    cv2.circle(img, (cx - radius // 3, cy - radius // 3), max(2, radius // 6), (250, 250, 250), -1)
    return img


def gate(img, left_x, right_x, top_y, bottom_y, thickness=14, color=ORANGE, top_bar=False):
    """Two vertical posts, optionally joined by a top bar."""
    cv2.rectangle(img, (left_x, top_y), (left_x + thickness, bottom_y), color, -1)
    cv2.rectangle(img, (right_x - thickness, top_y), (right_x, bottom_y), color, -1)
    if top_bar:
        cv2.rectangle(img, (left_x, top_y), (right_x, top_y + thickness), color, -1)
    return img


def path(img, center, length, width, angle_deg, color=ORANGE):
    """A solid strip. angle_deg 0 = pointing up the image, + = leaning left."""
    a = math.radians(angle_deg)
    direction = np.array([-math.sin(a), -math.cos(a)])
    normal = np.array([direction[1], -direction[0]])
    c = np.array(center, dtype=np.float64)
    pts = np.array([c + direction * length / 2 + normal * width / 2,
                    c + direction * length / 2 - normal * width / 2,
                    c - direction * length / 2 - normal * width / 2,
                    c - direction * length / 2 + normal * width / 2], dtype=np.int32)
    cv2.fillConvexPoly(img, pts, color)
    return img


def torpedo_board(img, x, y, w, h, color=RED, hole=True):
    """A coloured board with a round cut-out that shows the water behind."""
    behind = img[y:y + h, x:x + w].copy()
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    if hole:
        mask = np.zeros(behind.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (w // 2, h // 2), min(w, h) // 4, 255, -1)
        region = img[y:y + h, x:x + w]
        region[mask > 0] = behind[mask > 0]
    return img


def bin_with_marker(img, x, y, size, marker='X'):
    """White square bin with a red X or O on it."""
    cv2.rectangle(img, (x, y), (x + size, y + size), WHITE, -1)
    c = (x + size // 2, y + size // 2)
    t = max(4, size // 12)
    if marker == 'X':
        d = int(size * 0.3)
        cv2.line(img, (c[0] - d, c[1] - d), (c[0] + d, c[1] + d), (20, 20, 220), t)
        cv2.line(img, (c[0] - d, c[1] + d), (c[0] + d, c[1] - d), (20, 20, 220), t)
    elif marker == 'O':
        cv2.circle(img, c, int(size * 0.28), (20, 20, 220), t)
    return img


def underwater(img, strength=1.0, seed=1):
    """Fake underwater look: red fades, blue-green haze, blur and noise."""
    rng = np.random.RandomState(seed)
    out = img.astype(np.float32)
    out[..., 2] *= 1.0 - 0.45 * strength       # red is absorbed first
    out[..., 1] *= 1.0 - 0.10 * strength
    haze = np.array([120, 100, 30], dtype=np.float32)
    out = out * (1 - 0.25 * strength) + haze * 0.25 * strength
    out += rng.normal(0, 4 * strength, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (5, 5), 0)


def room(width=640, height=480):
    """Plain indoor background: grey-beige wall over a darker floor."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (170, 180, 185)
    img[int(height * 0.6):] = (95, 100, 105)
    return img


def wooden_table(img, x, y, w, h, color=(70, 120, 175), seed=2):
    """A wooden table top (dull orange-brown) with darker grain lines."""
    rng = np.random.RandomState(seed)
    cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
    for _ in range(max(3, h // 6)):
        gy = int(rng.randint(y, y + h))
        dark = tuple(int(c * 0.8) for c in color)
        cv2.line(img, (x, gy), (x + w, gy + int(rng.randint(-4, 5))), dark, 1)
    cv2.rectangle(img, (x + 10, y + h), (x + 24, y + h + 120), color, -1)       # legs
    cv2.rectangle(img, (x + w - 24, y + h), (x + w - 10, y + h + 120), color, -1)
    return img


def person(img, x, y, shirt=(215, 215, 215)):
    """A standing person: skin head, light shirt, dark trousers."""
    skin = (140, 170, 220)
    cv2.circle(img, (x + 45, y + 30), 28, skin, -1)
    cv2.rectangle(img, (x, y + 60), (x + 90, y + 200), shirt, -1)
    cv2.rectangle(img, (x - 18, y + 65), (x, y + 180), skin, -1)                # arms
    cv2.rectangle(img, (x + 90, y + 65), (x + 108, y + 180), skin, -1)
    cv2.rectangle(img, (x + 5, y + 200), (x + 85, y + 380), (60, 45, 40), -1)
    return img

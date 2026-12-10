"""Classical colour + shape detectors for the SRI Ratnakara AUV (no YOLO).

What happens to one camera frame:

1. The frame is shrunk, white-balanced and blurred, then turned into HSV.
2. One colour mask is made per object (HSV thresholds + open/close).
3. The blobs in each mask are checked for the right SHAPE, because colour
   alone is not enough (a red buoy and a red torpedo board share a colour):

   * buoy     - round and solid
   * gate     - two vertical posts side by side, or one hollow frame
   * path     - a long solid strip; also gives the path angle
   * torpedo  - a big, roughly rectangular board, often with a hole
   * bin      - Pranav's white bin + red X/O detector (bin_detection.py)

4. A small tracker drops one-frame flickers and smooths the numbers.

All pixel values in a ``Detection`` are in ORIGINAL image pixels, so they
can go straight into ``TargetDetection`` for the guidance server.
"""

import math
from collections import deque
import cv2
import numpy as np

from auv_vision.bin_detection import estimate_bin_detection
from auv_vision.classical_config import DEFAULT_CONFIG, deep_merge, validate_config

BUOY_COLORS_BGR = {
    'red': (0, 0, 255),
    'yellow': (0, 255, 255),
    'green': (0, 200, 0),
}


class Detection:
    """One detected object, in original image pixels.

    A plain class (not a dataclass) so it also runs on the Jetson Nano's
    Python 3.6 (JetPack 4).
    """

    FIELDS = ('class_name', 'confidence', 'bbox', 'center', 'range_m', 'angle_rad', 'marker',
              'kind')

    def __init__(self, class_name, confidence, bbox, center, range_m=0.0, angle_rad=0.0,
                 marker='', kind=''):
        """Store the values; bbox is (x, y, w, h), center is (u, v)."""
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox
        self.center = center
        self.range_m = range_m      # 0 = unknown
        self.angle_rad = angle_rad  # path only: + means the path turns LEFT
        self.marker = marker        # bin only: X, O or none
        self.kind = kind            # which rule found it, for the debug image

    def replace(self, **changes):
        """Return a copy with some fields changed."""
        values = {name: getattr(self, name) for name in self.FIELDS}
        values.update(changes)
        return Detection(**values)

    def __eq__(self, other):
        """Compare all fields."""
        return isinstance(other, Detection) and all(
            getattr(self, n) == getattr(other, n) for n in self.FIELDS)

    def __repr__(self):
        """Show all fields."""
        return 'Detection(' + ', '.join(f'{n}={getattr(self, n)!r}' for n in self.FIELDS) + ')'

    @property
    def area(self):
        """Bounding-box area in px (same meaning as the YOLO node)."""
        return float(self.bbox[2] * self.bbox[3])


TARGET_KEYS = ('buoy', 'gate', 'path', 'torpedo', 'bin')

# other words that mean one of the keys (mission task names, class names)
_TARGET_ALIASES = {
    'buoys': 'buoy', 'target': 'buoy', 'red_buoy': 'buoy', 'yellow_buoy': 'buoy',
    'green_buoy': 'buoy',
    'orange_path': 'path', 'marker': 'path',
    'torpedo_target': 'torpedo', 'torpedoes': 'torpedo',
    'bins': 'bin', 'dropper': 'bin', 'bin_drop': 'bin', 'bin_other_marker': 'bin',
}


def parse_active_targets(text):
    """Turn a task description into the set of detectors to run.

    Returns None for "all" (or empty text), otherwise a set of keys from
    TARGET_KEYS. Accepts plain lists ("bin", "buoy,gate"), class names
    ("torpedo_target") and the mission sequencer's /vision/mode strings
    ("path_and_buoy_scan", "dropper_full"). "none" turns every detector off.
    Raises ValueError for a word it does not know.
    """
    text = str(text or '').strip().lower()
    if text in ('', 'all', '*', 'octagon_scan'):
        return None
    if text == 'none':
        return set()
    keys = set()
    for word in text.replace(',', ' ').split():
        for suffix in ('_full', '_scan'):
            if word.endswith(suffix):
                word = word[:-len(suffix)]
        for part in word.split('_and_'):
            key = _TARGET_ALIASES.get(part, part)
            if key == 'octagon':
                return None              # surfacing task: nothing to filter
            if key not in TARGET_KEYS:
                raise ValueError(f'unknown vision target "{part}" '
                                 f'(use {", ".join(TARGET_KEYS)}, all or none)')
            keys.add(key)
    return keys


# --------------------------------------------------------------- helpers ----
def _odd(value):
    value = int(value)
    if value < 3:
        return 0
    return value if value % 2 == 1 else value + 1


def gray_world(frame, max_gain=3.0):
    """Scale B, G, R so their averages match (removes colour cast)."""
    means = frame.reshape(-1, 3).mean(axis=0)
    if np.any(means < 1.0):
        return frame
    gains = np.clip(means.mean() / means, 1.0 / max_gain, max_gain)
    return np.clip(frame.astype(np.float32) * gains, 0, 255).astype(np.uint8)


def resize_for_processing(frame, process_width):
    """Shrink the frame to ``process_width``; return (frame, scale)."""
    height, width = frame.shape[:2]
    if process_width and width > process_width:
        scale = width / float(process_width)
        size = (int(process_width), max(1, int(round(height / scale))))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA), scale
    return frame, 1.0


def preprocess(frame, cfg):
    """White balance, contrast boost and blur, as set in ``preprocess``."""
    pre = cfg['preprocess']
    out = frame
    if pre.get('white_balance'):
        out = gray_world(out, float(pre.get('white_balance_max_gain', 3.0)))
    if pre.get('clahe'):
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        clahe = cv2.createCLAHE(clipLimit=float(pre.get('clahe_clip_limit', 2.0)),
                                tileGridSize=(8, 8))
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    k = _odd(pre.get('blur_kernel', 5))
    if k:
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def color_mask(hsv, ranges, kernel_size=5):
    """Combine several HSV ranges into one cleaned 0/255 mask."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for item in ranges:
        lo = np.array(item['lo'], dtype=np.uint8)
        hi = np.array(item['hi'], dtype=np.uint8)
        mask |= cv2.inRange(hsv, lo, hi)
    k = _odd(kernel_size)
    if k:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _find_contours(mask, mode):
    found = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
    return found[-2], found[-1]          # works on OpenCV 3, 4 and 5


class Blob:
    """Shape numbers for one outer contour of a mask."""

    def __init__(self, contour, mask, hsv=None):
        self.contour = contour
        self.area = float(cv2.contourArea(contour))
        self.bbox = cv2.boundingRect(contour)
        x, y, w, h = self.bbox
        self.center = (x + w / 2.0, y + h / 2.0)
        filled = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(filled, [contour - np.array([[x, y]])], -1, 255, -1)
        inside = cv2.bitwise_and(mask[y:y + h, x:x + w], filled)
        # coloured pixels / area inside the outline (low for rings/frames)
        self.pixel_fill = cv2.countNonZero(inside) / max(self.area, 1.0)
        # average saturation of the coloured pixels: real tape/paint is vivid,
        # wood, skin and cardboard are dull (used to reject them)
        self.mean_sat = 255.0
        if hsv is not None and cv2.countNonZero(inside):
            self.mean_sat = float(cv2.mean(hsv[y:y + h, x:x + w, 1], mask=inside)[0])
        self.frame_fraction = self.area / float(mask.shape[0] * mask.shape[1])
        self.extent = self.area / max(float(w * h), 1.0)
        hull = cv2.convexHull(contour)
        hull_area = float(cv2.contourArea(hull))
        self.solidity = self.area / max(hull_area, 1.0)
        # measured on the convex hull so ragged (noisy) edges do not matter
        perimeter = cv2.arcLength(hull, True)
        self.circularity = 4.0 * math.pi * hull_area / max(perimeter * perimeter, 1.0)
        _, radius = cv2.minEnclosingCircle(contour)
        self.circle_fill = self.area / max(math.pi * radius * radius, 1.0)
        # long axis of the rotated box (direction does not depend on the
        # OpenCV version, unlike minAreaRect's angle)
        box = cv2.boxPoints(cv2.minAreaRect(contour))
        edge_a, edge_b = box[1] - box[0], box[2] - box[1]
        len_a, len_b = float(np.hypot(*edge_a)), float(np.hypot(*edge_b))
        long_edge = edge_a if len_a >= len_b else edge_b
        self.long_side = max(len_a, len_b)
        self.short_side = max(min(len_a, len_b), 1.0)
        self.elongation = self.long_side / self.short_side
        self.rect_fill = self.area / max(self.long_side * self.short_side, 1.0)
        # 0 deg = long axis vertical in the image, 90 deg = horizontal
        self.tilt_deg = math.degrees(math.atan2(abs(long_edge[0]), abs(long_edge[1]) + 1e-9))


def find_blobs(mask, min_area, hsv=None, cfg=None):
    """Return a Blob for every outer contour bigger than ``min_area``.

    With ``cfg``, blobs that are too dull (``min_mean_saturation``) or too
    big (``max_area_fraction`` of the frame, e.g. a table or wall right in
    front of the camera) are dropped.
    """
    contours, _ = _find_contours(mask, cv2.RETR_EXTERNAL)
    blobs = [Blob(c, mask, hsv) for c in contours if cv2.contourArea(c) >= min_area]
    if cfg:
        min_sat = float(cfg.get('min_mean_saturation', 0))
        max_frac = float(cfg.get('max_area_fraction', 1.0))
        blobs = [b for b in blobs if b.mean_sat >= min_sat and b.frame_fraction <= max_frac]
    return blobs


def _inside_any(point, boxes):
    u, v = point
    return any(x <= u <= x + w and y <= v <= y + h for x, y, w, h in boxes)


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


# ------------------------------------------------------------- detectors ----
def detect_buoy(mask, cfg, min_area, exclude_boxes=(), hsv=None):
    """Return (bbox, confidence) of the biggest round solid blob, or None."""
    best = None
    for blob in find_blobs(mask, min_area, hsv, cfg):
        x, y, w, h = blob.bbox
        if max(w, h) / max(min(w, h), 1) > float(cfg['max_aspect']):
            continue
        if (blob.circularity < float(cfg['min_circularity'])
                or blob.circle_fill < float(cfg['min_circle_fill'])
                or blob.pixel_fill < float(cfg['min_pixel_fill'])):
            continue
        if _inside_any(blob.center, exclude_boxes):
            continue
        score = (_clamp01(blob.circularity / 0.88) + _clamp01(blob.circle_fill / 0.85)
                 + _clamp01(blob.pixel_fill)) / 3.0
        confidence = 0.55 + 0.4 * score
        if best is None or blob.area > best[2]:
            best = (blob.bbox, confidence, blob.area)
    return None if best is None else best[:2]


def detect_gate(mask, cfg, min_area, hsv=None):
    """Return (bbox, confidence, kind, member_bboxes) of the gate, or None.

    kind is "frame" when posts and top bar form one hollow blob, or "posts"
    when two separate vertical posts were paired. member_bboxes are the
    boxes of the blobs that make up the gate (so the path detector can skip
    exactly those blobs when gate and path have the same colour).
    """
    blobs = find_blobs(mask, min_area, hsv, cfg)
    candidates = []

    # (a) one hollow frame: both sides filled, middle empty
    for blob in blobs:
        x, y, w, h = blob.bbox
        if w < 10 or h < 10 or not 0.3 <= w / float(h) <= 3.5:
            continue
        roi = mask[y:y + h, x:x + w] > 0
        if roi.mean() > float(cfg['frame_max_pixel_fill']):
            continue
        middle = roi[int(0.3 * h):int(0.7 * h) + 1, int(0.3 * w):int(0.7 * w) + 1]
        if middle.size and middle.mean() > 0.15:
            continue
        side = max(2, int(0.15 * w))
        cover = min(roi[:, :side].any(axis=1).mean(), roi[:, -side:].any(axis=1).mean())
        if cover < float(cfg['frame_min_side_cover']):
            continue
        candidates.append(((x, y, w, h), 0.70 + 0.25 * _clamp01(cover), 'frame',
                           [blob.bbox]))

    # (b) two vertical posts
    posts = [b for b in blobs
             if b.elongation >= float(cfg['post_min_elongation'])
             and b.tilt_deg <= float(cfg['post_max_tilt_deg'])
             and b.pixel_fill >= 0.6]
    for i, first in enumerate(posts):
        for second in posts[i + 1:]:
            x1, y1, w1, h1 = first.bbox
            x2, y2, w2, h2 = second.bbox
            ratio = max(h1, h2) / float(max(min(h1, h2), 1))
            if ratio > float(cfg['pair_max_height_ratio']):
                continue
            overlap = (min(y1 + h1, y2 + h2) - max(y1, y2)) / float(max(min(h1, h2), 1))
            if overlap < float(cfg['pair_min_vertical_overlap']):
                continue
            spacing = abs(first.center[0] - second.center[0]) / (0.5 * (h1 + h2))
            if not float(cfg['pair_min_spacing']) <= spacing <= float(cfg['pair_max_spacing']):
                continue
            left, top = min(x1, x2), min(y1, y2)
            right, bottom = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
            confidence = 0.62 + 0.3 * _clamp01(overlap) / ratio
            candidates.append(((left, top, right - left, bottom - top), confidence, 'posts',
                               [first.bbox, second.bbox]))

    if not candidates:
        return None
    return max(candidates, key=lambda c: c[0][2] * c[0][3])


def path_angle(contour):
    """Angle of a path strip in radians: 0 = straight ahead, + = turns left."""
    vx, vy = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01).flatten()[:2]
    if vy > 0 or (vy == 0 and vx > 0):
        vx, vy = -vx, -vy               # make the vector point up the image
    return math.atan2(-float(vx), -float(vy))


def detect_path(mask, cfg, min_area, exclude_boxes=(), skip_bboxes=(), hsv=None):
    """Return (bbox, confidence, angle_rad) of the biggest strip, or None.

    Blobs whose centre is inside ``exclude_boxes`` (bins) are ignored, and
    so are blobs whose box is exactly one of ``skip_bboxes`` (gate posts).
    """
    best = None
    skip = {tuple(b) for b in skip_bboxes}
    for blob in find_blobs(mask, min_area, hsv, cfg):
        if tuple(blob.bbox) in skip:
            continue
        if blob.elongation < float(cfg['min_elongation']):
            continue
        if blob.rect_fill < float(cfg['min_rect_fill']) or blob.pixel_fill < 0.6:
            continue
        if _inside_any(blob.center, exclude_boxes):
            continue
        confidence = 0.6 + 0.35 * _clamp01((blob.elongation - 2.0) / 4.0)
        if best is None or blob.area > best[0].area:
            best = (blob, confidence)
    if best is None:
        return None
    blob, confidence = best
    return blob.bbox, confidence, path_angle(blob.contour)


def detect_torpedo(mask, cfg, min_area, exclude_boxes=(), hsv=None):
    """Return (bbox, confidence, has_hole) of the torpedo board, or None."""
    contours, hierarchy = _find_contours(mask, cv2.RETR_CCOMP)
    if hierarchy is None:
        return None
    hierarchy = hierarchy[0]
    min_board = max(float(min_area), float(cfg['min_area_px']))
    best = None
    for idx, contour in enumerate(contours):
        if hierarchy[idx][3] != -1:      # this is a hole, not an outline
            continue
        area = float(cv2.contourArea(contour))
        if area < min_board:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if _inside_any((x + w / 2.0, y + h / 2.0), exclude_boxes):
            continue
        extent = area / float(w * h)
        solidity = area / max(float(cv2.contourArea(cv2.convexHull(contour))), 1.0)
        if extent < float(cfg['min_extent']) or solidity < float(cfg['min_solidity']):
            continue
        if hsv is not None and float(cfg.get('min_mean_saturation', 0)) > 0:
            filled = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(filled, [contour - np.array([[x, y]])], -1, 255, -1)
            ink = cv2.bitwise_and(mask[y:y + h, x:x + w], filled)
            if cv2.mean(hsv[y:y + h, x:x + w, 1], mask=ink)[0] < float(
                    cfg['min_mean_saturation']):
                continue                 # dull red: clothes, brick, wood
        hole_area, child = 0.0, hierarchy[idx][2]
        while child != -1:
            hole_area += float(cv2.contourArea(contours[child]))
            child = hierarchy[child][0]
        has_hole = hole_area >= float(cfg['min_hole_ratio']) * area
        if cfg.get('require_hole') and not has_hole:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        if area / (math.pi * radius * radius) >= 0.70:
            continue        # round: a buoy (a highlight can look like a hole)
        confidence = 0.62 + (0.25 if has_hole else 0.0) + 0.08 * _clamp01(extent)
        if best is None or area > best[3]:
            best = ((x, y, w, h), confidence, has_hole, area)
    return None if best is None else best[:3]


# --------------------------------------------------------------- tracker ----
class DetectionTracker:
    """Publish a class only after ``min_hits`` of the last ``window`` frames.

    Centre, size, range and angle are smoothed with a moving average.
    """

    def __init__(self, window=3, min_hits=2, smoothing=0.4, max_jump_fraction=0.0):
        """Store the settings.

        ``max_jump_fraction``: if a class jumps further than this share of the
        image diagonal from where it was last seen, it is treated as a new,
        unconfirmed object (stops two different false blobs taking turns
        from passing the 2-of-3 test). 0 = no check.
        """
        self.window = int(window)
        self.min_hits = int(min_hits)
        self.alpha = float(smoothing)
        self.max_jump_fraction = float(max_jump_fraction)
        self._hits = {}
        self._last = {}
        self._pos = {}

    def reset(self):
        """Forget all tracks."""
        self._hits.clear()
        self._last.clear()
        self._pos.clear()

    def _blend(self, old, new):
        a = self.alpha
        u = a * old.center[0] + (1 - a) * new.center[0]
        v = a * old.center[1] + (1 - a) * new.center[1]
        w = a * old.bbox[2] + (1 - a) * new.bbox[2]
        h = a * old.bbox[3] + (1 - a) * new.bbox[3]
        range_m = new.range_m
        if old.range_m > 0 and new.range_m > 0:
            range_m = a * old.range_m + (1 - a) * new.range_m
        angle = math.atan2(a * math.sin(old.angle_rad) + (1 - a) * math.sin(new.angle_rad),
                           a * math.cos(old.angle_rad) + (1 - a) * math.cos(new.angle_rad))
        bbox = (int(round(u - w / 2)), int(round(v - h / 2)), int(round(w)), int(round(h)))
        return new.replace(center=(u, v), bbox=bbox, range_m=range_m, angle_rad=angle)

    def update(self, detections, frame_size=None):
        """Feed one frame of detections; return the ones that are confirmed.

        ``frame_size`` is (width, height), needed for the jump check.
        """
        seen = {d.class_name: d for d in detections}
        limit = 0.0
        if frame_size and self.max_jump_fraction > 0:
            limit = self.max_jump_fraction * math.hypot(*frame_size)
        confirmed = []
        for name in list(self._hits) + [n for n in seen if n not in self._hits]:
            hits = self._hits.setdefault(name, deque(maxlen=self.window))
            det = seen.get(name)
            hits.append(det is not None)
            if det is None:
                self._last.pop(name, None)
                if not any(hits):
                    del self._hits[name]
                    self._pos.pop(name, None)
                continue
            old = self._last.get(name)
            last_pos = self._pos.get(name)
            if limit and last_pos is not None and math.hypot(
                    det.center[0] - last_pos[0], det.center[1] - last_pos[1]) > limit:
                hits.clear()                     # somewhere else: start again
                hits.append(True)
                old = None
            self._pos[name] = det.center
            smoothed = det if old is None or self.alpha <= 0 else self._blend(old, det)
            self._last[name] = smoothed
            if sum(hits) >= self.min_hits:
                confirmed.append(smoothed)
        return confirmed


# ------------------------------------------------------------- pipeline ----
class ClassicalDetector:
    """Run every detector on a frame and return ``Detection`` objects."""

    def __init__(self, cfg=None):
        """Merge ``cfg`` over the defaults and set up the tracker."""
        self.cfg = validate_config(deep_merge(DEFAULT_CONFIG, cfg or {}))
        tracking = self.cfg['tracking']
        self.tracker = DetectionTracker(tracking['window'], tracking['min_hits'],
                                        tracking['smoothing'],
                                        tracking.get('max_jump_fraction', 0.0))
        self.target_buoy_color = str(self.cfg['buoy']['target_color']).strip().lower()
        self.target_marker = str(self.cfg['bin']['target_marker'] or '').strip().upper()
        self.active_targets = None       # None = every enabled detector runs

    # -- run-time settings ------------------------------------------------
    def set_active_targets(self, targets):
        """Run only some detectors, e.g. only "bin" during the bin-drop task.

        ``targets`` is a set of keys, None for all, or text for
        parse_active_targets(). Objects not in the set are never published.
        """
        if not isinstance(targets, (set, frozenset, type(None))):
            targets = parse_active_targets(targets)
        if targets != self.active_targets:
            self.active_targets = None if targets is None else set(targets)
            self.tracker.reset()

    def is_active(self, key):
        """True when detector ``key`` is enabled and wanted for this task."""
        return bool(self.cfg[key]['enabled']) and (
            self.active_targets is None or key in self.active_targets)

    def set_target_buoy_color(self, color):
        """Change which buoy colour is published as plain "buoy"."""
        color = str(color).strip().lower()
        if color not in self.cfg['buoy']['colors']:
            raise ValueError(f'unknown buoy colour "{color}"')
        if color != self.target_buoy_color:
            self.target_buoy_color = color
            self.tracker.reset()

    def set_target_marker(self, marker):
        """Change the wanted bin marker (X, O or empty for any)."""
        marker = str(marker or '').strip().upper()
        if marker not in ('', 'X', 'O'):
            raise ValueError('bin marker must be X, O or empty')
        self.target_marker = marker

    # -- main entry points ----------------------------------------------
    def masks(self, frame):
        """Return the colour masks (in the shrunk frame) for debugging."""
        small, _ = resize_for_processing(frame, int(self.cfg['process_width']))
        hsv = cv2.cvtColor(preprocess(small, self.cfg), cv2.COLOR_BGR2HSV)
        k = self.cfg['morph_kernel']
        out = {f'buoy_{c}': color_mask(hsv, r, k)
               for c, r in self.cfg['buoy']['colors'].items()}
        for key in ('gate', 'path', 'torpedo'):
            out[key] = color_mask(hsv, self.cfg[key]['colors'], k)
        return out

    def process(self, frame):
        """Detect on one frame and pass the result through the tracker."""
        height, width = frame.shape[:2]
        return self.tracker.update(self.detect(frame), (width, height))

    def detect(self, frame):
        """Detect on one frame without any tracking."""
        cfg = self.cfg
        names = cfg['class_names']
        small, scale = resize_for_processing(frame, int(cfg['process_width']))
        hsv = cv2.cvtColor(preprocess(small, cfg), cv2.COLOR_BGR2HSV)
        min_area = float(cfg['min_blob_area_px'])
        fx_small = float(cfg['fx_px']) / scale
        mask_cache = {}

        def mask_for(ranges):
            key = repr(ranges)
            if key not in mask_cache:
                mask_cache[key] = color_mask(hsv, ranges, cfg['morph_kernel'])
            return mask_cache[key]

        found = []

        def add(class_name, bbox, confidence, real_width=0.0, **extra):
            x, y, w, h = (float(v) * scale for v in bbox)
            range_m = extra.pop('range_m', 0.0)
            if not range_m and real_width > 0 and w > 0:
                range_m = float(cfg['fx_px']) * real_width / w
            found.append(Detection(class_name=class_name, confidence=round(float(confidence), 3),
                                   bbox=(int(round(x)), int(round(y)),
                                         int(round(w)), int(round(h))),
                                   center=(x + w / 2.0, y + h / 2.0),
                                   range_m=float(range_m), **extra))

        # 1. bin first: its red marker must not be taken for a buoy/torpedo
        bin_boxes = []
        if self.is_active('bin'):
            bin_boxes = self._detect_bin(small, fx_small, add)

        # 2. gate (also run, unpublished, when only the path is wanted and
        #    both share a colour, so the gate posts are not called a path)
        gate_members = []
        same_color = cfg['path']['colors'] == cfg['gate']['colors']
        need_gate_for_path = (self.is_active('path') and same_color
                              and bool(cfg['gate']['enabled']))
        if self.is_active('gate') or need_gate_for_path:
            gate = detect_gate(mask_for(cfg['gate']['colors']), cfg['gate'], min_area, hsv)
            if gate is not None:
                bbox, confidence, kind, gate_members = gate
                if self.is_active('gate'):
                    add(names['gate'], bbox, confidence, float(cfg['gate']['real_width_m']),
                        kind=kind)

        # 3. path (ignores blobs that are part of the gate)
        if self.is_active('path'):
            path = detect_path(mask_for(cfg['path']['colors']), cfg['path'], min_area,
                               bin_boxes, gate_members if same_color else (), hsv)
            if path is not None:
                bbox, confidence, angle = path
                add(names['path'], bbox, confidence, angle_rad=angle)

        # 4. torpedo board
        if self.is_active('torpedo'):
            torpedo = detect_torpedo(mask_for(cfg['torpedo']['colors']), cfg['torpedo'],
                                     min_area, bin_boxes, hsv)
            if torpedo is not None:
                bbox, confidence, has_hole = torpedo
                add(names['torpedo'], bbox, confidence, float(cfg['torpedo']['real_width_m']),
                    kind='hole' if has_hole else 'board')

        # 5. buoys, one per colour
        if self.is_active('buoy'):
            buoy_cfg = cfg['buoy']
            diameter = float(buoy_cfg['real_diameter_m'])
            for color, ranges in buoy_cfg['colors'].items():
                buoy = detect_buoy(mask_for(ranges), buoy_cfg, min_area, bin_boxes, hsv)
                if buoy is None:
                    continue
                bbox, confidence = buoy
                if buoy_cfg.get('publish_color_classes', True):
                    add(f'{color}_buoy', bbox, confidence, diameter, kind=color)
                if color == self.target_buoy_color:
                    add(names['buoy'], bbox, confidence, diameter, kind=color)
        return found

    def _detect_bin(self, small, fx_small, add):
        cfg = self.cfg['bin']
        names = self.cfg['class_names']
        measurement = estimate_bin_detection(
            small, float(cfg['real_width_m']), fx_small,
            target_marker=self.target_marker or None)
        if not measurement:
            return []
        height, width = small.shape[:2]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        boxes, good = [], []
        for cand in measurement['bin_candidates']:
            box = cv2.boundingRect(cand['bin_hull'])
            if cand['area'] > float(cfg.get('max_area_fraction', 0.5)) * width * height:
                continue                     # a wall or floor filling the view
            boxes.append(box)
            ok = self._marker_is_real(cand, hsv)
            if not ok and cfg.get('require_marker', True):
                continue                     # white shirt, wall, light: not a bin
            good.append((cand, box, ok))
        if not good:
            return boxes
        wanted = [g for g in good if g[2] and g[0]['marker_label'] == self.target_marker]
        cand, (bx, by, bw, bh), marker_ok = max(
            wanted or good, key=lambda g: (g[2], g[0]['confidence'], g[0]['area']))
        label = cand['marker_label'] if marker_ok else 'none'
        u, v = bx + bw / 2.0, by + bh / 2.0
        if marker_ok:                        # centre on the marker, as bin_detection does
            moments = cv2.moments(cand['marker_hull'])
            if moments['m00'] > 0:
                u, v = moments['m10'] / moments['m00'], moments['m01'] / moments['m00']
        bbox = (u - bw / 2.0, v - bh / 2.0, bw, bh)
        range_m = 0.0
        if float(cfg['real_width_m']) > 0 and bw > 0:
            range_m = fx_small * float(cfg['real_width_m']) / bw
        if marker_ok:
            confidence = 0.70 + 0.25 * float(cand.get('confidence', 0.0))
            wrong = self.target_marker in ('X', 'O') and label != self.target_marker
            name = names['bin_other'] if wrong else names['bin']
        else:
            confidence = float(cfg.get('no_marker_confidence', 0.60))
            name = names['bin']
        add(name, bbox, confidence, range_m=range_m, marker=label, kind='bin')
        return boxes

    def _marker_is_real(self, cand, hsv):
        """Check the X/O is vivid red tape of a sensible size, not skin or wood."""
        cfg = self.cfg['bin']
        hull = cand.get('marker_hull')
        if cand.get('marker_label') not in ('X', 'O') or hull is None:
            return False
        marker_area = float(cv2.contourArea(hull))
        ratio = marker_area / max(float(cand['area']), 1.0)
        lo, hi = cfg.get('marker_area_ratio', [0.03, 0.7])
        if not float(lo) <= ratio <= float(hi):
            return False
        filled = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.drawContours(filled, [hull], -1, 255, -1)
        hue, sat = hsv[..., 0], hsv[..., 1]
        # red hue, ignoring white/grey bin pixels (they also have hue 0)
        red = (((hue < 15) | (hue > 160)) & (sat > 40)).astype(np.uint8) * 255
        ink = cv2.bitwise_and(filled, red)
        if cv2.countNonZero(ink) == 0:
            return False
        mean_sat = cv2.mean(hsv[..., 1], mask=ink)[0]
        return mean_sat >= float(cfg.get('marker_min_saturation', 110))


# ------------------------------------------------------------- drawing ----
def annotate(frame, detections, fps=None):
    """Return a copy of ``frame`` with the detections drawn on it."""
    out = frame.copy()
    height, width = out.shape[:2]
    cv2.drawMarker(out, (width // 2, height // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
    colors = {'gate': (0, 165, 255), 'path': (0, 140, 255), 'bin': (255, 255, 0),
              'torpedo': (255, 0, 255)}
    # one label per box (plain "buoy" and "red_buoy" share a box)
    groups = {}
    for det in detections:
        groups.setdefault(tuple(det.bbox), []).append(det)
    for (x, y, w, h), dets in groups.items():
        det = max(dets, key=lambda d: len(d.class_name) if d.kind in BUOY_COLORS_BGR else 0)
        color = BUOY_COLORS_BGR.get(det.kind) or next(
            (c for key, c in colors.items() if key in det.class_name), (0, 255, 0))
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        label = '/'.join(d.class_name for d in dets) + f' {det.confidence:.2f}'
        if det.range_m > 0:
            label += f' {det.range_m:.1f}m'
        if det.marker and det.marker != 'none':
            label += f' [{det.marker}]'
        (text_w, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        text_x = max(0, min(x, width - text_w - 2))       # keep the label on screen
        cv2.putText(out, label, (text_x, max(14, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,
                    2, cv2.LINE_AA)
        if 'path' in det.class_name:
            u, v = int(det.center[0]), int(det.center[1])
            tip = (int(u - 50 * math.sin(det.angle_rad)), int(v - 50 * math.cos(det.angle_rad)))
            cv2.arrowedLine(out, (u, v), tip, (255, 255, 255), 2, tipLength=0.3)
            cv2.putText(out, f'{math.degrees(det.angle_rad):+.0f} deg', (u + 8, v),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(out, f'classical CV  {fps:.1f} FPS', (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2, cv2.LINE_AA)
    return out

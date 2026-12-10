"""Settings for the classical (OpenCV, no neural network) vision pipeline.

The values below are the built-in defaults. The YAML files in
``auv_vision/config`` override them, so the colours can be re-tuned in the
pool without touching any Python code.

HSV note: OpenCV uses H = 0..179, S = 0..255, V = 0..255. Red wraps around
H = 0, so it needs two ranges (one near 0 and one near 179).
"""

import copy
import os

import yaml


def _rng(lo, hi):
    """Return one HSV range entry."""
    return {'lo': list(lo), 'hi': list(hi)}


DEFAULT_CONFIG = {
    # Frames are shrunk to this width before detection (0 = keep the size).
    # Smaller is faster on the Jetson Nano. Results are scaled back to the
    # original image size, so the guidance gains do not change.
    'process_width': 640,
    # Camera focal length in pixels at the ORIGINAL image size. Only used
    # for the range estimates (relative_offset_body).
    'fx_px': 620.5,
    # Colour blobs smaller than this many pixels (in the shrunk frame)
    # are ignored.
    'min_blob_area_px': 150,
    'morph_kernel': 5,
    'preprocess': {
        # Gray-world white balance: removes the blue/green underwater
        # colour cast. It also shifts every hue, so if you turn it on,
        # re-tune ALL the HSV ranges with it on (hsv_tuner uses the same
        # setting). Off by default so the ranges are plain camera colours.
        'white_balance': False,
        'white_balance_max_gain': 3.0,
        # CLAHE boosts local contrast of the brightness channel.
        'clahe': False,
        'clahe_clip_limit': 2.0,
        'blur_kernel': 5,
    },
    # Names published in TargetDetection.class_name. The mission planner
    # and guidance use buoy / gate / bin / torpedo_target.
    'class_names': {
        'buoy': 'buoy',
        'gate': 'gate',
        'path': 'orange_path',
        'bin': 'bin',
        'bin_other': 'bin_other_marker',
        'torpedo': 'torpedo_target',
    },
    # A target must be seen in `min_hits` of the last `window` frames before
    # it is published (stops flickers; 3 of 4 adds about 0.2 s of delay). `smoothing` is the weight
    # of the old value in the moving average of centre and area.
    'tracking': {
        'min_hits': 3,
        'window': 4,
        'smoothing': 0.4,
        # a jump of more than 25% of the image diagonal starts a new track
        'max_jump_fraction': 0.25,
    },
    'buoy': {
        'enabled': True,
        # This colour is published as plain "buoy" for the BT planner.
        'target_color': 'red',
        # Also publish red_buoy / yellow_buoy / green_buoy.
        'publish_color_classes': True,
        'real_diameter_m': 0.20,
        'min_circularity': 0.70,
        # blob area / area of the smallest circle around it
        'min_circle_fill': 0.70,
        # average saturation of the blob's coloured pixels: buoys are vivid,
        # faces, hands and wood are not
        'min_mean_saturation': 110,
        # coloured pixels / blob area (rejects rings such as the "O" marker)
        'min_pixel_fill': 0.70,
        'max_aspect': 1.5,
        'colors': {
            'red': [_rng((0, 110, 60), (6, 255, 255)),
                    _rng((168, 110, 60), (179, 255, 255))],
            # underwater, yellow drifts towards green, so yellow reaches 38
            'yellow': [_rng((21, 100, 90), (38, 255, 255))],
            'green': [_rng((42, 80, 50), (85, 255, 255))],
        },
    },
    'gate': {
        'enabled': True,
        # S lo 150 / V lo 100: vivid orange only, not wood, skin or cardboard
        'colors': [_rng((8, 150, 100), (20, 255, 255))],
        # average saturation of the blob must be at least this (wood ~150-165)
        'min_mean_saturation': 170,
        # Outer width of the gate. 0 = unknown, no range estimate.
        'real_width_m': 0.0,
        # A post is a tall thin solid blob standing close to vertical.
        'post_min_elongation': 3.0,
        'post_max_tilt_deg': 20.0,
        # Two posts form a gate when their heights are similar, they
        # overlap vertically and their spacing is reasonable.
        'pair_max_height_ratio': 1.8,
        'pair_min_vertical_overlap': 0.5,
        'pair_min_spacing': 0.3,
        'pair_max_spacing': 4.0,
        # A whole gate frame (posts + top bar as one blob) is hollow.
        'frame_max_pixel_fill': 0.5,
        'frame_min_side_cover': 0.6,
    },
    'path': {
        'enabled': True,
        'colors': [_rng((8, 150, 100), (20, 255, 255))],
        'min_mean_saturation': 170,
        # a blob covering more than 40% of the frame is a table/wall/floor
        'max_area_fraction': 0.4,
        'min_elongation': 2.0,
        # blob area / area of its rotated bounding box (a strip is solid)
        'min_rect_fill': 0.35,
    },
    'torpedo': {
        'enabled': True,
        'colors': [_rng((0, 100, 50), (8, 255, 255)),
                   _rng((165, 100, 50), (179, 255, 255))],
        'real_width_m': 1.8,
        # The board is a big, roughly rectangular blob.
        'min_area_px': 1500,
        'min_extent': 0.55,
        'min_solidity': 0.80,
        # dull red (clothes, bricks, wood) is rejected
        'min_mean_saturation': 150,
        # A cut-out shows up as a hole inside the board. Required, so a
        # plain red rectangle (a shirt, a box) is not taken for the board.
        'require_hole': True,
        'min_hole_ratio': 0.04,
    },
    'bin': {
        'enabled': True,
        'real_width_m': 0.30,
        # X or O. Empty = accept any bin.
        'target_marker': 'X',
        # true = only publish a bin once its red X/O marker can be read.
        # Without it, people, white walls and lights are taken for bins.
        'require_marker': True,
        # the marker must be vivid red (average saturation, skin is ~60-100)
        'marker_min_saturation': 110,
        # marker area / bin area must be in this range
        'marker_area_ratio': [0.03, 0.7],
        # a white region bigger than this share of the frame is a wall/floor
        'max_area_fraction': 0.5,
        # confidence of a bin whose marker cannot be read yet (the
        # guidance ignores anything below min_detection_confidence 0.55)
        'no_marker_confidence': 0.60,
    },
}


def deep_merge(base, override):
    """Return a copy of ``base`` with ``override`` merged into it."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _check_ranges(name, ranges):
    if not isinstance(ranges, list) or not ranges:
        raise ValueError(f'{name}: needs a list of HSV ranges')
    for item in ranges:
        lo, hi = item.get('lo'), item.get('hi')
        if (not isinstance(lo, list) or not isinstance(hi, list)
                or len(lo) != 3 or len(hi) != 3):
            raise ValueError(f'{name}: each range needs lo: [H,S,V] and hi: [H,S,V]')
        for value, top in zip(lo + hi, (179, 255, 255, 179, 255, 255)):
            if not 0 <= int(value) <= top:
                raise ValueError(f'{name}: HSV value {value} is out of range')


def validate_config(cfg):
    """Raise ValueError when the config cannot work."""
    for color, ranges in cfg['buoy']['colors'].items():
        _check_ranges(f'buoy.colors.{color}', ranges)
    for key in ('gate', 'path', 'torpedo'):
        _check_ranges(f'{key}.colors', cfg[key]['colors'])
    target = str(cfg['buoy']['target_color']).strip().lower()
    if target and target not in cfg['buoy']['colors']:
        raise ValueError(f'buoy.target_color "{target}" has no HSV range')
    tracking = cfg['tracking']
    if int(tracking['window']) < 1 or not 1 <= int(tracking['min_hits']) <= int(
            tracking['window']):
        raise ValueError('tracking: need 1 <= min_hits <= window')
    if not 0.0 <= float(tracking['smoothing']) < 1.0:
        raise ValueError('tracking.smoothing must be in [0, 1)')
    return cfg


def load_config(path=None, overrides=None):
    """Load a YAML file on top of the defaults and check it.

    The YAML may hold the settings at the top level or under a
    ``classical_vision:`` key.
    """
    data = {}
    if path:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'vision config not found: {path}')
        with open(path, 'r', encoding='utf-8') as handle:
            data = yaml.safe_load(handle) or {}
        if 'classical_vision' in data:
            data = data['classical_vision'] or {}
    cfg = deep_merge(DEFAULT_CONFIG, data)
    cfg = deep_merge(cfg, overrides or {})
    return validate_config(cfg)


def save_config(cfg, path):
    """Write the config as YAML under a ``classical_vision:`` key."""
    data = {'classical_vision': cfg}
    with open(path, 'w', encoding='utf-8') as handle:
        try:
            yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=None)
        except TypeError:  # PyYAML older than 5.1 (Ubuntu 18.04 / JetPack 4)
            yaml.safe_dump(data, handle, default_flow_style=None)

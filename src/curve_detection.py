import numpy as np

import config
from color_mask import get_color_mask
from perspective import get_warp_matrices, warp


# Columns with the most lane pixels in the lower half: one on the left, one on the right
def find_lane_starts(mask):
    height, width = mask.shape
    counts = np.count_nonzero(mask[height // 2:], axis=0)
    middle = width // 2
    left = np.argmax(counts[:middle]) if counts[:middle].any() else None
    right = middle + np.argmax(counts[middle:]) if counts[middle:].any() else None
    return left, right


# Follow one lane from bottom to top with small windows, return its pixels and the windows
def track_lane(mask, start_x):
    height, width = mask.shape
    window_height = height // config.CURVE_WINDOWS
    margin = int(config.WINDOW_MARGIN * width)
    window_area = window_height * 2 * margin
    min_pixels = config.MIN_WINDOW_FILL * window_area
    max_pixels = config.MAX_WINDOW_FILL * window_area

    center = int(start_x)
    all_x, all_y, windows = [], [], []
    for i in range(config.CURVE_WINDOWS):
        bottom = height - i * window_height
        top = bottom - window_height
        left, right = max(0, center - margin), min(width, center + margin)
        if left >= right:
            break
        windows.append((left, top, right, bottom))

        y, x = np.nonzero(mask[top:bottom, left:right])
        if min_pixels <= len(x) <= max_pixels:
            all_x.append(x + left)
            all_y.append(y + top)
            center = int(np.mean(x)) + left

    if not all_x:
        return np.array([]), np.array([]), windows
    return np.concatenate(all_x), np.concatenate(all_y), windows


# Fit x = a*y^2 + b*y + c, or return None if the pixels cover too little of the height
def fit_curve(x, y, height):
    if len(y) == 0 or np.ptp(y) < config.MIN_CURVE_SPAN * height:
        return None
    return np.polyfit(y, x, 2)


# Check that the two curves stay a plausible distance apart from bottom to top
def is_valid_curve_pair(left_curve, right_curve, width, height):
    y = np.array([0, height / 2, height])
    gaps = (np.polyval(right_curve, y) - np.polyval(left_curve, y)) / width
    return gaps.min() >= config.MIN_CURVE_GAP and gaps.max() <= config.MAX_CURVE_GAP


# Find the left and right lane curves of one frame in the bird's-eye view
def find_curves(frame, return_steps=False):
    height, width = frame.shape[:2]
    to_birdseye, _ = get_warp_matrices(width, height)
    mask = warp(get_color_mask(frame), to_birdseye)

    curves, windows = [], []
    for start_x in find_lane_starts(mask):
        if start_x is None:
            curves.append(None)
            continue
        x, y, lane_windows = track_lane(mask, start_x)
        curves.append(fit_curve(x, y, height))
        windows.extend(lane_windows)

    left_curve, right_curve = curves
    if left_curve is not None and right_curve is not None:
        if not is_valid_curve_pair(left_curve, right_curve, width, height):
            left_curve = right_curve = None

    if not return_steps:
        return left_curve, right_curve
    return left_curve, right_curve, {"birdseye_mask": mask, "windows": windows}

import cv2
import numpy as np

import config


# Grayscale
def to_grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# Gaussian blur
def blur(image):
    return cv2.GaussianBlur(image, config.BLUR_KERNEL, 0)


# Canny edge detection
def detect_edges(image):
    return cv2.Canny(image, config.CANNY_LOW, config.CANNY_HIGH)


# ROI vertices
def get_roi_vertices(height, width):
    points = [(int(x * width), int(y * height)) for x, y in config.ROI_POINTS]
    return np.array([points], dtype=np.int32)


# y ratio of top ROI edge
def get_roi_top():
    return min(y for _, y in config.ROI_POINTS)


# x ratio of the middle of the top ROI edge
def get_roi_center():
    top = get_roi_top()
    return np.mean([x for x, y in config.ROI_POINTS if y - top < 0.05])


# ROI mask
def region_of_interest(image):
    height, width = image.shape[:2]
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, get_roi_vertices(height, width), 255)
    return cv2.bitwise_and(image, mask)


# Scale for Hough pixel settings, never above 1 (larger values miss lanes in big frames)
def get_hough_scale(width):
    return min(1.0, width / config.REFERENCE_WIDTH)


# Hough transform
def detect_lines(image):
    scale = get_hough_scale(image.shape[1])
    return cv2.HoughLinesP(
        image,
        rho=config.HOUGH_RHO,
        theta=config.HOUGH_THETA,
        threshold=max(1, round(config.HOUGH_THRESHOLD * scale)),
        minLineLength=config.HOUGH_MIN_LINE_LENGTH * scale,
        maxLineGap=config.HOUGH_MAX_LINE_GAP * scale,
    )


# Split Hough segments 
def split_lines(lines, width):
    left, right = [], []
    if lines is None:
        return left, right
    center = get_roi_center() * width

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not config.MIN_SLOPE <= abs(slope) <= config.MAX_SLOPE:
            continue
        intercept = y1 - slope * x1
        length = np.hypot(x2 - x1, y2 - y1)

        if slope < 0 and max(x1, x2) < center:
            left.append((slope, intercept, length))
        elif slope > 0 and min(x1, x2) > center:
            right.append((slope, intercept, length))
    return left, right


# Merge segments
def average_lane(segments, height):
    if not segments:
        return None
    segments = np.array(segments)
    slope, intercept = np.average(segments[:, :2], axis=0, weights=segments[:, 2])

    y_bottom = height
    y_top = int(get_roi_top() * height)
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    return (x_bottom, y_bottom, x_top, y_top)


# Check that the two lanes have a plausible width and do not cross too low
def is_valid_pair(left_lane, right_lane, width):
    bottom_gap = right_lane[0] - left_lane[0]
    top_gap = right_lane[2] - left_lane[2]
    if not config.MIN_LANE_WIDTH <= bottom_gap / width <= config.MAX_LANE_WIDTH:
        return False
    crossing = -top_gap / (bottom_gap - top_gap) if top_gap < 0 else 0
    return crossing <= config.MAX_CROSSING


# Find the left and right lane lines in one frame.
def find_lanes(frame, return_steps=False):
    height, width = frame.shape[:2]

    gray = to_grayscale(frame)
    blurred = blur(gray)
    edges = detect_edges(blurred)
    masked_edges = region_of_interest(edges)
    lines = detect_lines(masked_edges)
    left_segments, right_segments = split_lines(lines, width)
    left_lane = average_lane(left_segments, height)
    right_lane = average_lane(right_segments, height)

    if left_lane is not None and right_lane is not None:
        if not is_valid_pair(left_lane, right_lane, width):
            left_lane = right_lane = None

    if not return_steps:
        return left_lane, right_lane

    steps = {
        "gray": gray,
        "blurred": blurred,
        "edges": edges,
        "masked_edges": masked_edges,
        "lines": lines,
    }
    return left_lane, right_lane, steps
import cv2
import numpy as np

import config as config


# Convert a BGR image to grayscale.
def to_grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# Smooth the image with a Gaussian blur to reduce noise.
def blur(image):
    return cv2.GaussianBlur(image, config.BLUR_KERNEL, 0)


# Find edges with the Canny edge detector.
def detect_edges(image):
    return cv2.Canny(image, config.CANNY_LOW, config.CANNY_HIGH)


# Return the corners of the trapezoid in front of the car.
def get_roi_vertices(height, width):
    return np.array([[
        (0, height),
        (int(config.ROI_TOP_LEFT_X * width), int(config.ROI_TOP * height)),
        (int(config.ROI_TOP_RIGHT_X * width), int(config.ROI_TOP * height)),
        (width, height),
    ]], dtype=np.int32)


# Keep only the pixels inside the ROI trapezoid.
def region_of_interest(image):
    height, width = image.shape[:2]
    mask = np.zeros_like(image)
    cv2.fillPoly(mask, get_roi_vertices(height, width), 255)
    return cv2.bitwise_and(image, mask)


# Find line segments with the probabilistic Hough transform.
def detect_lines(image):
    return cv2.HoughLinesP(
        image,
        rho=config.HOUGH_RHO,
        theta=config.HOUGH_THETA,
        threshold=config.HOUGH_THRESHOLD,
        minLineLength=config.HOUGH_MIN_LINE_LENGTH,
        maxLineGap=config.HOUGH_MAX_LINE_GAP,
    )


# Split segments into left and right lanes by slope and position.
def split_lines(lines, width):
    left, right = [], []
    if lines is None:
        return left, right

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if not config.MIN_SLOPE <= abs(slope) <= config.MAX_SLOPE:
            continue
        intercept = y1 - slope * x1
        length = np.hypot(x2 - x1, y2 - y1)

        if slope < 0 and max(x1, x2) < width / 2:
            left.append((slope, intercept, length))
        elif slope > 0 and min(x1, x2) > width / 2:
            right.append((slope, intercept, length))
    return left, right


# Merge segments into one lane line from the bottom to the ROI top.
def average_lane(segments, height):
    if not segments:
        return None
    segments = np.array(segments)
    slope, intercept = np.average(segments[:, :2], axis=0, weights=segments[:, 2])

    y_bottom = height
    y_top = int(config.ROI_TOP * height)
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    return (x_bottom, y_bottom, x_top, y_top)


# Find the left and right lane lines in one frame.
# With return_steps=True, also return the intermediate images.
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
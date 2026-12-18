import cv2
import numpy as np
import matplotlib.pyplot as plt

import config as config
from lane_detection import get_roi_vertices


# Draw the lane lines on the image (in place) and return it.
def draw_lane_lines(image, left_lane, right_lane):
    for lane in (left_lane, right_lane):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(image, (x1, y1), (x2, y2), config.LANE_COLOR, config.LANE_THICKNESS)
    return image


# Draw the filled lane area and the lane lines on the image.
def draw_lanes(frame, left_lane, right_lane):
    overlay = np.zeros_like(frame)

    if left_lane is not None and right_lane is not None:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane
        lane_area = np.array([[(lx1, ly1), (lx2, ly2), (rx2, ry2), (rx1, ry1)]], dtype=np.int32)
        cv2.fillPoly(overlay, lane_area, config.FILL_COLOR)

    result = cv2.addWeighted(frame, 1.0, overlay, config.FILL_OPACITY, 0)
    return draw_lane_lines(result, left_lane, right_lane)


# Draw the ROI trapezoid outline on a copy of the image.
def draw_roi(frame):
    height, width = frame.shape[:2]
    preview = frame.copy()
    cv2.polylines(preview, get_roi_vertices(height, width), True, (0, 255, 0), 3)
    return preview


# Draw the raw Hough segments on a copy of the image.
def draw_segments(frame, lines):
    preview = frame.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(preview, (x1, y1), (x2, y2), (255, 0, 0), 3)
    return preview


# Show all intermediate steps in a 3x3 grid and optionally save it.
def show_steps(steps, save_path=None):
    plt.figure(figsize=(14, 9))
    for i, (title, img) in enumerate(steps, start=1):
        plt.subplot(3, 3, i)
        if img.ndim == 2:
            plt.imshow(img, cmap="gray")
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis("off")
    plt.tight_layout(h_pad=2.5)
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
import cv2
import numpy as np
import matplotlib.pyplot as plt

import config as config
from lane_detection import get_roi_vertices


# Draw lines
def draw_lane_lines(image, left_lane, right_lane):
    for lane in (left_lane, right_lane):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(image, (x1, y1), (x2, y2), config.LANE_COLOR, config.LANE_THICKNESS)
    return image


# Fill area
def draw_lanes(frame, left_lane, right_lane):
    overlay = np.zeros_like(frame)

    if left_lane is not None and right_lane is not None:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane
        lane_area = np.array([[(lx1, ly1), (lx2, ly2), (rx2, ry2), (rx1, ry1)]], dtype=np.int32)
        cv2.fillPoly(overlay, lane_area, config.FILL_COLOR)

    result = cv2.addWeighted(frame, 1.0, overlay, config.FILL_OPACITY, 0)
    result = draw_lane_lines(result, left_lane, right_lane)

    warning = get_lane_warning(left_lane, right_lane)
    if warning is not None:
        draw_warning(result, warning)
    return result


# Return a warning message if one or both lanes are missing, otherwise None.
def get_lane_warning(left_lane, right_lane):
    if left_lane is None and right_lane is None:
        return "No lanes detected"
    if left_lane is None:
        return "Left lane not detected"
    if right_lane is None:
        return "Right lane not detected"
    return None


# Write a warning text on a dark box in the top-left corner of the image.
def draw_warning(image, text):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = image.shape[1] / 1280
    thickness = max(2, int(2 * scale))
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)

    x, y = int(20 * scale), int(50 * scale)
    pad = int(10 * scale)
    cv2.rectangle(image, (x - pad, y - text_h - pad), (x + text_w + pad, y + baseline + pad),
                  (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), font, scale, config.WARNING_COLOR, thickness, cv2.LINE_AA)
    return image

# Draw ROI
def draw_roi(frame):
    height, width = frame.shape[:2]
    preview = frame.copy()
    cv2.polylines(preview, get_roi_vertices(height, width), True, (0, 255, 0), 3)
    return preview


# Draw Hough
def draw_segments(frame, lines):
    preview = frame.copy()
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(preview, (x1, y1), (x2, y2), (255, 0, 0), 3)
    return preview


# Show steps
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
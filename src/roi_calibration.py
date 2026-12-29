import json
import os

import cv2
import numpy as np

import config

WINDOW = "ROI Calibration"
MAX_DISPLAY_WIDTH = 1280


# Return ROI file path
def roi_file(source_path):
    return os.path.splitext(source_path)[0] + "_roi.json"


# Load ROI points
def load_roi(source_path):
    path = roi_file(source_path)
    if os.path.exists(path):
        with open(path) as f:
            return [tuple(p) for p in json.load(f)]
    return config.DEFAULT_ROI_POINTS


# Save ROI points
def save_roi(source_path, points):
    with open(roi_file(source_path), "w") as f:
        json.dump(points, f)


# Read first frame 
def read_first_frame(source_path):
    frame = cv2.imread(source_path)
    if frame is not None:
        return frame
    cap = cv2.VideoCapture(source_path)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# Add left clicks to points, undo the last one with right click
def collect_clicks(window, points, limit=None):
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and (limit is None or len(points) < limit):
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.setMouseCallback(window, on_mouse)


# Draw the clicked points and a help text on a copy of the image
def draw_points(display, points, text):
    preview = display.copy()
    for p in points:
        cv2.circle(preview, p, 6, (0, 0, 255), -1)
    if len(points) > 1:
        closed = len(points) > 2
        cv2.polylines(preview, [np.array(points)], closed, (0, 255, 0), 2)
    cv2.putText(preview, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return preview


# Select ROI points
def select_roi(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / width)
    display = cv2.resize(frame, (int(width * scale), int(height * scale)))
    points = []

    cv2.namedWindow(WINDOW)
    collect_clicks(WINDOW, points)

    while True:
        text = "Left click: add point | Right click: undo | Enter: save | Esc: cancel"
        cv2.imshow(WINDOW, draw_points(display, points, text))

        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(points) >= 3:
            break
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            points = None
            break

    cv2.destroyWindow(WINDOW)
    if points is None:
        return None

    w, h = display.shape[1], display.shape[0]
    return [(round(x / w, 3), round(y / h, 3)) for x, y in points]


# Calibration window
def calibrate(source_path):
    frame = read_first_frame(source_path)
    if frame is None:
        print(f"Could not read: {source_path}")
        return

    points = select_roi(frame)
    if points is None:
        print("Calibration cancelled.")
        return

    save_roi(source_path, points)
    print(f"Saved ROI to {roi_file(source_path)}: {points}")
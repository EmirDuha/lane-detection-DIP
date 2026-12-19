import json
import os

import cv2
import numpy as np

import config

WINDOW = "ROI Calibration"
MAX_DISPLAY_WIDTH = 1280


# Return the ROI file path that belongs to an image or video.
def roi_file(source_path):
    return os.path.splitext(source_path)[0] + "_roi.json"


# Load the saved ROI for a source, or the default ROI if there is none.
def load_roi(source_path):
    path = roi_file(source_path)
    if os.path.exists(path):
        with open(path) as f:
            return [tuple(p) for p in json.load(f)]
    return config.DEFAULT_ROI_POINTS


# Save ROI points (as ratios) next to the source file.
def save_roi(source_path, points):
    with open(roi_file(source_path), "w") as f:
        json.dump(points, f)


# Read the first frame of a video, or the image itself.
def read_first_frame(source_path):
    frame = cv2.imread(source_path)
    if frame is not None:
        return frame
    cap = cv2.VideoCapture(source_path)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# Let the user click the ROI corners on a frame. Returns ratios, or None if cancelled.
def select_roi(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / width)
    display = cv2.resize(frame, (int(width * scale), int(height * scale)))
    points = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    while True:
        preview = display.copy()
        for p in points:
            cv2.circle(preview, p, 6, (0, 0, 255), -1)
        if len(points) > 1:
            closed = len(points) > 2
            cv2.polylines(preview, [np.array(points)], closed, (0, 255, 0), 2)
        cv2.putText(preview, "Left click: add point | Right click: undo | Enter: save | Esc: cancel",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow(WINDOW, preview)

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


# Open the calibration window for a source and save the result.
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
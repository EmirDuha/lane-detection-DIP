import json
import os

import cv2

import config
from perspective import get_target_points, get_warp_matrices, warp
from roi_calibration import MAX_DISPLAY_WIDTH, collect_clicks, draw_points

WINDOW = "Warp Calibration"
PREVIEW_WINDOW = "Bird's-eye preview"
HELP_TEXT = "Click 2 points on each lane line | Right click: undo | N: skip 1 s | Enter: save | Esc: cancel"

INVALID_TEXT = "These points do not work: click a near and a far point on each line | Right click: undo"


# Return warp file path
def warp_file(source_path):
    return os.path.splitext(source_path)[0] + "_warp.json"


# Load warp points, or the defaults if the video has no file
def load_warp(source_path):
    path = warp_file(source_path)
    if os.path.exists(path):
        with open(path) as f:
            return [tuple(p) for p in json.load(f)]
    print(f"WARNING: {path} not found. Using the test4 points, other cameras need calibration (menu 5).")
    return config.DEFAULT_WARP_POINTS


# Turn 4 clicks in any order into a trapezoid with level top and bottom edges, None if not possible
def to_trapezoid(points):
    by_x = sorted(points)
    top_left, bottom_left = sorted(by_x[:2], key=lambda p: p[1])
    top_right, bottom_right = sorted(by_x[2:], key=lambda p: p[1])
    top = (top_left[1] + top_right[1]) / 2
    bottom = (bottom_left[1] + bottom_right[1]) / 2

    corners = []
    for (x1, y1), (x2, y2) in ((bottom_left, top_left), (bottom_right, top_right)):
        if y1 - y2 < 0.05:
            return None
        slope = (x2 - x1) / (y2 - y1)
        corners.append([(round(x1 + slope * (y - y1), 3), round(y, 3)) for y in (bottom, top)])

    (left_bottom, left_top), (right_bottom, right_top) = corners
    if left_top[0] >= right_top[0] or left_bottom[0] >= right_bottom[0]:
        return None
    return [left_bottom, left_top, right_top, right_bottom]


# Show the bird's-eye view with guide lines: straight lanes should run along them
def show_preview(display):
    height, width = display.shape[:2]
    to_birdseye, _ = get_warp_matrices(width, height)
    birdseye = warp(display, to_birdseye)
    for x in (get_target_points(width, height)[0][0], get_target_points(width, height)[2][0]):
        cv2.line(birdseye, (int(x), 0), (int(x), height), (0, 0, 255), 1)
    cv2.imshow(PREVIEW_WINDOW, birdseye)


# Read the frame one second later, or the first frame again at the end
def skip_second(cap):
    for _ in range(int(cap.get(cv2.CAP_PROP_FPS)) - 1):
        cap.grab()
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    return frame


# Let the user click the points, return the trapezoid or None if cancelled
def select_warp_points(cap, frame):
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_DISPLAY_WIDTH / width)
    size = (int(width * scale), int(height * scale))
    points = []
    previewed = None  # points of the last preview, so a closed preview stays closed

    cv2.namedWindow(WINDOW)
    collect_clicks(WINDOW, points, limit=4)

    while True:
        display = cv2.resize(frame, size)
        trapezoid = None
        if len(points) == 4:
            trapezoid = to_trapezoid([(x / size[0], y / size[1]) for x, y in points])
        if trapezoid is not None and points != previewed:
            config.WARP_POINTS = trapezoid
            show_preview(display)
            previewed = points.copy()
        invalid = len(points) == 4 and trapezoid is None
        cv2.imshow(WINDOW, draw_points(display, points, INVALID_TEXT if invalid else HELP_TEXT))

        key = cv2.waitKey(20) & 0xFF
        if key == 13 and trapezoid is not None:
            break
        if key == ord("n"):
            frame = skip_second(cap)
            previewed = None
        if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            trapezoid = None
            break

    cv2.destroyAllWindows()
    return trapezoid


# Warp calibration window
def calibrate_warp(source_path):
    cap = cv2.VideoCapture(source_path)
    ok, frame = cap.read()
    if not ok:
        print(f"Could not read: {source_path}")
        return

    points = select_warp_points(cap, frame)
    cap.release()
    if points is None:
        print("Calibration cancelled.")
        return

    with open(warp_file(source_path), "w") as f:
        json.dump(points, f)
    print(f"Saved warp points to {warp_file(source_path)}: {points}")

import os

import cv2

import config
from lane_detection import find_lanes
from curve_detection import find_curves, is_valid_curve_pair
from lane_departure import get_straight_offset, get_curve_offset
from drawing import (draw_lanes, draw_curves, draw_lane_lines, draw_position, draw_roi,
                     draw_segments, show_steps)
from smoothing import LaneSmoother, CurveSmoother
from roi_calibration import calibrate, load_roi
from warp_calibration import calibrate_warp, load_warp


# Process image
def process_image(path):
    frame = cv2.imread(path)
    if frame is None:
        print(f"Could not read image: {path}")
        return

    config.ROI_POINTS = load_roi(path)

    left_lane, right_lane, s = find_lanes(frame, return_steps=True)
    result = draw_lanes(frame, left_lane, right_lane)

    steps = [
        ("Original", frame),
        ("Grayscale", s["gray"]),
        ("Gaussian Blur", s["blurred"]),
        ("Canny Edges", s["edges"]),
        ("Region of Interest", draw_roi(frame)),
        ("Masked Edges", s["masked_edges"]),
        ("Hough Lines", draw_segments(frame, s["lines"])),
        ("Averaged Lanes", draw_lane_lines(frame.copy(), left_lane, right_lane)),
        ("Result", result),
    ]

    cv2.imwrite(f"{config.OUTPUT_DIR}/result.png", result)
    show_steps(steps, save_path=f"{config.OUTPUT_DIR}/steps.png")


# Process video with straight lanes, or with curves if curved is True
def process_video(path, output_path, curved=False):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Could not open video: {path}")
        return

    config.ROI_POINTS = load_roi(path)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if curved and width > config.MAX_CURVE_WIDTH:
        height = round(height * config.MAX_CURVE_WIDTH / width)
        width = config.MAX_CURVE_WIDTH
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if curved:
        config.WARP_POINTS = load_warp(path)
        find, draw, get_offset = find_curves, draw_curves, get_curve_offset
        left_smoother, right_smoother = CurveSmoother(height), CurveSmoother(height)
    else:
        find, draw, get_offset = find_lanes, draw_lanes, get_straight_offset
        left_smoother, right_smoother = LaneSmoother(), LaneSmoother()

    cv2.namedWindow("Lane Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Lane Detection", 1280, 720)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame.shape[1] != width:
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        left_lane, right_lane = find(frame)
        left_lane = left_smoother.update(left_lane, width)
        right_lane = right_smoother.update(right_lane, width)

        # Smoothed curves can still mismatch: hide them and start again
        if curved and left_lane is not None and right_lane is not None:
            if not is_valid_curve_pair(left_lane, right_lane, width, height):
                left_lane = right_lane = None
                left_smoother.reset()
                right_smoother.reset()

        result = draw(frame, left_lane, right_lane)
        if left_lane is not None and right_lane is not None:
            offset = get_offset(left_lane, right_lane, width, height)
            if offset is not None:
                draw_position(result, offset)
        writer.write(result)

        cv2.imshow("Lane Detection", result)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if cv2.getWindowProperty("Lane Detection", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved: {output_path}")


# Image menu
def image_menu():
    while True:
        print("\nImages:")
        for i, path in enumerate(config.IMAGE_PATH, start=1):
            print(f"  {i}. {path}")

        choice = input("Enter image number (b to go back): ").strip()
        if choice.lower() == "b":
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(config.IMAGE_PATH):
            print("Invalid number, try again.")
            continue

        process_image(config.IMAGE_PATH[int(choice) - 1])

# Video menu
def video_menu(paths, output_path, curved=False):
    while True:
        print("\nVideos:")
        for i, path in enumerate(paths, start=1):
            print(f"  {i}. {path}")

        choice = input("Enter video number (b to go back): ").strip()
        if choice.lower() == "b":
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(paths):
            print("Invalid number, try again.")
            continue

        process_video(paths[int(choice) - 1], output_path, curved)


# Calib menu
def calibration_menu(sources, calibrate_source):
    print("\nSources:")
    for i, path in enumerate(sources, start=1):
        print(f"  {i}. {path}")

    choice = input("Enter number to calibrate (b to go back): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(sources):
        calibrate_source(sources[int(choice) - 1])


# Main menu
def run():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    while True:
        print("\n1. Image")
        print("2. Video")
        print("3. ROI calibration")
        print("4. Curve video")
        print("5. Warp calibration (curve videos)")
        choice = input("Select mode (q to quit): ").strip()

        if choice.lower() == "q":
            break
        elif choice == "1":
            image_menu()
        elif choice == "2":
            video_menu(config.VIDEO_PATH, f"{config.OUTPUT_DIR}/result.mp4")
        elif choice == "3":
            calibration_menu(config.IMAGE_PATH + config.VIDEO_PATH, calibrate)
        elif choice == "4":
            video_menu(config.CURVE_VIDEO_PATH, f"{config.OUTPUT_DIR}/result_curve.mp4", curved=True)
        elif choice == "5":
            calibration_menu(config.CURVE_VIDEO_PATH, calibrate_warp)
        else:
            print("Invalid choice, try again.")


run()
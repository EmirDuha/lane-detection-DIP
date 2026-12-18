import cv2

import config as config
from lane_detection import find_lanes
from drawing import draw_lanes, draw_lane_lines, draw_roi, draw_segments, show_steps
from smoothing import LaneSmoother


# Process one image, save the result and show all intermediate steps.
def process_image(path):
    frame = cv2.imread(path)
    if frame is None:
        print(f"Could not read image: {path}")
        return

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


# Process a video frame by frame, show it live and save the result.
def process_video(path, output_path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Could not open video: {path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    left_smoother = LaneSmoother()
    right_smoother = LaneSmoother()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        left_lane, right_lane = find_lanes(frame)
        left_lane = left_smoother.update(left_lane)
        right_lane = right_smoother.update(right_lane)
        result = draw_lanes(frame, left_lane, right_lane)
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


# Ask which image to process until the user goes back.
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


# Main menu: choose between image and video mode.
def run():
    while True:
        print("\n1. Image")
        print("2. Video")
        choice = input("Select mode (q to quit): ").strip()

        if choice.lower() == "q":
            break
        elif choice == "1":
            image_menu()
        elif choice == "2":
            process_video(config.VIDEO_PATH, f"{config.OUTPUT_DIR}/result.mp4")
        else:
            print("Invalid choice, try again.")


run()
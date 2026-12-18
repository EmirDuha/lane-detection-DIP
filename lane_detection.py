import cv2
import numpy as np
import matplotlib.pyplot as plt

# Settings
IMAGE_PATH = ["images/road1.png", "images/road2.png", "images/road3.png"]
OUTPUT_DIR = "output"

BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150

ROI_TOP = 0.57
ROI_TOP_LEFT_X = 0.42
ROI_TOP_RIGHT_X = 0.58

HOUGH_RHO = 2
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 50
HOUGH_MIN_LINE_LENGTH = 40
HOUGH_MAX_LINE_GAP = 100

MIN_SLOPE = 0.5
MAX_SLOPE = 2.0

LANE_COLOR = (0, 0, 255)
LANE_THICKNESS = 8
FILL_COLOR = (0, 255, 0)
FILL_OPACITY = 0.3


# Convert a BGR image to grayscale.
def to_grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# Smooth the image with a Gaussian blur to reduce noise.
def blur(image):
    return cv2.GaussianBlur(image, BLUR_KERNEL, 0)


# Find edges with the Canny edge detector.
def detect_edges(image):
    return cv2.Canny(image, CANNY_LOW, CANNY_HIGH)


# Return the corners of the trapezoid in front of the car.
def get_roi_vertices(height, width):
    return np.array([[
        (0, height),
        (int(ROI_TOP_LEFT_X * width), int(ROI_TOP * height)),
        (int(ROI_TOP_RIGHT_X * width), int(ROI_TOP * height)),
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
        rho=HOUGH_RHO,
        theta=HOUGH_THETA,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH,
        maxLineGap=HOUGH_MAX_LINE_GAP,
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
        if not MIN_SLOPE <= abs(slope) <= MAX_SLOPE:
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
    y_top = int(ROI_TOP * height)
    x_bottom = int((y_bottom - intercept) / slope)
    x_top = int((y_top - intercept) / slope)
    return (x_bottom, y_bottom, x_top, y_top)


# Draw the averaged lane lines on the image (in place) and return it.
def draw_lane_lines(image, left_lane, right_lane):
    for lane in (left_lane, right_lane):
        if lane is not None:
            x1, y1, x2, y2 = lane
            cv2.line(image, (x1, y1), (x2, y2), LANE_COLOR, LANE_THICKNESS)
    return image


# Draw the filled lane area and the lane lines on the image.
def draw_lanes(frame, left_lane, right_lane):
    overlay = np.zeros_like(frame)

    if left_lane is not None and right_lane is not None:
        lx1, ly1, lx2, ly2 = left_lane
        rx1, ry1, rx2, ry2 = right_lane
        lane_area = np.array([[(lx1, ly1), (lx2, ly2), (rx2, ry2), (rx1, ry1)]], dtype=np.int32)
        cv2.fillPoly(overlay, lane_area, FILL_COLOR)

    result = cv2.addWeighted(frame, 1.0, overlay, FILL_OPACITY, 0)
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


# Run the full pipeline on one image and return the result.
def process_frame(frame, return_steps=False):
    height, width = frame.shape[:2]

    gray = to_grayscale(frame)
    blurred = blur(gray)
    edges = detect_edges(blurred)
    masked_edges = region_of_interest(edges)
    lines = detect_lines(masked_edges)
    left_segments, right_segments = split_lines(lines, width)
    left_lane = average_lane(left_segments, height)
    right_lane = average_lane(right_segments, height)
    result = draw_lanes(frame, left_lane, right_lane)

    if not return_steps:
        return result

    steps = [
        ("Original", frame),
        ("Grayscale", gray),
        ("Gaussian Blur", blurred),
        ("Canny Edges", edges),
        ("Region of Interest", draw_roi(frame)),
        ("Masked Edges", masked_edges),
        ("Hough Lines", draw_segments(frame, lines)),
        ("Averaged Lanes", draw_lane_lines(frame.copy(), left_lane, right_lane)),
        ("Result", result),
    ]
    return result, steps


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

# Ask the user which image to process, then process and show it.
def run():
    while True:
        print("\nImages:")
        for i, path in enumerate(IMAGE_PATH, start=1):
            print(f"  {i}. {path}")

        choice = input("Enter image number (q to quit): ").strip()
        if choice.lower() == "q":
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(IMAGE_PATH):
            print("Invalid number, try again.")
            continue

        path = IMAGE_PATH[int(choice) - 1]
        frame = cv2.imread(path)
        if frame is None:
            print(f"Could not read image: {path}")
            continue

        result, steps = process_frame(frame, return_steps=True)
        cv2.imwrite(f"{OUTPUT_DIR}/result.png", result)
        show_steps(steps, save_path=f"{OUTPUT_DIR}/steps.png")


run()
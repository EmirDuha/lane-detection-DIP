import numpy as np

# Input / output
IMAGE_PATH = ["images/road1.png", "images/road2.png", "images/road3.png"]
VIDEO_PATH = ["videos/test1_video.mp4", "videos/test2_video.mp4"]
OUTPUT_DIR = "output"

# Preprocessing
BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150

# ROI calibration
DEFAULT_ROI_POINTS = [(0.0, 1.0), (0.42, 0.57), (0.58, 0.57), (1.0, 1.0)]
ROI_POINTS = DEFAULT_ROI_POINTS

# Hough transform
HOUGH_RHO = 2
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 50
HOUGH_MIN_LINE_LENGTH = 40
HOUGH_MAX_LINE_GAP = 100

# Lane filtering
MIN_SLOPE = 0.5
MAX_SLOPE = 2.0

# Drawing
LANE_COLOR = (0, 0, 255)
LANE_THICKNESS = 8
FILL_COLOR = (0, 255, 0)
FILL_OPACITY = 0.3
WARNING_COLOR = (0, 215, 255)

# Video smoothing
SMOOTH_FRAMES = 10
MAX_MISSING_FRAMES = 25
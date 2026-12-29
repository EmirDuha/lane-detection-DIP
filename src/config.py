import numpy as np

# Input / output
IMAGE_PATH = ["images/road1.png", "images/road2.png", "images/road3.png"]

VIDEO_PATH = ["videos/test1_video.mp4", 
              "videos/test2_video.mp4", 
              "videos/test3_video.mp4", 
              "videos/test4_video.mp4", 
              "videos/test5_video.mp4",
              "videos/test6_video.mp4"
              ]

# Videos for curve mode (each camera needs its own warp calibration)
CURVE_VIDEO_PATH = ["videos/test1_video.mp4",
                    "videos/test2_video.mp4",
                    "videos/test4_video.mp4",
                    "videos/test5_video.mp4",
                    "videos/test6_video.mp4"
                    ]

OUTPUT_DIR = "output"

# Image width the pixel-based settings below were tuned for
REFERENCE_WIDTH = 1280

# Preprocessing
BLUR_KERNEL = (5, 5)
CANNY_LOW = 50
CANNY_HIGH = 150

# ROI calibration
DEFAULT_ROI_POINTS = [(0.0, 1.0), (0.42, 0.57), (0.58, 0.57), (1.0, 1.0)]
ROI_POINTS = DEFAULT_ROI_POINTS

# Color mask (white and yellow paint)
WHITE_MIN_LIGHTNESS = 170
WHITE_MIN_CONTRAST = 20    # how much brighter than the road beside it
YELLOW_MIN_B = 140         # LAB b channel, 128 is neutral gray
YELLOW_MIN_CONTRAST = 9    # how much yellower than the road beside it
PAINT_KERNEL_WIDTH = 61    # pixels, must be wider than a lane line

# Bird's-eye view: points on a straight lane, as ratios (bottom left, top left, top right, bottom right)
DEFAULT_WARP_POINTS = [(0.202, 0.944), (0.459, 0.632), (0.543, 0.632), (0.818, 0.944)]  # test4 camera
WARP_POINTS = DEFAULT_WARP_POINTS
WARP_MARGIN = 0.25

# Curve detection (sliding windows, sizes are ratios of the image)
MAX_CURVE_WIDTH = 1280     # wider videos are shrunk to this many pixels for speed
CURVE_WINDOWS = 9
WINDOW_MARGIN = 0.08       # half window width
MIN_WINDOW_FILL = 0.003    # lane pixels needed to move the next window
MAX_WINDOW_FILL = 0.8      # fuller windows are bright road, not a line
MIN_CURVE_SPAN = 0.4       # part of the height the lane pixels must cover
MIN_CURVE_GAP = 0.35       # allowed distance between the two curves
MAX_CURVE_GAP = 0.70
MAX_CURVE_JUMPS = 3        # after this many jumps in a row the road really changed

# Hough transform
HOUGH_RHO = 2
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 50
HOUGH_MIN_LINE_LENGTH = 40
HOUGH_MAX_LINE_GAP = 100

# Lane filtering
MIN_SLOPE = 0.5
MAX_SLOPE = 2.0

# Lane validation (widths and jumps are ratios of image width)
MIN_LANE_WIDTH = 0.35
MAX_LANE_WIDTH = 1.0
MAX_CROSSING = 0.3  # allowed crossing below the lane top, ratio of lane height (ROI top may be above the horizon)
MAX_LANE_JUMP = 0.10

# Lane departure: allowed distance from the lane center, ratio of lane width (0.5 is on the line)
MAX_OFFSET = 0.25

# Drawing
LANE_COLOR = (0, 0, 255)
LANE_THICKNESS = 8
FILL_COLOR = (0, 255, 0)
FILL_OPACITY = 0.3
WARNING_COLOR = (0, 215, 255)
INFO_COLOR = (255, 255, 255)

# Video smoothing
SMOOTH_FRAMES = 10
MAX_MISSING_FRAMES = 25
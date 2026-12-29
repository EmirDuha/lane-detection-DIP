import cv2
import numpy as np

import config
from lane_detection import blur


# How much each pixel stands out from the road beside it (top-hat removes anything wider than the kernel)
def get_contrast(channel):
    kernel_width = max(3, round(config.PAINT_KERNEL_WIDTH * channel.shape[1] / config.REFERENCE_WIDTH))
    kernel = np.ones((1, kernel_width), np.uint8)
    return cv2.morphologyEx(blur(channel), cv2.MORPH_TOPHAT, kernel)


# White paint: bright pixels (L channel of HLS) that are also brighter than the road beside them
def get_white_mask(frame):
    lightness = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)[:, :, 1]
    is_white = cv2.inRange(lightness, config.WHITE_MIN_LIGHTNESS, 255)
    stands_out = cv2.inRange(get_contrast(lightness), config.WHITE_MIN_CONTRAST, 255)
    return cv2.bitwise_and(is_white, stands_out)


# Yellow paint: yellow pixels (b channel of LAB) that are also yellower than the road beside them
def get_yellow_mask(frame):
    yellowness = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)[:, :, 2]
    is_yellow = cv2.inRange(yellowness, config.YELLOW_MIN_B, 255)
    stands_out = cv2.inRange(get_contrast(yellowness), config.YELLOW_MIN_CONTRAST, 255)
    return cv2.bitwise_and(is_yellow, stands_out)


# White and yellow paint together
def get_color_mask(frame):
    return cv2.bitwise_or(get_white_mask(frame), get_yellow_mask(frame))

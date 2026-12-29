import cv2
import numpy as np

import config


# Four road points in the camera view, in pixels
def get_source_points(width, height):
    return np.float32([(x * width, y * height) for x, y in config.WARP_POINTS])


# Where those points land in the bird's-eye view: a rectangle with a margin on both sides
def get_target_points(width, height):
    left = config.WARP_MARGIN * width
    right = width - left
    return np.float32([(left, height), (left, 0), (right, 0), (right, height)])


# Matrices from camera view to bird's-eye view and back
def get_warp_matrices(width, height):
    source = get_source_points(width, height)
    target = get_target_points(width, height)
    to_birdseye = cv2.getPerspectiveTransform(source, target)
    to_camera = cv2.getPerspectiveTransform(target, source)
    return to_birdseye, to_camera


# Apply one of the matrices to an image
def warp(image, matrix):
    height, width = image.shape[:2]
    return cv2.warpPerspective(image, matrix, (width, height))

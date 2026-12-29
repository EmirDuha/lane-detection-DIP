import config
from drawing import get_curve_points


# x where two camera-view lines (x1, y1, x2, y2) meet, None if they are parallel
def get_crossing_x(left_line, right_line):
    (lx1, ly1, lx2, ly2), (rx1, ry1, rx2, ry2) = left_line, right_line
    left_slope = (lx2 - lx1) / (ly2 - ly1)
    right_slope = (rx2 - rx1) / (ry2 - ry1)
    if left_slope == right_slope:
        return None
    y = (rx1 - lx1 + left_slope * ly1 - right_slope * ry1) / (left_slope - right_slope)
    return lx1 + left_slope * (y - ly1)


# Car position in the lane: 0 is the middle, -0.5 is on the left line, 0.5 is on the right line
def get_offset(left_x, right_x, car_x):
    return (car_x - (left_x + right_x) / 2) / (right_x - left_x)


# Offset in straight mode. The car heads to the point where the lanes meet, so that is its x
def get_straight_offset(left_lane, right_lane, width, height):
    car_x = get_crossing_x(left_lane, right_lane)
    if car_x is None or left_lane[0] >= right_lane[0]:
        return None
    return get_offset(left_lane[0], right_lane[0], car_x)


# Offset in curve mode. Lanes may bend, so the meeting point comes from the straight warp points
def get_curve_offset(left_curve, right_curve, width, height):
    bottom_left, top_left, top_right, bottom_right = config.WARP_POINTS
    car_x = get_crossing_x((*bottom_left, *top_left), (*bottom_right, *top_right))
    if car_x is None:
        return None
    left_x = get_curve_points(left_curve, width, height)[-1][0]
    right_x = get_curve_points(right_curve, width, height)[-1][0]
    return get_offset(left_x, right_x, car_x * width)

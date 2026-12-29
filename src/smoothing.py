from collections import deque

import numpy as np
import config


# Return average lane
class LaneSmoother:
    def __init__(self):
        self.history = deque(maxlen=config.SMOOTH_FRAMES)
        self.missing = 0

    # Check if the lane is too far from the recent average
    def is_jump(self, lane, width):
        if not self.history:
            return False
        average = np.mean(self.history, axis=0)
        shift = max(abs(lane[0] - average[0]), abs(lane[2] - average[2]))
        return shift > config.MAX_LANE_JUMP * width

    # Add a lane (a jump counts as missing) and return the average
    def update(self, lane, width):
        if lane is not None and not self.is_jump(lane, width):
            self.history.append(lane)
            self.missing = 0
        else:
            self.missing += 1
            if self.missing > config.MAX_MISSING_FRAMES:
                self.history.clear()

        if not self.history:
            return None
        return self.get_average()

    # Forget the recent lanes and start again
    def reset(self):
        self.history.clear()
        self.missing = 0

    # Average of the recent lanes as pixel points
    def get_average(self):
        return tuple(int(v) for v in np.mean(self.history, axis=0))


# Same smoothing for curves (a, b, c of x = a*y^2 + b*y + c)
class CurveSmoother(LaneSmoother):
    def __init__(self, height):
        super().__init__()
        self.height = height
        self.jumps = 0

    # Check if the curve is too far from the recent average at the bottom or top
    def is_jump(self, curve, width):
        if not self.history:
            return False
        shift = np.polyval(curve - self.get_average(), [0, self.height])
        return np.abs(shift).max() > config.MAX_LANE_JUMP * width

    # Same update, but repeated jumps mean the road really changed, so start again from there
    def update(self, curve, width):
        if curve is not None and self.is_jump(curve, width):
            self.jumps += 1
        else:
            self.jumps = 0
        if self.jumps > config.MAX_CURVE_JUMPS:
            self.reset()
            self.jumps = 0
        return super().update(curve, width)

    # Average of the recent curves
    def get_average(self):
        return np.mean(self.history, axis=0)

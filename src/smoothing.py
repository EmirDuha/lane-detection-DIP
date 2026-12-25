from collections import deque

import numpy as np
import config


# Return average lane
class LaneSmoother:
    def __init__(self):
        self.history = deque(maxlen=config.SMOOTH_FRAMES)
        self.missing = 0

    def update(self, lane):
        if lane is not None:
            self.history.append(lane)
            self.missing = 0
        else:
            self.missing += 1
            if self.missing > config.MAX_MISSING_FRAMES:
                self.history.clear()

        if not self.history:
            return None
        return tuple(int(v) for v in np.mean(self.history, axis=0))
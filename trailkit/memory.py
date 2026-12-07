"""Short-term occupancy memory in the vehicle frame.

The instantaneous BEV loses an obstacle as soon as it leaves the front camera's field of view, which
is exactly when the drone is passing it. This keeps a decaying, ego-motion-compensated copy of the
occupancy channel. Ego motion comes from simulator pose here and from PX4 odometry on the aircraft.
"""
import numpy as np
import cv2


def ego_delta(prev_pos, prev_yaw, pos, yaw):
    """Motion of the vehicle expressed in its previous frame: (dx forward, dy right, dyaw)."""
    c, s = np.cos(prev_yaw), np.sin(prev_yaw)
    d = np.asarray(pos[:2], float) - np.asarray(prev_pos[:2], float)
    dyaw = (yaw - prev_yaw + np.pi) % (2 * np.pi) - np.pi
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], dyaw])


class OccupancyMemory:
    def __init__(self, cfg, decay=.93):
        g = cfg['map']
        self.n = g['size']
        self.decay = decay
        cx = (g['x_max'] - g['x_min']) / self.n
        cy = (g['y_max'] - g['y_min']) / self.n
        # grid (col j, row i) -> metric (x, y) and back
        self.A = np.array([[0, cx, g['x_min'] + .5 * cx], [cy, 0, g['y_min'] + .5 * cy], [0, 0, 1]])
        self.C = np.array([[0, 1 / cy, -g['y_min'] / cy - .5], [1 / cx, 0, -g['x_min'] / cx - .5], [0, 0, 1]])
        self.reset()

    def reset(self):
        self.grid = np.zeros((self.n, self.n), np.float32)

    def update(self, occupancy, delta=None):
        """occupancy: current NxN occupied channel; delta: ego_delta since the previous update."""
        if delta is not None and np.any(delta):
            dx, dy, dpsi = delta
            c, s = np.cos(dpsi), np.sin(dpsi)
            B = np.array([[c, -s, dx], [s, c, dy], [0, 0, 1]])
            M = (self.C @ B @ self.A)[:2].astype(np.float32)
            self.grid = cv2.warpAffine(self.grid, M, (self.n, self.n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.grid = np.maximum(self.grid * self.decay, occupancy.astype(np.float32))
        return self.grid

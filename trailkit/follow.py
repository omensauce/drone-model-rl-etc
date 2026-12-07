"""Task 4: geometric trail follower on the local BEV map.

Pipeline per frame:
  1. For each forward row of the BEV, find contiguous runs of trail evidence and keep the run
     that continues the centreline predicted from the previous frame / the previous row.
  2. Fit a weighted polynomial y(x) (x forward, y right, metres, vehicle frame) to the run centres.
  3. Pure pursuit on y(x): yaw toward the look-ahead point, lateral velocity toward the centreline,
     forward speed reduced for curvature, heading error, weak evidence and (optionally) obstacles.

Inputs are the same observation the RL policy sees ({'map': 6xNxN BEV, 'state': 12}) so it runs
unchanged in the simulator, in live_perception.py (RealSense on the Jetson) and as the base action
for the residual RL tree-avoidance correction (trailkit/residual.py).
Output: normalized [forward, lateral, yaw_rate] in [-1, 1] (scaled by max speed / max yaw rate).
This is a guidance law, not a safety layer.
"""
from dataclasses import dataclass, field
import numpy as np

# BEV channel indices (see bev.fuse)
TRAIL, OCCUPIED, ELEV, CLEARANCE, SEEN, CONF = range(6)
# state vector indices (see env.TrailEnv.obs)
VX, VY, OMEGA, SIN_B, COS_B, RADIUS, HALF, VMAX, AMAX, RESP, WMAX, HEIGHT = range(12)


@dataclass
class FollowerParams:
    trail_thr: float = 0.4        # cell trail probability counted as trail
    min_run_m: float = 0.3        # narrowest accepted trail cross-section
    x_near: float = -0.5          # rows used for the fit [m forward]
    x_far: float = 7.0
    jump_m: float = 1.2           # max allowed centre jump between consecutive rows
    min_rows: int = 3
    cruise: float = 0.85          # fraction of max speed on a straight, confident trail
    min_speed: float = 0.25
    lookahead_min: float = 1.6
    lookahead_max: float = 4.0
    lookahead_per_mps: float = 1.3
    k_yaw: float = 1.6            # yaw rate [rad/s] per rad of pursuit angle
    k_lat: float = 0.9            # lateral speed [m/s] per metre of centreline offset
    max_lat: float = 0.6          # lateral command limit (normalized)
    k_curv: float = 1.2           # speed reduction per 1/m curvature
    smooth: float = 0.5           # EMA on fitted centreline coefficients (0 = none)
    lost_decay: float = 0.85      # per-step speed decay when the trail is not seen
    lost_steps_search: int = 6    # after this many blind steps, rotate toward GPS bearing
    obstacle_slowdown: bool = True
    stop_dist: float = 0.6        # occupied cell this close in the swept corridor -> stop
    slow_dist: float = 3.0


@dataclass
class TrailEstimate:
    ok: bool
    coef: np.ndarray              # polynomial in x, highest power first (np.polyval)
    rows: int
    x_span: float
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x, y, weight


class TrailFollower:
    def __init__(self, cfg, params=None):
        g = cfg['map']
        self.p = params or FollowerParams()
        n = g['size']
        self.xs = g['x_min'] + (np.arange(n) + .5) * (g['x_max'] - g['x_min']) / n
        self.ys = g['y_min'] + (np.arange(n) + .5) * (g['y_max'] - g['y_min']) / n
        self.dy = (g['y_max'] - g['y_min']) / n
        self.reset()

    def reset(self):
        self.coef = None          # smoothed centreline, vehicle frame
        self.lost = 0
        self.last = np.zeros(3, np.float32)
        self.estimate = None

    # ------------------------------------------------------------------ perception -> centreline
    def centreline(self, bev):
        p = self.p
        tp, seen, conf = bev[TRAIL], bev[SEEN], bev[CONF]
        rows = np.flatnonzero((self.xs >= p.x_near) & (self.xs <= p.x_far))
        prior = self.coef
        pts = []
        pred = None
        for i in rows:                                   # near -> far
            on = (tp[i] >= p.trail_thr) & (seen[i] > .5)
            if not on.any():
                continue
            # contiguous runs of trail cells
            d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
            starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            best, best_score = None, -np.inf
            guess = pred if pred is not None else (np.polyval(prior, self.xs[i]) if prior is not None else 0.)
            for s, e in zip(starts, ends):
                w = tp[i, s:e]
                mass = w.sum() * self.dy
                if mass < p.min_run_m:
                    continue
                c = float((w * self.ys[s:e]).sum() / w.sum())
                score = mass - 1.5 * abs(c - guess)
                if score > best_score:
                    best, best_score = (c, mass * float(conf[i, s:e].mean())), score
            if best is None or (pred is not None and abs(best[0] - pred) > p.jump_m):
                continue
            pred = best[0]
            pts.append((self.xs[i], best[0], best[1]))
        pts = np.array(pts) if pts else np.zeros((0, 3))
        if len(pts) < p.min_rows:
            return TrailEstimate(False, None, len(pts), 0., pts)
        x, y, w = pts.T
        span = float(x.max() - x.min())
        deg = 2 if (span >= 3. and len(pts) >= 6) else 1 if span >= 1. else 0
        coef = np.polyfit(x, y, deg, w=np.sqrt(w))
        if deg == 2:                                     # bound curvature to something flyable
            coef[0] = np.clip(coef[0], -.25, .25)
        coef = np.concatenate([np.zeros(3 - len(coef)), coef])
        return TrailEstimate(True, coef, len(pts), span, pts)

    # ------------------------------------------------------------------ control law
    def __call__(self, obs, offset=0., speed_scale=1.):
        self.update(obs)
        return self.command(obs, offset, speed_scale)

    def update(self, obs):
        """Perception step: refresh the smoothed centreline. Call exactly once per observation."""
        p = self.p
        est = self.centreline(obs['map'])
        self.estimate = est
        if est.ok:
            self.lost = 0
            self.coef = est.coef if self.coef is None else p.smooth * self.coef + (1 - p.smooth) * est.coef
        else:
            self.lost += 1
            if self.lost > 3 * p.lost_steps_search:
                self.coef = None

    def descriptor(self):
        """Compact trail summary for the RL policy: [seen now, steps lost/10, offset y(0), heading, y(3 m)]."""
        if self.coef is None:
            return np.array([0, min(self.lost, 30) / 10, 0, 0, 0], np.float32)
        ok = float(self.estimate is not None and self.estimate.ok)
        c = self.coef
        return np.array([ok, min(self.lost, 30) / 10, np.clip(np.polyval(c, 0.), -5, 5),
                         np.arctan(np.polyval(np.polyder(c), 0.)), np.clip(np.polyval(c, 3.), -5, 5)], np.float32)

    def command(self, obs, offset=0., speed_scale=1.):
        """Control step. offset: track a line shifted this many metres right of the trail centre
        (used by the RL tree-avoidance correction); speed_scale multiplies the forward speed."""
        p, s, bev, est = self.p, obs['state'], obs['map'], self.estimate
        vmax, wmax = max(float(s[VMAX]), 1e-3), max(float(s[WMAX]), 1e-3)
        speed = float(np.hypot(s[VX], s[VY]))
        if self.coef is None or self.lost > p.lost_steps_search:
            # no usable trail: slow down and turn toward the GPS bearing to re-acquire
            bearing = float(np.arctan2(s[SIN_B], s[COS_B]))
            fwd = self.last[0] * p.lost_decay
            cmd = np.array([fwd * min(speed_scale, 1.), 0., np.clip(.8 * bearing / wmax, -.5, .5)], np.float32)
            self.last = cmd
            return cmd
        coef = self.coef.copy()
        coef[-1] += offset
        L = float(np.clip(p.lookahead_min + p.lookahead_per_mps * speed, p.lookahead_min, p.lookahead_max))
        y0 = float(np.polyval(coef, 0.))
        yL = float(np.polyval(coef, L))
        alpha = float(np.arctan2(yL, L))                  # pursuit angle, + = right
        curv = abs(2 * coef[0]) / (1 + np.polyval(np.polyder(coef), L / 2) ** 2) ** 1.5
        trust = min(1., est.rows / 8) if est.ok else max(.3, 1 - .15 * self.lost)
        v = vmax * p.cruise * trust / (1 + p.k_curv * curv) * np.cos(np.clip(alpha, -1.2, 1.2)) ** 2
        v = max(v, p.min_speed * vmax) if est.ok else v
        v *= speed_scale
        if p.obstacle_slowdown:
            v *= self.obstacle_factor(bev, s)
        lat = np.clip(p.k_lat * y0 / vmax, -p.max_lat, p.max_lat)
        yaw = np.clip(p.k_yaw * alpha / wmax, -1, 1)
        cmd = np.array([np.clip(v / vmax, 0, 1), lat, yaw], np.float32)
        if not est.ok:
            cmd[0] *= p.lost_decay ** self.lost
        self.last = cmd
        return cmd

    def obstacle_factor(self, bev, s):
        """Scale forward speed by distance to observed occupancy in the swept corridor ahead."""
        p = self.p
        corridor = (np.abs(self.ys) <= float(s[RADIUS]) + .1)[None, :] & (self.xs > 0)[:, None]
        hit = corridor & (bev[OCCUPIED] > .5)
        if not hit.any():
            return 1.
        d = float(self.xs[np.flatnonzero(hit.any(1))[0]])
        return float(np.clip((d - p.stop_dist) / (p.slow_dist - p.stop_dist), 0, 1))

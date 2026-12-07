"""Controller-agnostic episode runner used to compare the heuristic, trail follower and residual RL."""
from collections import Counter
from statistics import mean
import numpy as np
from .env import TrailEnv, baseline


class Heuristic:
    """Original centroid heuristic from env.baseline, wrapped in the controller interface."""
    def __init__(self, cfg): self.cfg = cfg
    def reset(self): pass
    def __call__(self, obs): return baseline(obs, self.cfg)


def run_episode(cfg, controller, seed, predictor=None, seed_offset=2000000, observer=None, env=None):
    """controller: object with reset() and __call__(obs) -> normalized action."""
    env = env or TrailEnv(cfg, predictor=predictor, seed_offset=seed_offset)
    obs, _ = env.reset(seed=seed)
    controller.reset()
    errors, total, min_clear = [], 0., np.inf
    terminated = truncated = False
    info = dict(collision=False, success=False, progress=0.)
    while not (terminated or truncated):
        action = controller(obs, env=env) if getattr(controller, 'uses_pose', False) else controller(obs)
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        errors.append(info['lateral_error'])
        min_clear = min(min_clear, env.scene.clearance(env.pos, env.half))
        if observer is not None:
            observer(env, obs, action, r, total)
    end = ('collision' if info['collision'] else 'success' if info['success']
           else 'lost trail' if terminated else 'timeout')
    return dict(seed=seed, success=bool(info['success']), collision=bool(info['collision']), end_reason=end,
                mean_error_m=float(np.mean(errors)), progress_m=float(info['progress']), reward=float(total),
                steps=len(errors), min_clearance_m=float(min_clear))


def summarize(rows):
    return dict(episodes=len(rows),
                success_rate=mean(r['success'] for r in rows),
                collision_rate=mean(r['collision'] for r in rows),
                endings=dict(Counter(r['end_reason'] for r in rows)),
                mean_progress_m=mean(r['progress_m'] for r in rows),
                mean_lateral_error_m=mean(r['mean_error_m'] for r in rows),
                mean_return=mean(r['reward'] for r in rows),
                mean_steps=mean(r['steps'] for r in rows))

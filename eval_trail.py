"""Compare trail controllers on matched held-out simulator seeds.

  python eval_trail.py --episodes 60                       # heuristic vs trail follower
  python eval_trail.py --controllers follower residual     # + RL tree correction
  python eval_trail.py --mode modified --segmentation      # bigger/slower drone, frozen U-Net perception
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

CHOICES = ['heuristic', 'follower', 'follower_noslow', 'residual']


def make(name, cfg, residual_path):
    from trailkit.evaluation import Heuristic
    from trailkit.follow import TrailFollower, FollowerParams
    if name == 'heuristic':
        return Heuristic(cfg)
    if name == 'follower':
        return TrailFollower(cfg)
    if name == 'follower_noslow':
        return TrailFollower(cfg, FollowerParams(obstacle_slowdown=False))
    if name == 'residual':
        from trailkit.residual import ResidualController
        return ResidualController.load(cfg, residual_path)
    raise ValueError(name)


def init(mode, horizon, segmentation, residual_path):
    global cfg, predictor, controllers
    import cv2, torch
    torch.set_num_threads(1); cv2.setNumThreads(1)
    from trailkit.core import config
    cfg = config()
    if horizon:
        cfg['rl']['episode_steps'] = horizon
    if mode == 'modified':
        cfg['drone'].update(size_m=[.75, .75, .22], response_s=.45, max_accel_mps2=1.2)
    predictor = None
    if segmentation:
        from trailkit.model import Predictor
        predictor = Predictor(segmentation, 'cpu', (cfg['image']['width'], cfg['image']['height']))
    controllers = {}
    globals()['residual_path'] = residual_path


def work(task):
    from trailkit.evaluation import run_episode
    name, seed = task
    if name not in controllers:
        controllers[name] = make(name, cfg, residual_path)
    return dict(run_episode(cfg, controllers[name], seed, predictor), method=name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--controllers', nargs='+', choices=CHOICES, default=['heuristic', 'follower'])
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--first-seed', type=int, default=7100)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--mode', choices=['nominal', 'modified'], default='nominal')
    ap.add_argument('--horizon', type=int)
    ap.add_argument('--segmentation', type=Path, nargs='?', const=Path('data/checkpoints/segmentation_joint.pt'),
                    help='use this frozen U-Net checkpoint instead of noisy oracle labels')
    ap.add_argument('--residual', type=Path, default=Path('data/checkpoints/residual_policy.zip'))
    ap.add_argument('--output', type=Path)
    a = ap.parse_args()
    from trailkit.evaluation import summarize
    tasks = [(c, a.first_seed + e) for e in range(a.episodes) for c in a.controllers]
    with ProcessPoolExecutor(a.workers, initializer=init,
                             initargs=(a.mode, a.horizon, str(a.segmentation) if a.segmentation else None,
                                       str(a.residual))) as pool:
        rows = list(pool.map(work, tasks))
    summary = {c: summarize([r for r in rows if r['method'] == c]) for c in a.controllers}
    for c, s in summary.items():
        print(f"{c:16s} success {s['success_rate']:.0%}  collision {s['collision_rate']:.0%}  "
              f"progress {s['mean_progress_m']:.1f} m  lat.err {s['mean_lateral_error_m']:.2f} m  "
              f"endings {s['endings']}")
    out = a.output or Path('data') / f'trail_eval_{a.mode}{"_seg" if a.segmentation else ""}.json'
    out.write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()}, summary=summary, episodes=rows), indent=1))
    print('saved', out)


if __name__ == '__main__':
    main()

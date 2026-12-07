"""Parallel version of synthetic.generate (identical samples per scene seed).

  python generate_synthetic.py --scenes 100 --pairs 50 --workers 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path


def one(args):
    cfg, root, i, m = args
    import cv2
    cv2.setNumThreads(1)
    from trailkit.synthetic import generate_scene
    generate_scene(cfg, root, i, m)
    return i


def main():
    from trailkit.core import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cfg = config()
    ap.add_argument('--scenes', type=int, default=cfg['synthetic']['scenes'])
    ap.add_argument('--pairs', type=int, default=cfg['synthetic']['pairs_per_scene'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--root', type=Path, default=Path(os.getenv('TRAIL_DATA', 'data')) / 'prepared')
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        for k, i in enumerate(pool.map(one, [(cfg, a.root, i, a.pairs) for i in range(a.scenes)]), 1):
            if k % 10 == 0 or k == a.scenes:
                print(f'{k}/{a.scenes} scenes', flush=True)


if __name__ == '__main__':
    main()

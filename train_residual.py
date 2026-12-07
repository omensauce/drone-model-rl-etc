"""Train the residual PPO tree-avoidance correction on top of the trail follower.

  python train_residual.py --steps 2000000 --envs 24
  python train_residual.py --steps 1000000 --resume data/checkpoints/residual_policy.zip
"""
import argparse
from pathlib import Path
import torch
from trailkit.core import config
from trailkit.residual import train_residual, export_onnx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, default=2_000_000)
    ap.add_argument('--envs', type=int, default=24)
    ap.add_argument('--out', type=Path, default=Path('data/checkpoints/residual_policy.zip'))
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--tensorboard', type=Path)
    a = ap.parse_args()
    cfg = config()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    train_residual(cfg, a.out, a.steps, a.envs, a.resume, 'cuda' if torch.cuda.is_available() else 'cpu',
                   str(a.tensorboard) if a.tensorboard else None)
    print('exported', export_onnx(a.out, a.out.with_suffix('.onnx'), cfg))


if __name__ == '__main__':
    main()

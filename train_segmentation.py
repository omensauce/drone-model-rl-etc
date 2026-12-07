"""Train TrailNet on several prepared roots at once (e.g. synthetic + Freiburg) on the GPU.

  python train_segmentation.py --roots data/prepared data/freiburg/prepared --out data/checkpoints/segmentation_joint.pt

Checkpoint selection: mean over sources of validation trail IoU. Real sources are oversampled so
that a small real set is not drowned by synthetic frames. Reports per-source test metrics.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from trailkit.core import config, write_json
from trailkit.model import Samples, TrailNet, loss_fn, evaluate


def per_source(roots, split, augment=False):
    out = {}
    for root in roots:
        for src in sorted({json.loads(p.read_text())['source'] for p in Path(root).rglob('meta.json')}):
            try:
                out[src] = Samples(root, split, augment, [src])
            except ValueError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--roots', nargs='+', type=Path, default=[Path('data/prepared'), Path('data/freiburg/prepared')])
    ap.add_argument('--out', type=Path, default=Path('data/checkpoints/segmentation_joint.pt'))
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--steps-per-epoch', type=int, default=600)
    ap.add_argument('--init', type=Path)
    a = ap.parse_args()
    cfg = config()
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    train = per_source(a.roots, 'train', True)
    val = per_source(a.roots, 'val')
    test = per_source(a.roots, 'test')
    print({k: len(v) for k, v in train.items()}, {k: len(v) for k, v in val.items()})
    ds = ConcatDataset(list(train.values()))
    weights = np.concatenate([np.full(len(d), 1 / len(d)) for d in train.values()])   # equal mass per source
    sampler = WeightedRandomSampler(weights, a.steps_per_epoch * a.batch, replacement=True)
    loader = DataLoader(ds, a.batch, sampler=sampler, num_workers=6, pin_memory=True, persistent_workers=True)
    net = TrailNet().to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * a.steps_per_epoch)
    best = -1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(a.epochs):
        net.train(); total = 0.
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                loss = loss_fn(net(x).float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); total += loss.item()
        scores = {k: evaluate(net, DataLoader(v, 8, num_workers=2), dev) for k, v in val.items()}
        score = float(np.mean([s['trail_iou'] for s in scores.values()]))
        print(epoch + 1, round(total / a.steps_per_epoch, 4),
              {k: (round(s['trail_iou'], 3), round(s['mean_iou'], 3)) for k, s in scores.items()}, flush=True)
        if score > best:
            best = score; torch.save(net.state_dict(), a.out)
    net.load_state_dict(torch.load(a.out, map_location=dev, weights_only=True))
    result = {k: evaluate(net, DataLoader(v, 8, num_workers=2), dev) for k, v in test.items()}
    for k, s in result.items():
        print(f'TEST {k}: trail IoU {s["trail_iou"]:.3f} mean IoU {s["mean_iou"]:.3f} per class {np.round(s["per_class"], 3).tolist()}')
    write_json(a.out.with_suffix('.metrics.json'), dict(roots=[str(r) for r in a.roots], best_val=best, test=result))


if __name__ == '__main__':
    main()

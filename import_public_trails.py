"""Import public trail datasets (YCOR, Hiking Trail, RELLIS-3D) into the project's 5-class format.

Classes follow trailkit.core.CLASSES: 0 other_ground, 1 trail, 2 vegetation, 3 obstacle, 4 sky, 255 ignore.
Mapping convention matches the Freiburg import: grass -> other_ground, bushes/trees -> vegetation,
trunks/rocks/structures -> obstacle. Unlabelled pixels -> 255.

    python import_public_trails.py --data ../datasets/trails ycor hiking rellis

Writes CSV manifests to data/public/manifests and samples to data/public/prepared (RGB only, no depth).
Train on them with:  python train_segmentation.py --roots data/prepared data/freiburg/prepared data/public/prepared
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
from trailkit.core import config
from trailkit.acquire import write_manifest, import_manifest

# YCOR (Yamaha-CMU) colour palette, checked against the masks: 9 colours present.
YCOR_MAP = {
    '178,176,153': 1,   # smooth trail
    '156,76,30': 1,     # rough trail
    '128,255,0': 0,     # traversable grass
    '255,0,128': 0,     # puddle
    '0,160,0': 2,       # non-traversable low vegetation
    '40,80,0': 2,       # high vegetation
    '255,0,0': 3,       # obstacle
    '1,88,255': 4,      # sky
    '255,255,255': 255, # void
}
# Hiking Trail (Roboflow "arboretum-less-classes") category names.
HIKING_MAP = {'rocky-trail': 1, 'rough-trail': 1, 'grass': 0, 'vegetation': 2,
              'rock': 3, 'structure': 3, 'tree-trunk': 3}
# RELLIS-3D label ids (ontology.yaml). Surfaces dirt/asphalt/concrete/mud are counted as trail:
# an approximation, the drivable surface is the trail in these scenes. Kept as a separate source.
RELLIS_MAP = {0: 255, 1: 1, 10: 1, 23: 1, 33: 1,
              3: 0, 6: 0, 31: 0, 34: 0,
              4: 2, 19: 2,
              5: 3, 8: 3, 9: 3, 12: 3, 15: 3, 17: 3, 18: 3, 27: 3,
              7: 4}
SPLIT = {'train': 'train', 'valid': 'val', 'val': 'val', 'test': 'test'}
IDENTITY = json.dumps({str(v): v for v in [0, 1, 2, 3, 4]})


def ycor_rows(root):
    rows = []
    for lab in sorted((root / 'yamaha_v0').glob('*/*/labels.png')):
        split = SPLIT[lab.parent.parent.name]
        rows.append(dict(source='ycor', group=lab.parent.name, split=split, view='front',
                         rgb=str(lab.parent / 'rgb.jpg'), mask=str(lab), mapping_json=json.dumps(YCOR_MAP)))
    return rows


def hiking_rows(root):
    """Rasterise COCO polygons to class-id PNGs (larger regions first, so small ones stay on top)."""
    rows, out = [], root / '_masks'
    for sdir in sorted(p for p in root.iterdir() if p.is_dir() and p.name in SPLIT):
        coco = json.loads((sdir / '_annotations.coco.json').read_text())
        cls = {c['id']: HIKING_MAP.get(c['name']) for c in coco['categories']}
        anns = defaultdict(list)
        for a in coco['annotations']:
            anns[a['image_id']].append(a)
        (out / sdir.name).mkdir(parents=True, exist_ok=True)
        for im in coco['images']:
            m = np.full((im['height'], im['width']), 255, np.uint8)
            for a in sorted(anns[im['id']], key=lambda a: -a.get('area', 0)):
                c = cls.get(a['category_id'])
                if c is None or not isinstance(a.get('segmentation'), list):
                    continue
                polys = [np.round(np.array(s).reshape(-1, 2)).astype(np.int32) for s in a['segmentation'] if len(s) >= 6]
                if polys:
                    cv2.fillPoly(m, polys, int(c))
            if (m == 255).all():
                continue
            mp = out / sdir.name / (Path(im['file_name']).stem + '.png')
            cv2.imwrite(str(mp), m)
            # Roboflow augments each original several times: group by original frame name
            group = im['file_name'].split('.rf.')[0]
            rows.append(dict(source='hiking', group=group, split=SPLIT[sdir.name], view='front',
                             rgb=str(sdir / im['file_name']), mask=str(mp), mapping_json=IDENTITY))
    return rows


def rellis_rows(root):
    """Uses the official split lists (pylon_camera_node/<frame>.jpg  pylon_camera_node_label_id/<frame>.png)."""
    rows = []
    mapping = json.dumps({str(k): v for k, v in RELLIS_MAP.items()})
    for split in ['train', 'val', 'test']:
        lst = next(iter(sorted(root.rglob(f'{split}.lst'))), None)
        if lst is None:
            raise FileNotFoundError(f'RELLIS split list {split}.lst not found under {root}')
        for line in lst.read_text().split('\n'):
            parts = line.split()
            if len(parts) != 2:
                continue
            rgb = next(iter(root.rglob(parts[0])), None) if not (root / parts[0]).exists() else root / parts[0]
            lab = next(iter(root.rglob(parts[1])), None) if not (root / parts[1]).exists() else root / parts[1]
            if rgb is None or lab is None:
                continue
            seq = Path(parts[0]).parts[0]   # sequence id 00000..00004
            rows.append(dict(source='rellis', group=seq, split=split, view='front',
                             rgb=str(rgb), mask=str(lab), mapping_json=mapping))
    return rows


BUILDERS = {'ycor': ('ycor', ycor_rows), 'hiking': ('hiking_trail', hiking_rows), 'rellis': ('rellis3d', rellis_rows)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('datasets', nargs='+', choices=list(BUILDERS))
    ap.add_argument('--data', type=Path, default=Path('../datasets/trails'))
    ap.add_argument('--out', type=Path, default=Path('data/public'))
    a = ap.parse_args()
    cfg = config()
    for name in a.datasets:
        folder, build = BUILDERS[name]
        rows = build((a.data / folder).resolve())
        man = a.out / 'manifests' / f'{name}.csv'
        write_manifest(man, rows)
        counts = defaultdict(int)
        for r in rows:
            counts[r['split']] += 1
        print(name, dict(counts), '->', man)
        print(name, 'imported', import_manifest(man, a.out / 'prepared', cfg))

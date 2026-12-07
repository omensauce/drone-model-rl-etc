"""Live demo of trail tracking (task 4) + RL tree correction (task 5) on a laptop screen.

Two RealSense cameras, as on the drone: FRONT (pitched ~18 deg down) and BOTTOM (looking straight
down, image top = drone forward). Each RGB frame -> U-Net trail segmentation; both depth images +
probabilities -> one bird's-eye map (BEV); follower finds the trail centreline; RL policy shifts the
tracked line around obstacles. Nothing is sent to a flight controller.

  python demo_realsense.py --list                                   # show connected camera serials
  python demo_realsense.py realsense --front 123456 --bottom 654321 # two cameras, hand-held rig
  python demo_realsense.py realsense --bottom 654321                # bottom camera only
  python demo_realsense.py sim                                      # no cameras: simulated flight
  python demo_realsense.py sample                                   # kit sample frames
Options: --no-rl (follower only), --record DIR (save RGB-D frames for labelling), --video out.mp4,
         --snapshots DIR (save PNG every N frames, no window).  Keys: q / Esc quits.
"""
import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from trailkit.bev import fuse
from trailkit.core import config, crop_resize, save_sample
from trailkit.model import Predictor
from trailkit.follow import TrailFollower, TRAIL, OCCUPIED, SEEN

BEV_PX = 384
CAM_W, CAM_H = 480, 288


# ----------------------------------------------------------------------------- display
class Display:
    """cv2 window if this OpenCV build has GUI support, otherwise a matplotlib window."""
    def __init__(self, title, snapshots=None, every=15, video=None):
        self.title, self.snapshots, self.every, self.n, self.closed = title, snapshots, every, 0, False
        self.writer, self.video, self.mode = None, video, None
        if snapshots:
            Path(snapshots).mkdir(parents=True, exist_ok=True)
            self.mode = 'files'
            return
        try:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            self.mode = 'cv2'
        except cv2.error:
            import matplotlib.pyplot as plt
            plt.ion()
            self.plt = plt
            self.fig = plt.figure(title, figsize=(12, 7))
            self.fig.canvas.mpl_connect('close_event', lambda e: setattr(self, 'closed', True))
            self.fig.canvas.mpl_connect('key_press_event',
                                        lambda e: setattr(self, 'closed', e.key in ('q', 'escape')))
            self.ax = self.fig.add_axes([0, 0, 1, 1]); self.ax.axis('off'); self.im = None
            self.mode = 'mpl'

    def show(self, rgb):
        self.n += 1
        if self.video:
            if self.writer is None:
                self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*'mp4v'), 10,
                                              (rgb.shape[1], rgb.shape[0]))
            self.writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if self.mode == 'files':
            if self.n % self.every == 1 or self.every == 1:
                cv2.imwrite(str(Path(self.snapshots) / f'frame_{self.n:05d}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        elif self.mode == 'cv2':
            cv2.imshow(self.title, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27) or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                self.closed = True
        else:
            if self.im is None:
                self.im = self.ax.imshow(rgb)
            else:
                self.im.set_data(rgb)
            self.plt.pause(.001)
        return not self.closed

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.mode == 'cv2':
            cv2.destroyAllWindows()


# ----------------------------------------------------------------------------- drawing
def overlay(rgb, prob, label):
    out = rgb.astype(np.float32)
    if prob is not None:
        t = prob[..., 1:2]; o = prob[..., 3:4]
        out = out * (1 - .55 * t) + np.array([60, 230, 60]) * .55 * t
        out = out * (1 - .35 * o) + np.array([240, 60, 50]) * .35 * o
    out = cv2.resize(np.clip(out, 0, 255).astype(np.uint8), (CAM_W, CAM_H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (0, 0), (CAM_W, 26), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def draw_bev(bev, cfg, follower, memory=None, offset=0., command=None, radius=.645):
    g, n = cfg['map'], bev.shape[1]
    img = np.zeros((n, n, 3), np.float32); img[:] = (22, 28, 38)
    img[bev[SEEN] > .5] = (38, 58, 76)
    t = np.clip(bev[TRAIL], 0, 1)[..., None]
    img = img * (1 - t) + np.array([70, 200, 90]) * t
    if memory is not None:
        m = (memory > .25)[..., None] & ~(bev[OCCUPIED] > .5)[..., None]
        img = np.where(m, np.array([235, 150, 40]) * np.clip(memory, 0, 1)[..., None] + img * (1 - np.clip(memory, 0, 1)[..., None]), img)
    img[bev[OCCUPIED] > .5] = (235, 70, 60)
    img = cv2.resize(np.uint8(img[::-1]), (BEV_PX, BEV_PX), interpolation=cv2.INTER_NEAREST)

    def px(x, y):
        return (int((y - g['y_min']) / (g['y_max'] - g['y_min']) * BEV_PX),
                int(BEV_PX - (x - g['x_min']) / (g['x_max'] - g['x_min']) * BEV_PX))
    s = BEV_PX / (g['x_max'] - g['x_min'])
    for r in range(2, 11, 2):                                 # range rings every 2 m
        cv2.circle(img, px(0, 0), int(r * s), (70, 80, 95), 1, cv2.LINE_AA)
    est = follower.estimate
    if follower.coef is not None:
        xs = np.linspace(-1, 8, 40)
        cv2.polylines(img, [np.array([px(x, np.polyval(follower.coef, x)) for x in xs], np.int32)], False,
                      (255, 220, 60), 2, cv2.LINE_AA)
        if abs(offset) > .02:
            cv2.polylines(img, [np.array([px(x, np.polyval(follower.coef, x) + offset) for x in xs], np.int32)], False,
                          (80, 220, 255), 2, cv2.LINE_AA)
    if est is not None:
        for x, y, _ in est.points:
            cv2.circle(img, px(x, y), 2, (255, 255, 255), -1)
    cv2.circle(img, px(0, 0), int(radius * s), (255, 255, 255), 1, cv2.LINE_AA)   # drone footprint
    if command is not None:
        tip = px(1.5 * command[0], 1.5 * command[1])
        cv2.arrowedLine(img, px(0, 0), tip, (255, 255, 255), 2, cv2.LINE_AA, tipLength=.25)
    return img


def text_panel(lines, w, h):
    p = np.zeros((h, w, 3), np.uint8); p[:] = (16, 20, 28)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(p, txt, (12, 30 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, .58, col, 1, cv2.LINE_AA)
    return p


def compose(front, bottom, bev_img, lines):
    top = np.hstack([front, bottom])
    panel = text_panel(lines, top.shape[1] - BEV_PX, BEV_PX)
    return np.vstack([top, np.hstack([bev_img, panel])])


def status_lines(follower, controller, command, fps, extra=()):
    est = follower.estimate
    W, G, Y, R, C = (230, 230, 230), (90, 230, 110), (255, 220, 60), (255, 100, 90), (80, 220, 255)
    ok = est is not None and est.ok
    lines = [(f'{fps:4.1f} FPS', W),
             (f'TRAIL: {"tracking" if ok else "LOST"}  rows {est.rows if est else 0}', G if ok else R)]
    if follower.coef is not None:
        lines.append((f'offset to centre {np.polyval(follower.coef, 0):+.2f} m   '
                      f'heading {np.degrees(np.arctan(np.polyval(np.polyder(follower.coef), 0))):+.0f} deg', Y))
    if hasattr(controller, 'last_action'):
        a = controller.last_action
        lines.append((f'RL correction: shift {1.5 * a[0]:+.2f} m  speed x{min(1, 1 + a[1]):.2f}  yaw {a[2]:+.2f}', C))
    else:
        lines.append(('RL correction: off (follower only)', (150, 150, 150)))
    if command is not None:
        lines.append((f'COMMAND fwd {command[0]:+.2f}  lat {command[1]:+.2f}  yaw {command[2]:+.2f}', W))
    lines += [(e, W) for e in extra]
    lines += [('', W), ('yellow: trail centre  cyan: RL-shifted path', (150, 150, 150)),
              ('green: trail  red: obstacle  orange: memory', (150, 150, 150)), ('q / Esc: quit', (150, 150, 150))]
    return lines


# ----------------------------------------------------------------------------- pipeline
def bench_state(cfg):
    d = cfg['drone']
    radius = float(np.linalg.norm(np.asarray(d['size_m'][:2]) / 2) + d['margin_m'])
    half = d['size_m'][2] / 2 + d['margin_m']
    return np.array([0, 0, 0, 0, 1, radius, half, d['max_speed_mps'], d['max_accel_mps2'], d['response_s'],
                     d['max_yaw_rate_rad_s'], d['height_agl_m']], np.float32)


def make_controller(cfg, residual):
    if residual and Path(residual).exists():
        from trailkit.residual import ResidualController
        c = ResidualController.load(cfg, residual)
        return c, c.follower
    if residual:
        print(f'{residual} not found: follower only')
    f = TrailFollower(cfg)
    return f, f


def realsense_list():
    import pyrealsense2 as rs
    devs = rs.context().query_devices()
    if not devs.size():
        print('No RealSense cameras found (USB 3 port/cable?)')
    for d in devs:
        print(d.get_info(rs.camera_info.name), 'serial', d.get_info(rs.camera_info.serial_number),
              'USB', d.get_info(rs.camera_info.usb_type_descriptor))


def run_cameras(a, cfg, display):
    """realsense / sample modes: frames from real cameras (or files) -> full pipeline."""
    w, h = cfg['image']['width'], cfg['image']['height']
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    seg = Predictor(a.checkpoint, dev, (w, h))
    controller, follower = make_controller(cfg, None if a.no_rl else a.residual)
    state = bench_state(cfg)
    cams = {'front': dict(pitch_down_deg=a.front_pitch, offset_m=a.front_offset),
            'bottom': dict(pitch_down_deg=90., offset_m=a.bottom_offset)}
    if a.mode == 'realsense':
        from live_perception import realsense_frames
        sources = {k: realsense_frames(s, None) for k, s in (('front', a.front), ('bottom', a.bottom)) if s}
        if not sources:
            raise SystemExit('Give --front and/or --bottom serial (see --list)')
    else:
        def sample(view):
            p = Path('examples/sample') / view
            m = json.loads((p / 'meta.json').read_text())
            rgb = cv2.cvtColor(cv2.imread(str(p / 'rgb.jpg')), cv2.COLOR_BGR2RGB)
            d = cv2.imread(str(p / 'depth_mm.png'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
            cams[view] = m['camera']
            while True:
                yield rgb, d, m['K'], 0, None, perf_counter()
        sources = {'front': sample('front'), 'bottom': sample('bottom')}
    n, t_last, fps = 0, perf_counter(), 0.
    try:
        while True:
            frames, views = [], {}
            for name, src in sources.items():
                rgb, depth, K, number, _, _ = next(src)
                rgb, depth, _, K, _ = crop_resize(rgb, depth, None, w, h, K)
                prob = seg(rgb)
                prob[~rgb.any(axis=2)] = 0
                frames.append((depth, prob, K, cams[name]))
                views[name] = (rgb, prob)
                if a.record and n % a.record_every == 0:
                    save_sample(a.record, f'{name}/{n:06d}', rgb, depth, None,
                                dict(source='own', group=a.record.name, split='unassigned', view=name, K=K,
                                     camera=cams[name], depth_type='axial'), cfg['image']['max_depth_m'])
            bev = fuse(frames, cfg)
            command = controller({'map': bev, 'state': state})
            mem = controller.c.memory.grid if hasattr(controller, 'c') else None
            offset = 1.5 * float(controller.last_action[0]) if hasattr(controller, 'last_action') else 0.
            now = perf_counter(); fps = .8 * fps + .2 / max(now - t_last, 1e-3); t_last = now
            blank = np.zeros((CAM_H, CAM_W, 3), np.uint8)
            fr = overlay(*views['front'], 'FRONT camera') if 'front' in views else overlay(blank, None, 'FRONT: not connected')
            bo = overlay(*views['bottom'], 'BOTTOM camera') if 'bottom' in views else overlay(blank, None, 'BOTTOM: not connected')
            extra = [f'recording -> {a.record}'] if a.record else []
            img = compose(fr, bo, draw_bev(bev, cfg, follower, mem, offset, command, state[5]),
                          status_lines(follower, controller, command, fps, extra))
            n += 1
            if not display.show(img) or (a.frames and n >= a.frames):
                break
    except KeyboardInterrupt:
        pass
    finally:
        for s in sources.values():
            s.close()


class _Tap:
    """Wrap the predictor so the demo can show the per-camera probabilities the env computed."""
    def __init__(self, pred): self.pred, self.out = pred, []
    def __call__(self, rgb):
        p = self.pred(rgb); self.out.append((rgb, p)); return p


def run_sim(a, cfg, display):
    """No hardware: simulated drone flies with the same perception -> follower -> RL pipeline."""
    from trailkit.env import TrailEnv
    cfg = copy.deepcopy(cfg)
    cfg['rl']['width'], cfg['rl']['height'] = 320, 192
    cfg['rl']['episode_steps'] = 400
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tap = _Tap(Predictor(a.checkpoint, dev, (cfg['image']['width'], cfg['image']['height'])))
    env = TrailEnv(cfg, predictor=tap, seed_offset=2000000, capture_rgb=True)
    controller, follower = make_controller(cfg, None if a.no_rl else a.residual)
    uses_pose = getattr(controller, 'uses_pose', False)
    seed, n, fps, t_last = a.seed, 0, 0., perf_counter()
    try:
        while True:
            tap.out.clear(); obs, _ = env.reset(seed=seed); controller.reset(); done = False; ret = ''
            while not done:
                views = dict(zip(cfg['cameras'], tap.out)); tap.out.clear()
                command = controller(obs, env=env) if uses_pose else controller(obs)
                mem = controller.c.memory.grid if hasattr(controller, 'c') else None
                offset = 1.5 * float(controller.last_action[0]) if hasattr(controller, 'last_action') else 0.
                obs, _, term, trunc, info = env.step(command)
                done = term or trunc
                if done:
                    ret = 'COLLISION' if info['collision'] else 'SUCCESS' if info['success'] else 'LOST/TIMEOUT'
                now = perf_counter(); fps = .8 * fps + .2 / max(now - t_last, 1e-3); t_last = now
                extra = [f'SIM seed {seed}   x {env.pos[0]:5.1f} / 28 m   lateral err {info["lateral_error"]:.2f} m',
                         f'episode: {ret}' if ret else 'episode: running']
                img = compose(overlay(*views['front'], 'FRONT camera (sim)'),
                              overlay(*views['bottom'], 'BOTTOM camera (sim)'),
                              draw_bev(obs['map'], cfg, follower, mem, offset, command, env.radius),
                              status_lines(follower, controller, command, fps, extra))
                n += 1
                if not display.show(img) or (a.frames and n >= a.frames):
                    return
            seed += 1
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', nargs='?', choices=['realsense', 'sim', 'sample'], default='realsense')
    ap.add_argument('--list', action='store_true', help='list RealSense serial numbers and exit')
    ap.add_argument('--front', help='front camera serial'); ap.add_argument('--bottom', help='bottom camera serial')
    ap.add_argument('--front-pitch', type=float, default=None, help='front camera pitch down, deg (config: 18)')
    ap.add_argument('--front-offset', type=float, nargs=3, default=None, help='forward right up, m')
    ap.add_argument('--bottom-offset', type=float, nargs=3, default=None)
    ap.add_argument('--checkpoint', type=Path, default=Path('data/checkpoints/segmentation_joint.pt'))
    ap.add_argument('--residual', type=Path, default=Path('data/checkpoints/residual_policy.onnx'))
    ap.add_argument('--no-rl', action='store_true', help='trail follower only')
    ap.add_argument('--max-depth', type=float, default=None)
    ap.add_argument('--record', type=Path, help='save RGB-D frames here (prepared format, no mask) for labelling')
    ap.add_argument('--record-every', type=int, default=5)
    ap.add_argument('--snapshots', type=Path, help='no window: save PNG frames here')
    ap.add_argument('--video', type=Path, help='also write an mp4')
    ap.add_argument('--frames', type=int, help='stop after N frames')
    ap.add_argument('--seed', type=int, default=7100, help='first sim seed')
    a = ap.parse_args()
    if a.list:
        return realsense_list()
    cfg = config()
    c = cfg['cameras']
    a.front_pitch = c['front']['pitch_down_deg'] if a.front_pitch is None else a.front_pitch
    a.front_offset = c['front']['offset_m'] if a.front_offset is None else a.front_offset
    a.bottom_offset = c['bottom']['offset_m'] if a.bottom_offset is None else a.bottom_offset
    if a.max_depth:
        cfg['image']['max_depth_m'] = a.max_depth
    display = Display('Trail tracking demo', a.snapshots, 1 if a.mode == 'sample' else 15, a.video)
    try:
        run_sim(a, cfg, display) if a.mode == 'sim' else run_cameras(a, cfg, display)
    finally:
        display.close()


if __name__ == '__main__':
    main()

"""Run trail perception from one RealSense stream, a recording, or a kit sample."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from trailkit.bev import fuse
from trailkit.core import config, crop_resize
from trailkit.model import Predictor


def realsense_frames(serial, bag):
    import pyrealsense2 as rs

    pipeline = rs.pipeline()
    streams = rs.config()
    if bag:
        streams.enable_device_from_file(str(bag.resolve()), repeat_playback=False)
    else:
        if not rs.context().query_devices().size():
            raise RuntimeError('No RealSense camera found. Connect the D435i over USB 3.')
        if serial:
            streams.enable_device(serial)
        streams.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        streams.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    profile = pipeline.start(streams)
    try:
        playback = profile.get_device().as_playback() if bag else None
        if playback:
            playback.set_real_time(False)
        align = rs.align(rs.stream.depth)
        conversions = {rs.format.bgr8: cv2.COLOR_BGR2RGB, rs.format.rgba8: cv2.COLOR_RGBA2RGB,
                       rs.format.bgra8: cv2.COLOR_BGRA2RGB}
        while True:
            ready, frames = pipeline.try_wait_for_frames(3000)
            if not ready:
                if playback and playback.current_status() == rs.playback_status.stopped:
                    break
                raise RuntimeError('Timed out waiting for RealSense frames.')
            raw_rgb, raw_depth = frames.get_color_frame(), frames.get_depth_frame()
            if not raw_rgb or not raw_depth:
                continue
            same_clock = raw_rgb.get_frame_timestamp_domain() == raw_depth.get_frame_timestamp_domain()
            skew = abs(raw_rgb.get_timestamp() - raw_depth.get_timestamp()) if same_clock else None
            started = perf_counter()
            aligned = align.process(frames)
            color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
            if not color or not depth:
                continue
            fmt = color.get_profile().format()
            rgb = np.asanyarray(color.get_data())
            if fmt in conversions:
                rgb = cv2.cvtColor(rgb, conversions[fmt])
            elif fmt != rs.format.rgb8:
                raise ValueError(f'Unsupported color format {fmt}. Record RGB8 or BGR8.')
            intr = depth.get_profile().as_video_stream_profile().get_intrinsics()
            if intr.model != rs.distortion.none and any(abs(c) > 1e-6 for c in intr.coeffs):
                raise ValueError('This adapter expects the rectified RealSense depth stream.')
            meters = np.asanyarray(depth.get_data()).astype(np.float32) * depth.get_units()
            yield rgb, meters, [intr.fx, intr.fy, intr.ppx, intr.ppy], int(depth.get_frame_number()), skew, started
    finally:
        pipeline.stop()


def sample_frames(path):
    rgb = cv2.imread(str(path / 'rgb.jpg'))
    depth = cv2.imread(str(path / 'depth_mm.png'), cv2.IMREAD_UNCHANGED)
    if rgb is None or depth is None or depth.dtype != np.uint16:
        raise ValueError('Sample requires rgb.jpg and a 16-bit depth_mm.png.')
    metadata = json.loads((path / 'meta.json').read_text())
    yield cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), depth.astype(np.float32) / 1000, metadata['K'], 0, None, perf_counter()


def bench_state(cfg):
    """State vector for the controller when no flight telemetry is wired in (hand-held / bench test).
    On the aircraft replace velocity/yaw rate/bearing with PX4 odometry and the mission bearing."""
    d = cfg['drone']
    radius = float(np.linalg.norm(np.asarray(d['size_m'][:2]) / 2) + d['margin_m'])
    half = d['size_m'][2] / 2 + d['margin_m']
    return np.array([0, 0, 0, 0, 1, radius, half, d['max_speed_mps'], d['max_accel_mps2'], d['response_s'],
                     d['max_yaw_rate_rad_s'], d['height_agl_m']], np.float32)


def draw_centreline(panel, bev, follower, cfg):
    """Overlay fitted trail centreline (yellow) and look-ahead points on the BEV panel (forward up)."""
    est = follower.estimate if follower is not None else None
    if est is None or not est.ok or follower.coef is None:
        return panel
    g, n = cfg['map'], bev.shape[1]
    sx, sy = panel.shape[1] / n, panel.shape[0] / n
    def px(x, y):
        i = (x - g['x_min']) / (g['x_max'] - g['x_min']) * n
        j = (y - g['y_min']) / (g['y_max'] - g['y_min']) * n
        return int(j * sx), int(panel.shape[0] - i * sy)
    xs = np.linspace(0, 7, 30)
    pts = np.array([px(x, np.polyval(follower.coef, x)) for x in xs], np.int32)
    cv2.polylines(panel, [pts], False, (0, 230, 255), 2, cv2.LINE_AA)
    for x, y, _ in est.points:
        cv2.circle(panel, px(x, y), 2, (255, 255, 255), -1)
    return panel


def save_preview(out, rgb, prob, depth, bev, max_depth, follower=None, cfg=None, command=None):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    trail = prob[..., 1:2]
    overlay = (bgr * (1 - .6 * trail) + np.array([64, 220, 64]) * (.6 * trail)).astype(np.uint8)
    valid = (depth > 0) & (depth <= max_depth)
    shades = cv2.applyColorMap(np.uint8(np.clip(depth / max_depth, 0, 1) * 255), cv2.COLORMAP_VIRIDIS)
    shades[~valid] = 0
    panels = [('RGB + trail probability', overlay), ('Depth in range', shades)]
    if bev is not None:
        grid = np.stack([bev[4] * .28, bev[0], bev[1]], axis=-1)
        grid = cv2.resize(np.uint8(grid[::-1] * 255), (192, 192), interpolation=cv2.INTER_NEAREST)
        grid = draw_centreline(np.ascontiguousarray(grid), bev, follower, cfg)
        label = 'BEV / forward up'
        if command is not None:
            label += ' f%+.2f l%+.2f y%+.2f' % tuple(command)
        panels.append((label, grid))
    images = []
    for label, panel in panels:
        panel = cv2.resize(panel, (320, 192), interpolation=cv2.INTER_NEAREST)
        cv2.putText(panel, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1, cv2.LINE_AA)
        images.append(panel)
    pending = out / 'preview.pending.png'
    if not cv2.imwrite(str(pending), np.hstack(images)):
        raise OSError(f'Could not save {pending}')
    pending.replace(out / 'preview.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--bag', type=Path)
    source.add_argument('--sample', type=Path)
    parser.add_argument('--serial')
    parser.add_argument('--pitch', type=float, help='Measured camera pitch down in degrees for bench BEV')
    parser.add_argument('--offset', type=float, nargs=3, help='Measured forward/right/up camera offset in metres')
    parser.add_argument('--max-depth', type=float, default=3.)
    parser.add_argument('--frames', type=int, help='Stop after this many processed frames')
    parser.add_argument('--preview-every', type=int, default=30)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('data/checkpoints/segmentation_joint.pt'),
                        help='segmentation weights (joint synthetic+Freiburg by default)')
    parser.add_argument('--residual', type=Path, help='residual tree-avoidance policy (.onnx or .zip) on top of the follower')
    args = parser.parse_args()
    if (args.pitch is None) != (args.offset is None):
        parser.error('Supply both --pitch and --offset for bench BEV.')
    if args.serial and (args.bag or args.sample):
        parser.error('--serial selects a live camera only.')
    if args.max_depth <= 0 or args.preview_every < 1 or (args.frames is not None and args.frames < 1):
        parser.error('Depth range and frame counts must be positive.')

    cfg = config()
    cfg['image']['max_depth_m'] = args.max_depth
    width, height = cfg['image']['width'], cfg['image']['height']
    cam = dict(pitch_down_deg=args.pitch, offset_m=args.offset) if args.offset is not None else None
    if args.sample and cam is None:
        cam = json.loads((args.sample / 'meta.json').read_text())['camera']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Predictor(args.checkpoint, device, (width, height))
    source_frames = sample_frames(args.sample) if args.sample else realsense_frames(args.serial, args.bag)
    out = args.out or Path('data/live') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if cam is not None:
        if args.residual:
            from trailkit.residual import ResidualController
            controller = ResidualController.load(cfg, args.residual)
            follower = controller.follower
        else:
            from trailkit.follow import TrailFollower
            controller = follower = TrailFollower(cfg)
        state = bench_state(cfg)
    else:
        controller = follower = None
    count = 0
    try:
        for rgb, depth, intr, number, skew, started in source_frames:
            rgb, depth, _, K, _ = crop_resize(rgb, depth, None, width, height, intr)
            probability = model(rgb)
            probability[~rgb.any(axis=2)] = 0
            bev = fuse([(depth, probability, K, cam)], cfg) if cam is not None else None
            command = controller({'map': bev, 'state': state}) if controller is not None else None
            est = follower.estimate if follower is not None else None
            elapsed_ms = (perf_counter() - started) * 1000
            fill = float(np.mean((depth > 0) & (depth <= args.max_depth)))
            if count == 0:
                out.mkdir(parents=True)
            with (out / 'telemetry.csv').open('a', newline='') as file:
                writer = csv.writer(file)
                if count == 0:
                    writer.writerow(['depth_frame', 'rgb_depth_skew_ms', 'processing_ms', 'depth_in_range_fraction',
                                     'trail_ok', 'trail_rows', 'trail_offset_m', 'cmd_forward', 'cmd_lateral', 'cmd_yaw'])
                trail = [int(est.ok), est.rows, round(float(np.polyval(follower.coef, 0)), 3) if follower.coef is not None else '']\
                    if est is not None else ['', '', '']
                cmd = [round(float(c), 3) for c in command] if command is not None else ['', '', '']
                writer.writerow([number, skew, round(elapsed_ms, 2), round(fill, 4), *trail, *cmd])
            count += 1
            if (count - 1) % args.preview_every == 0 or count == args.frames:
                save_preview(out, rgb, probability, depth, bev, args.max_depth, follower, cfg, command)
                print(f'{count} frames | {elapsed_ms:.1f} ms processing | {fill:.1%} depth in range | {out}', flush=True)
            if count == args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source_frames.close()
    if not count:
        raise RuntimeError('No complete RGB-D frames were processed.')


if __name__ == '__main__':
    main()

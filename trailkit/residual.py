"""Task 5: RL correction for trees on top of the geometric trail follower.

The follower (trailkit/follow.py) keeps the drone on the trail centre. The PPO policy outputs a
*correction* to that guidance instead of raw velocities:

    a[0] -> lateral offset of the tracked line from the trail centre, +-OFFSET_M (right positive)
    a[1] -> forward speed scale, min(1, 1 + a[1])  (negative values slow down / stop)
    a[2] -> yaw-rate residual, +-YAW_RES (normalized)

so a = 0 reproduces the follower exactly (the action head is zero-initialised). Offsetting the
tracked line gives temporally consistent avoidance manoeuvres that a per-step velocity residual
cannot explore easily.

Observation: the 6-channel BEV plus an ego-motion-compensated occupancy memory channel (obstacles
that already left the camera view), the env state, a follower trail descriptor and the previous
action. Training-only shaping uses simulator oracle clearance; it is never used at inference.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor

from .env import TrailEnv
from .follow import TrailFollower, FollowerParams, OCCUPIED
from .memory import OccupancyMemory, ego_delta

OFFSET_M = 1.5
YAW_RES = .4
MAP_CHANNELS = 7
STATE_DIM = 12 + 5 + 3          # env state + follower descriptor + previous action


def base_follower(cfg):
    # no built-in obstacle slowdown: avoiding trees is the policy's job
    return TrailFollower(cfg, FollowerParams(obstacle_slowdown=False))


class Corrector:
    """Stateful follower + memory + action mapping shared by training env and deployment."""
    def __init__(self, cfg):
        self.follower = base_follower(cfg)
        self.memory = OccupancyMemory(cfg)
        self.reset()

    def reset(self):
        self.follower.reset(); self.memory.reset()
        self.prev = np.zeros(3, np.float32)

    def observe(self, obs, delta=None):
        """Update follower + memory with a new raw observation; return the policy observation."""
        self.follower.update(obs)
        mem = self.memory.update(obs['map'][OCCUPIED] > .5, delta)
        self.raw = obs
        return {'map': np.concatenate([obs['map'], mem[None]]).astype(np.float32),
                'state': np.concatenate([obs['state'], self.follower.descriptor(), self.prev]).astype(np.float32)}

    def act(self, a):
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        self.prev = a
        cmd = self.follower.command(self.raw, OFFSET_M * float(a[0]), min(1., 1. + float(a[1])))
        cmd[2] = np.clip(cmd[2] + YAW_RES * a[2], -1, 1)
        return cmd


def _spaces(cfg):
    n = cfg['map']['size']
    return spaces.Dict({'map': spaces.Box(-1, 1, (MAP_CHANNELS, n, n), np.float32),
                        'state': spaces.Box(-10, 10, (STATE_DIM,), np.float32)})


class ResidualEnv(gym.Wrapper):
    def __init__(self, env, cfg, w_offset=.02, w_yaw=.01, w_clear=1., safe_margin=.45, odom_noise=(.02, .005)):
        super().__init__(env)
        self.c = Corrector(cfg)
        self.observation_space = _spaces(cfg)
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)
        self.w_offset, self.w_yaw, self.w_clear, self.safe_margin, self.odom_noise = \
            w_offset, w_yaw, w_clear, safe_margin, odom_noise

    def _pose(self):
        e = self.env.unwrapped
        return e.pos.copy(), float(e.yaw)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.c.reset()
        self.pose = self._pose()
        return self.c.observe(obs), info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(self.c.act(a))
        e = self.env.unwrapped
        pose = self._pose()
        delta = ego_delta(*self.pose, *pose)
        if self.odom_noise:                                   # odometry is never perfect
            rng = e.np_random
            delta = delta + np.array([*rng.normal(0, self.odom_noise[0], 2), rng.normal(0, self.odom_noise[1])])
        self.pose = pose
        margin = e.scene.clearance(e.pos, e.half) - e.radius  # oracle, training only
        a = self.c.prev
        r -= self.w_clear * max(0., self.safe_margin - margin) / self.safe_margin
        r -= self.w_offset * float(a[0] ** 2) + self.w_yaw * float(a[2] ** 2)
        return self.c.observe(obs, delta), r, term, trunc, dict(info, clearance_margin=float(margin))


class ResidualEncoder(BaseFeaturesExtractor):
    """BEV CNN (keeps spatial layout) + state MLP. Input sizes are read from the observation space."""
    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        c = observation_space['map'].shape[0]
        k = observation_space['state'].shape[0]
        self.conv = nn.Sequential(nn.Conv2d(c, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                                  nn.Conv2d(64, 32, 3, 2, 1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            flat = self.conv(torch.zeros(1, *observation_space['map'].shape)).shape[1]
        self.state = nn.Sequential(nn.Linear(k, 64), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(flat + 64, features_dim), nn.ReLU())

    def forward(self, o):
        return self.head(torch.cat([self.conv(o['map']), self.state(o['state'])], 1))


def make_env(cfg, rank, seed_offset=1000000, **kw):
    def thunk():
        import cv2
        torch.set_num_threads(1); cv2.setNumThreads(1)
        env = ResidualEnv(TrailEnv(cfg, seed_offset=seed_offset), cfg, **kw)
        env.reset(seed=cfg['seed'] * 1000 + rank)
        return env
    return thunk


def new_model(env, cfg, device='auto', tb=None):
    model = PPO('MultiInputPolicy', env, n_steps=256, batch_size=1024, n_epochs=8, learning_rate=3e-4,
                gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=0., vf_coef=.5, max_grad_norm=.5,
                policy_kwargs=dict(features_extractor_class=ResidualEncoder, log_std_init=-.7,
                                   net_arch=dict(pi=[128, 64], vf=[256, 128])),
                seed=cfg['seed'], device=device, verbose=1, tensorboard_log=tb)
    with torch.no_grad():                    # start exactly at the follower
        model.policy.action_net.weight.zero_(); model.policy.action_net.bias.zero_()
    return model


def train_residual(cfg, out, steps=2_000_000, n_envs=24, checkpoint=None, device='auto', tb=None, **env_kw):
    out = Path(out)
    vec = SubprocVecEnv([make_env(cfg, i, **env_kw) for i in range(n_envs)]) if n_envs > 1 \
        else DummyVecEnv([make_env(cfg, 0, **env_kw)])
    vec = VecMonitor(vec)
    model = PPO.load(checkpoint, env=vec, device=device) if checkpoint else new_model(vec, cfg, device, tb)
    cb = CheckpointCallback(max(steps // 10 // n_envs, 1), str(out.parent / f'{out.stem}_ckpt'), out.stem)
    model.learn(total_timesteps=steps, callback=cb, reset_num_timesteps=checkpoint is None)
    model.save(str(out))
    vec.close()
    return model


class ResidualController:
    """Deployment: follower + memory + policy (SB3 .zip or exported .onnx).
    Call with the raw observation and, if available, odometry pose (pos xy, yaw) for the memory."""
    uses_pose = True

    def __init__(self, cfg, policy):
        self.c = Corrector(cfg)
        self.policy = policy
        self.pose = None
        self.last_action = np.zeros(3, np.float32)

    @property
    def follower(self):
        return self.c.follower

    @classmethod
    def load(cls, cfg, path):
        path = Path(path)
        if path.suffix == '.onnx':
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=ort.get_available_providers())
            def policy(o):
                return sess.run(None, {'bev': o['map'][None], 'state': o['state'][None]})[0][0]
        else:
            model = PPO.load(str(path), device='cpu')
            def policy(o):
                return model.predict(o, deterministic=True)[0]
        return cls(cfg, policy)

    def reset(self):
        self.c.reset(); self.pose = None

    def __call__(self, obs, pose=None, env=None):
        if env is not None:                                    # simulator: use its pose as odometry
            pose = (env.pos.copy(), float(env.yaw))
        delta = ego_delta(*self.pose, *pose) if (pose is not None and self.pose is not None) else None
        self.pose = pose
        a = np.asarray(self.policy(self.c.observe(obs, delta)), np.float32)
        self.last_action = a
        return self.c.act(a)


class _Actor(nn.Module):
    def __init__(self, policy):
        super().__init__(); self.p = policy
    def forward(self, bev, state):
        f = self.p.extract_features({'map': bev, 'state': state})
        if isinstance(f, tuple): f = f[0]
        return self.p.action_net(self.p.mlp_extractor.forward_actor(f)).clamp(-1, 1)


def export_onnx(zip_path, onnx_path, cfg):
    import onnxruntime as ort
    policy = PPO.load(str(zip_path), device='cpu').policy.eval()
    actor = _Actor(policy).eval()
    space = policy.observation_space
    bev, state = torch.rand(1, *space['map'].shape), torch.randn(1, *space['state'].shape)
    torch.onnx.export(actor, (bev, state), str(onnx_path), input_names=['bev', 'state'], output_names=['residual'],
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    with torch.no_grad():
        ref = actor(bev, state).numpy()
    np.testing.assert_allclose(sess.run(None, {'bev': bev.numpy(), 'state': state.numpy()})[0], ref, atol=1e-4, rtol=1e-3)
    return onnx_path

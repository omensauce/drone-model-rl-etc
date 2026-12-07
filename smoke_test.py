"""Offline smoke checks for installed dependencies; no data downloads."""
import tempfile, json
from pathlib import Path
import cv2, numpy as np, torch
from trailkit.core import config,crop_resize,save_sample
from trailkit.synthetic import Scene
from trailkit.bev import fuse
from trailkit.acquire import decode_depth,decode_mask
from trailkit.model import TrailNet,loss_fn
cfg=config();scene=Scene(42);pos=[3.,float(scene.center(3)),0.];pos[2]=float(scene.ground(*pos[:2])+1.8);frames=[]
with tempfile.TemporaryDirectory() as tmp:
    for v,cam in cfg['cameras'].items():
        rgb,d,m,K=scene.render(pos,float(scene.heading(3)),cam,96,64,10,42)
        assert rgb.shape==(64,96,3) and d.shape==m.shape and np.isfinite(d).all()
        rgb2,d2,m2,K2,crop=crop_resize(rgb,d,m,48,32,K);assert rgb2.shape==(32,48,3) and abs(K2[0]-K[0]/2)<1e-6
        save_sample(tmp,v,rgb,d,m,dict(source='synthetic',group='demo',split='test',view=v,K=K,camera=cam))
        assert np.allclose(decode_depth(Path(tmp)/v/'depth_mm.png','scaled_axial',.001),d,atol=.0011)
        assert np.array_equal(decode_mask(Path(tmp)/v/'mask.png',{str(i):i for i in range(5)}),m)
        frames.append((d,np.eye(5,dtype=np.float32)[m],K,cam))
    p=Path(tmp)/'packed.png';a=np.array([[.2,1.4],[3.,9.]],dtype='<f4');cv2.imwrite(str(p),a.view(np.uint8).reshape(2,2,4));assert np.array_equal(decode_depth(p,'tartan_f32'),a)
    bev=fuse(frames,cfg);assert bev.shape==(6,48,48) and np.isfinite(bev).all()
torch.set_num_threads(2);net=TrailNet();x=torch.rand(2,3,64,96);y=torch.randint(0,5,(2,64,96));opt=torch.optim.Adam(net.parameters());loss=loss_fn(net(x),y);loss.backward();opt.step();assert torch.isfinite(loss);print('PASS: renderer, registration/crop, depth and mask IO, Tartan byte decode, BEV, segmentation optimizer step')
from trailkit.follow import TrailFollower
from trailkit.memory import OccupancyMemory
state=np.array([0,0,0,0,1,.645,.25,1.5,1.5,.35,.7,1.8],np.float32); f=TrailFollower(cfg); cmd=f({'map':bev,'state':state})
assert f.estimate.ok and cmd.shape==(3,) and np.all(np.abs(cmd)<=1) and cmd[0]>0
assert abs(np.polyval(f.coef,3.)-(scene.center(6.)-scene.center(3.))*np.cos(scene.heading(3)))<.6  # centreline near truth
mem=OccupancyMemory(cfg,decay=1);occ=np.zeros((48,48));occ[16,26]=1;mem.update(occ);mem.update(occ*0,np.array([1.,0,0]));assert mem.grid[12,26]>.9
print('PASS: trail follower centreline/command, occupancy memory warp')
try:
    from stable_baselines3.common.env_checker import check_env
    from trailkit.env import TrailEnv
except ImportError as e: print('SKIP RL environment check:',e)
else:
    check_env(TrailEnv(cfg),warn=True);print('PASS: Gym environment check')

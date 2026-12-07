"""Simple analytic 3D renderer. Axial depth in metres; no photorealism claim."""
import numpy as np
from .core import intrinsics,camera_rotation,yaw_rot,rays,PALETTE,save_sample,split_group
class Scene:
    def __init__(self,seed):
        r=np.random.default_rng(seed); self.seed=seed
        self.a=r.uniform(.6,2.2); self.k=r.uniform(.14,.32); self.phase=r.uniform(-1,1); self.width=r.uniform(1.4,3.2)
        self.slope=r.uniform(-.11,.11,2); self.boxes=[]
        self.tint=r.uniform(.65,1.25,3); self.colors=PALETTE.astype(float)*r.uniform(.7,1.3,(5,3))
        for _ in range(65):
            x=r.uniform(-5,38); y=float(self.center(x)+r.choice([-1,1])*r.uniform(self.width/2+.3,7)); z=self.ground(x,y)
            rad=r.uniform(.10,.30); ht=r.uniform(2.5,6)
            self.boxes.append((np.array([x-rad,y-rad,z]),np.array([x+rad,y+rad,z+ht]),3))
            # branches extending toward trail, and foliage clumps
            if r.random()<.55:
                dy=r.uniform(.45,1.5); zz=z+r.uniform(1.2,3.8)
                self.boxes.append((np.array([x-.12,y-dy,zz]),np.array([x+.12,y+dy,zz+.16]),3))
            self.boxes.append((np.array([x-.6,y-.6,z+ht-.6]),np.array([x+.6,y+.6,z+ht+.8]),2))
        if r.random()<.65:
            x=r.uniform(7,23); y=self.center(x)+r.uniform(-.7,.7); z=self.ground(x,y)
            self.boxes.append((np.array([x-.3,y-.35,z]),np.array([x+.3,y+.35,z+r.uniform(.6,2.4)]),3))
        self.boxes=[(l.astype(np.float32),h.astype(np.float32),c) for l,h,c in self.boxes]
        # stacked copies for vectorized ray casting / collision (same values as self.boxes)
        self._lo=np.stack([b[0] for b in self.boxes]); self._hi=np.stack([b[1] for b in self.boxes]); self._cl=np.array([b[2] for b in self.boxes],np.uint8)
    def center(self,x): return self.a*np.sin(self.k*x+self.phase)
    def ground(self,x,y): return self.slope[0]*x+self.slope[1]*y
    def heading(self,x): return np.arctan(self.a*self.k*np.cos(self.k*x+self.phase))
    def render(self,pos,yaw,cam,w,h,max_depth=10,noise_seed=None):
        K=intrinsics(w,h,cam['hfov_deg']); R=yaw_rot(yaw); C=camera_rotation(cam['pitch_down_deg']); origin=np.asarray(pos)+R@np.asarray(cam['offset_m']); D=rays(w,h,K)@C.T@R.T
        den=D[...,2]-self.slope[0]*D[...,0]-self.slope[1]*D[...,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            t=(self.ground(*origin[:2])-origin[2])/den
        t=np.where((t>0)&np.isfinite(t)&(t<=max_depth),t,np.inf).astype(np.float32)
        q=origin+D*np.where(np.isfinite(t),t,0)[...,None]; off=np.abs(q[...,1]-self.center(q[...,0])); mask=np.where(np.isfinite(t),np.where(off<self.width/2,1,np.where(np.sin(q[...,0]*1.9+q[...,1]*2.3)>.1,2,0)),4).astype(np.uint8)
        inv=1/np.where(np.abs(D)>1e-7,D,np.where(D>=0,1e-7,-1e-7))
        self._cast_boxes(origin,R@C,K,inv,t,mask,max_depth)
        valid=np.isfinite(t); depth=np.where(valid,t,0).astype(np.float32); q=origin+D*depth[...,None]
        r=np.random.default_rng(noise_seed); texture=(.86+.13*np.sin(q[...,0]*7+q[...,1]*8)+.09*np.sin(q[...,1]*29+q[...,2]*12)+r.normal(0,.05,(h,w)))
        rgb=np.clip(self.colors[mask]*texture[...,None]*self.tint,0,255).astype(np.uint8)
        return rgb,depth,mask,K
    _CORNERS=np.array([[i>>2&1,i>>1&1,i&1] for i in range(8)],bool)
    def _cast_boxes(self,origin,M,K,inv,t,mask,max_depth):
        """Sequential slab ray/AABB test (in place on t, mask), identical to testing every ray against
        every box, but each box is only tested on the rays inside its projected screen rectangle.
        M maps camera-frame directions to world (D = M @ ray)."""
        lo,hi=self._lo,self._hi; h,w=t.shape; fx,fy,cx,cy=K
        near=np.linalg.norm(np.maximum(np.maximum(lo-origin,origin-hi),0),axis=1)<=max_depth*1.8
        corners=np.where(self._CORNERS[None],hi[:,None],lo[:,None])            # B,8,3
        cam=(corners-origin)@M                                                   # camera coords (right, down, forward)
        z=cam[...,2]; front=(z>1e-4).all(1); behind=(z<=1e-4).all(1)
        with np.errstate(divide='ignore',invalid='ignore'):
            u=fx*cam[...,0]/z+cx; v=fy*cam[...,1]/z+cy
        u0=np.where(front,np.floor(u.min(1))-1,0); u1=np.where(front,np.ceil(u.max(1))+1,w-1)
        v0=np.where(front,np.floor(v.min(1))-1,0); v1=np.where(front,np.ceil(v.max(1))+1,h-1)
        keep=near&~behind&(u1>=0)&(u0<=w-1)&(v1>=0)&(v0<=h-1)
        for i in np.flatnonzero(keep):
            ys=slice(int(max(v0[i],0)),int(min(v1[i],h-1))+1); xs=slice(int(max(u0[i],0)),int(min(u1[i],w-1))+1)
            iv=inv[ys,xs]; ts=t[ys,xs]; ms=mask[ys,xs]
            a=(lo[i]-origin)*iv;b=(hi[i]-origin)*iv; mn=np.minimum(a,b); mx=np.maximum(a,b)
            enter=np.maximum(np.maximum(mn[...,0],mn[...,1]),mn[...,2]); leave=np.minimum(np.minimum(mx[...,0],mx[...,1]),mx[...,2])
            hit=(leave>=np.maximum(enter,0))&(leave>0); zz=np.where(enter>0,enter,leave); update=hit&(zz<ts)&(zz<=max_depth)
            ts[update]=zz[update];ms[update]=self._cl[i]
    def collision(self,pos,radius,half_height):
        if pos[2]-half_height<=self.ground(*pos[:2]): return True
        lo,hi=self._lo,self._hi; p=np.asarray(pos)
        band=(lo[:,2]<=p[2]+half_height)&(hi[:,2]>=p[2]-half_height)
        if not band.any(): return False
        d=np.maximum(np.maximum(lo[band,:2]-p[:2],p[:2]-hi[band,:2]),0)
        return bool((np.linalg.norm(d,axis=1)<=radius).any())
    def clearance(self,pos,half_height):
        """Oracle horizontal distance from pos to nearest box overlapping the height band (training/eval only)."""
        lo,hi=self._lo,self._hi; p=np.asarray(pos)
        band=(lo[:,2]<=p[2]+half_height)&(hi[:,2]>=p[2]-half_height)
        if not band.any(): return np.inf
        d=np.maximum(np.maximum(lo[band,:2]-p[:2],p[:2]-hi[band,:2]),0)
        return float(np.linalg.norm(d,axis=1).min())

def generate(cfg,root,scenes=None,pairs=None):
    from tqdm.auto import tqdm
    s=cfg['synthetic']; n=scenes or s['scenes']; m=pairs or s['pairs_per_scene']
    for i in tqdm(range(n),desc='scenes'): generate_scene(cfg,root,i,m)
def generate_scene(cfg,root,i,m):
        w,h=cfg['image']['width'],cfg['image']['height']
        seed=cfg['seed']+i; scene=Scene(seed); r=np.random.default_rng(seed+100000); group=f'synthetic_{seed:06d}'
        for j in range(m):
            x=r.uniform(0,25);y=scene.center(x)+r.uniform(-1.1,1.1);pos=[x,y,scene.ground(x,y)+cfg['drone']['height_agl_m']*r.uniform(.8,1.2)];yaw=scene.heading(x)+r.uniform(-.5,.5)
            for view,cam in cfg['cameras'].items():
                rgb,d,mask,K=scene.render(pos,yaw,cam,w,h,cfg['image']['max_depth_m'],seed*10000+j)
                uid=f'{group}/{j:05d}_{view}'; save_sample(root,uid,rgb,d,mask,dict(source='synthetic',group=group,split=split_group(group),view=view,pair=f'{group}/{j:05d}',K=K,camera=cam,position=pos,yaw_rad=float(yaw),depth_type='axial'),cfg['image']['max_depth_m'])

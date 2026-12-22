"""Replay from a recorded state of a trilobe packing (22 trilobes, periodic). usage: rep.py K0 nsteps [mode]
The recorded states and the scene helpers are not public: set DEM_DIAG_REPLAY to their directory."""
import sys, math, os, time, numpy as np
DATA=os.environ['DEM_DIAG_REPLAY']
sys.path.insert(0,DATA+'/scripts/m1'); sys.dont_write_bytecode=True
from peclet import dem
from scene_m1 import PosedScene
from refine import scene_leaf
PAR=[0.5,3.0,0.75/math.sqrt(3.0)]
Z=np.load(DATA+'/raw/i7/diag/s102.npz'); ST=int(Z['step'][0])
probe=PosedScene(dict(kind='trilobe',params=PAR,L=1.0,corner=[0,0,0],centres=[[0,0,0]],quats=[[0,0,0,1]]))
def L_of(N=22,tp=0.70): return (N*probe.particle_volume()/tp)**(1/3)
def make(pos,quat,scale,L,iters=26,dense=(0.08,0.01),two=True,periodic=True,vel=None,ang=None):
    N=len(pos); h=L/2; s=dem.Simulation(N)
    s.initialize_shape('hollow_cylinder',radius=.5,height=3.,thickness=.5)
    s.set_domain((-h,)*3,(h,)*3); s.set_gravity((0,0,0)); s.set_periodic(periodic,periodic,periodic)
    s.set_material_params(1.,1.,.02); s.set_solver_iterations(iters,iters)
    p=np.ones((N,4),'f4'); p[:,:3]=pos; s.set_positions(p)
    s.set_velocities(np.zeros((N,3),'f4') if vel is None else vel); s.set_quaternions(np.asarray(quat,'f4'))
    s.set_angular_velocities(np.zeros((N,3),'f4') if ang is None else ang)
    ni,nr,root=scene_leaf('trilobe',PAR); sh=probe.shell(dense[0],dense[1]).astype('f4')
    sid=s.add_scene_shape(ni,nr,root,np.ascontiguousarray(sh),(1.,1.,1.),float(probe.Rp))
    s.set_shape_ids(np.full(N,sid,np.int32))
    if two: s.set_shell_detection('two_way')
    s.set_scales(np.ones(N,'f4')); s.set_growth_params(0.0,float(scale)); s.set_dt(1e-3)
    return s
def state(k):
    i=k-ST; return dict(pos=Z['pos'][i][:,:3],quat=Z['quat'][i],scale=Z['scale'][i][0],vel=Z['vel'][i],ang=Z['angvel'][i])
def analytic(pos,quat,scale,L):
    sc=PosedScene(dict(kind='trilobe',params=[v*scale for v in PAR],L=L,corner=[-L/2]*3,centres=np.asarray(pos)[:,:3],quats=quat))
    m,n,per=sc.pair_overlap(0.04,5e-3); return m/scale,n
def ov(s): m=s.max_overlap; return float(m() if callable(m) else m)
def pbc(d,L): return d-L*np.round(d/L)
if __name__=='__main__':
    k=int(sys.argv[1]); n=int(sys.argv[2]); it=int(sys.argv[3]) if len(sys.argv)>3 else 26
    L=L_of(); z=state(k); s=make(z['pos'],z['quat'],z['scale'],L,it); print('L',L,'L/(2Rp s)',L/(2*probe.Rp*z['scale']),'start analytic',analytic(z['pos'],z['quat'],z['scale'],L),'committed',s.compute_overlaps(),flush=True)
    p=np.array(s.get_positions())[:,:3]
    for j in range(n):
        t=time.time(); s.relax(); q=np.array(s.get_positions())[:,:3]; d=np.linalg.norm(pbc(q-p,L),axis=1); p=q
        print(j,'dx max %.3e med %.3e ov %.3e nc %d analytic %s t %.1f'%(d.max(),np.median(d),ov(s),s.num_contacts,analytic(q,z['quat'],z['scale'],L) if j%50==49 else '',time.time()-t),flush=True)

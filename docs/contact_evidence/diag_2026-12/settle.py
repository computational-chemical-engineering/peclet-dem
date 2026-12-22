import sys,time,numpy as np
from peclet import dem
dt,pit,nv,sl,mode,mu=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='1',sys.argv[5],float(sys.argv[6]); g=10.;W=12.; r=np.random.default_rng(4)
xs=np.arange(.58,W-.55,1.12); P=np.array([(x,y,.6+k*1.12) for k in range(16) for y in xs for x in xs]); P=P+r.uniform(-.004,.004,P.shape); N=len(P)
s=dem.Simulation(N); s.initialize_shape('sphere',radius=.5); s.set_domain((0,0,0),(W,W,40)); s.set_periodic(False,False,False); s.set_gravity((0,0,-g))
for p,n in (((0,0,0),(0,0,1)),((0,0,0),(1,0,0)),((W,0,0),(-1,0,0)),((0,0,0),(0,1,0)),((0,W,0),(0,-1,0))): s.add_plane(p,n)
s.set_material_params(0.,0.,mu); s.set_solver_iterations(pit,nv); s.set_dt(dt); s.set_sleeping(sl); s.set_stabilization(mode)
s.set_positions(np.c_[P,np.ones(N)].astype('f4')); s.set_scales(r.uniform(.9,1.1,N).astype('f4')); s.set_velocities(np.zeros((N,3),'f4'))
o=[];t=time.time()
for T in (1,3,6,12):
    while len(o)<0: pass
    n=int(round((T-(o[-1][0] if o else 0))/dt)); s.step(n); v=np.array(s.get_velocities())[:,:3]; o.append((T,(v**2).sum()/N/(g*dt)**2,np.linalg.norm(v,axis=1).max()/(g*dt),np.array(s.get_positions())[:,2].mean(),s.compute_overlaps()))
print(sys.argv[1:],' | '.join('t%g KE %.3g vmax %.3g z %.3f ov %.1e'%x for x in o),'%.0fs'%(time.time()-t),flush=True)

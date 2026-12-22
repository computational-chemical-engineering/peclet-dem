"""mlcol.py MODE NVEL NSTEPS SLEEP [ZERO] : column of 64 unit spheres landing at 6 g dt. mode off|onesided|multilevel; ref = off with 20000 sweeps"""
import os,sys,numpy as np
mode,nv,ns,sl=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='1'; zero=sys.argv[5] if len(sys.argv)>5 else ''
tag=f'colp_{mode}_{nv}_{zero or "s"}{"_sl" if sl else ""}'; lg=tag+'.log'
if os.path.exists(lg): os.remove(lg)
os.environ.update(MLD_LOG=lg,MLD_ZERO=zero,MLD_EVERY='25',MLD_CAP='20000')
from peclet import dem
N=64; dt=1e-2; g=10.; s=dem.Simulation(N); s.initialize_shape('sphere',radius=.5); s.set_domain((-5,-5,0),(5,5,80)); s.set_periodic(False,False,False)
s.add_plane((0,0,0),(0,0,1)); s.set_gravity((0,0,-g)); s.set_material_params(0.,0.,0.); s.set_solver_iterations(int(os.environ.get('PIT','0')),20000 if mode=='ref' else nv); s.set_dt(dt); s.set_sleeping(sl)
s.set_stabilization('off' if mode=='ref' else mode)
p=np.ones((N,4),'f4'); p[:,:2]=0; p[:,2]=(.5+np.arange(N))*.995; s.set_positions(p); v=np.zeros((N,3),'f4'); v[:,2]=-6*g*dt; s.set_velocities(v)
V=[];
for i in range(ns): s.step(); u=np.array(s.get_velocities())[:,:3]; V.append((np.linalg.norm(u,axis=1).max()/(g*dt),.5*(u**2).sum()/N/(.5*(g*dt)**2),np.array(s.get_positions())[:,2].mean()))
V=np.array(V); np.save(tag+'.npy',V); f=lambda c:' '.join('%.3g'%V[i-1,c] for i in (1,2,3,5,10,50,100,200,300) if i<=ns)
L=open(lg).read().splitlines() if os.path.exists(lg) else []; ps=[l for l in L if l.startswith('PASS')]
print(tag,'| vmax/gdt @1,2,3,5,10,50,100,200,300:',f(0),'| KE/(m(gdt)^2/2):',f(1),'| dz mean end %.2e'%(V[-1,2]-32.0*.995),'| passes',len(ps),'last',ps[-1].split()[1] if ps else None,flush=True)

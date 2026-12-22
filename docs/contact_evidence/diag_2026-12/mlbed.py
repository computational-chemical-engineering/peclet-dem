"""mlbed.py ARM MU NVEL SLEEP [RELEASE=1] -- settled bed A | wall | bed B released at 6 g dt after the settle. ARM: multilevel, zeroP (multilevel, warm start off after a pass), onesided, off, ref"""
import os,sys,numpy as np
arm,mu,nv,sl=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]=='1'; rel=(sys.argv[5] if len(sys.argv)>5 else '1')=='1'
PIT=int(os.environ.get('PIT','0')); tag=f'bed{PIT}_{arm}_mu{mu}_{nv}{"_sl" if sl else ""}{"" if rel else "_held"}'; lg,bf=tag+'.log',tag+'.bin'
for f in (lg,bf):
    if os.path.exists(f): os.remove(f)
from peclet import dem
dt=.01; g=10.; W=12.; T=1.; WB=5.; H=40.; r=np.random.default_rng(4)
def lat(x0,x1,nz,z0,sp=1.12):
    xs=np.arange(x0+.58,x1-.55,sp); ys=np.arange(.58,W-.55,sp); return np.array([(x,y,z0+k*sp) for k in range(nz) for y in ys for x in xs])
A=lat(0,W,16,.6); B=lat(W+T,W+T+WB,16,.56); A=A+r.uniform(-.004,.004,A.shape); P0=np.r_[A,B]; N=len(P0); nA=len(A)
s=dem.Simulation(N); s.initialize_shape('sphere',radius=.5); s.set_domain((0,0,0),(W+T+WB,W,H)); s.set_periodic(False,False,False); s.set_gravity((0,0,-g))
for p,n in (((0,0,0),(0,0,1)),((0,0,0),(1,0,0)),((W+T+WB,0,0),(-1,0,0)),((0,0,0),(0,1,0)),((0,W,0),(0,-1,0))): s.add_plane(p,n)
nx=161; xs=np.linspace(W-4,W+T+4,nx); gd=np.abs(xs-(W+.5*T))-.5*T; G=np.asfortranarray(np.repeat(np.repeat(gd[:,None,None],2,1),2,2).astype('f4')); dx=xs[1]-xs[0]
s.add_sdf_wall(G,(W-4,-5.,-5.),(dx,W+10.,H+10.),0.,mu)
s.set_material_params(0.,0.,mu); s.set_solver_iterations(12,16); s.set_dt(dt); s.set_sleeping(sl); s.set_stabilization('onesided')
s.set_positions(np.c_[P0,np.ones(N)].astype('f4')); sc=np.ones(N,'f4'); sc[:]=r.uniform(.9,1.1,N); s.set_scales(sc); s.set_velocities(np.zeros((N,3),'f4'))
gdt=g*dt; ke=lambda v:float((v**2).sum()/len(v)/gdt**2)
def hold():
    v=np.array(s.get_velocities())[:,:3]; v[nA:]=(0,0,.5*gdt); s.set_velocities(v.astype('f4')); return v
for i in range(900): s.step(); v=hold()
if PIT==0:
    s.set_solver_iterations(0,1500)
    for i in range(120): s.step(); v=hold()
z=np.array(s.get_positions())[:,2]; zb=z[nA:].mean(); print(tag,'N',N,'nA',nA,'settled KE_A %.3g vmaxA %.3g gdt zA %.4f zB drift %.3f nc %d'%(ke(v[:nA]),np.linalg.norm(v[:nA],axis=1).max()/gdt,z[:nA].mean(),zb-P0[nA:,2].mean(),s.num_contacts),flush=True)
s.set_stabilization({'multilevel':'multilevel','zeroP':'multilevel','onesided':'onesided','off':'off','ref':'off'}[arm]); s.set_solver_iterations(PIT,5000 if arm=='ref' else nv)
if rel: v=np.array(s.get_velocities())[:,:3]; v[nA:]=(0,0,-6*gdt); s.set_velocities(v.astype('f4'))
os.environ.update(MLD_LOG=lg,MLD_EVERY='10' if arm!='ref' else '0',MLD_CAP='3000',MLD_ZERO='P' if arm=='zeroP' else '',MLD_B=bf if arm=='multilevel' and rel else '')
R=[]
for i in range(100):
    s.step(); 
    if not rel: hold()
    v=np.array(s.get_velocities())[:,:3]; z=np.array(s.get_positions())[:,2]; R.append((ke(v[:nA]),np.linalg.norm(v[:nA],axis=1).max()/gdt,z[:nA].mean(),ke(v[nA:]),np.linalg.norm(v[nA:],axis=1).max()/gdt,z[nA:].mean()))
R=np.array(R); np.save(tag+'.npy',R); L=open(lg).read().splitlines() if os.path.exists(lg) else []; ps=[l for l in L if l.startswith('PASS')]
f=lambda c,m='%.3g':' '.join(m%R[i-1,c] for i in (1,2,5,10,20,50,100))
print(tag,'A: KE',f(0),'| vmax',f(1),'| zA',f(2,'%.5f'),'\n      B: KE',f(3),'| vmax',f(4),'| zB',f(5,'%.4f'),'| passes',len(ps),'steps',[int(p.split()[1]) for p in ps][:12],flush=True)

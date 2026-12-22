"""Item 1: N-sphere LS packing by growth (Lubachevsky-Stillinger style); per-step sha of the state."""
import sys, math, hashlib, numpy as np
from peclet import dem
def run(shape, N, steps, seed=14, phi=0.58):
    vp = {'sphere':math.pi/6,'box':1.0,'tri':None}[shape]
    L=(N*vp/phi)**(1/3); h=L/2
    s=dem.Simulation(N)
    s.initialize_shape(shape, radius=0.5, height=0.0, thickness=0.0)
    s.set_domain((-h,)*3,(h,)*3); s.set_gravity((0,0,0)); (s.set_periodic(True,True,True) if not __import__("os").environ.get("NOPER") else [s.set_periodic(False,False,False)]+[s.add_plane(tuple(-sg*h*(a==k) for k in range(3)),tuple(float(sg*(a==k)) for k in range(3))) for a in range(3) for sg in (1,-1)])
    s.set_material_params(1.0,1.0,float(__import__("os").environ.get("MU","0.02"))); s.set_solver_iterations(26,26)
    r=np.random.default_rng(seed)
    p=r.uniform(-.92*h,.92*h,(N,4)).astype('f4'); p[:,3]=1; s.set_positions(p)
    s.set_velocities(r.normal(0,math.sqrt(.75),(N,3)).astype('f4'))
    q=r.normal(0,1,(N,4)).astype('f4'); q/=np.linalg.norm(q,axis=1,keepdims=True); s.set_quaternions(q)
    s.set_angular_velocities(np.zeros((N,3),'f4')); s.set_scales(np.ones(N,'f4'))
    s.set_growth_params(2.7,0.05 if steps>800 else 0.6); s.set_dt(1e-3); (None if __import__("os").environ.get("NOTH") else s.set_thermostat(.75,1e-3))
    out=[]
    for i in range(steps):
        s.step()
        out.append(np.concatenate([np.asarray(a,'f4').ravel() for a in (s.get_positions(),s.get_quaternions(),s.get_velocities(),s.get_angular_velocities())]))
    return np.array(out), L
if __name__=='__main__':
    a,L=run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
    np.save(sys.argv[4],a); print(sys.argv[4], 'L',L, 'finite',np.isfinite(a).all(), hashlib.sha256(a.tobytes()).hexdigest()[:16])

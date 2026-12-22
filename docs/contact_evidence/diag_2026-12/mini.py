"""Small jam: N bodies, unit periodic cell; relax-only compression to the jam scale sJ, then hold at f*sJ."""
import sys, numpy as np
from peclet import dem
def jam(shape,N,seed,L=3.0,h=0.0,iters=26):
    r=np.random.default_rng(seed); s=dem.Simulation(N)
    s.initialize_shape(shape,radius=.5,height=h,thickness=.5 if h else 0.)
    s.set_domain((-L/2,)*3,(L/2,)*3); s.set_gravity((0,0,0)); s.set_periodic(True,True,True)
    s.set_material_params(0.,0.,0.); s.set_solver_iterations(iters,iters)
    p=np.ones((N,4),'f4'); p[:,:3]=r.uniform(-L/2,L/2,(N,3)); s.set_positions(p)
    q=r.normal(size=(N,4)).astype('f4'); q/=np.linalg.norm(q,axis=1)[:,None]; s.set_quaternions(q); s.set_scales(np.ones(N,'f4'))
    g=0.2; last=None
    while True:
        s.set_growth_params(0.0,g); s.relax(60); o=s.compute_overlaps()
        if o>2e-3:
            s.relax(200); o=s.compute_overlaps()
            if o>2e-3: break
        last=(g,np.array(s.get_positions())); g*=1.01
    return s,last,q
def hold(s,last,q,f,n,L):
    g,p0=last; N=len(p0); p=np.ones((N,4),'f4'); p[:,:3]=p0[:,:3]; s.set_positions(p); s.set_quaternions(q); s.set_scales(np.ones(N,'f4')); s.set_growth_params(0.0,g*f)
    a=np.array(s.get_positions())[:,:3]; D=[];O=[]
    for i in range(n):
        s.relax(); b=np.array(s.get_positions())[:,:3]; d=b-a; d-=L*np.round(d/L); D.append(np.linalg.norm(d,axis=1).max()); O.append(s.compute_overlaps()); a=b
    return np.array(D),np.array(O)
if __name__=='__main__':
    shape,N,h,L=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4])
    for seed in map(int,sys.argv[5:]):
        s,last,q=jam(shape,N,seed,L,h)
        for f in (1.0,1.01,1.03,1.06,1.1):
            D,O=hold(s,last,q,f,300,L); w=lambda c:' '.join('%.4f'%c[i:i+60].max() for i in range(0,300,60))
            print(shape,N,'h',h,'seed',seed,'sJ %.3f'%last[0],'f',f,'dx/s:',w(D/last[0]),'ov/s:',w(O/last[0]),flush=True)

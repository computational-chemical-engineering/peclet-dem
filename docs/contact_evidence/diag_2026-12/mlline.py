"""The four-grain counterexample (D16) in dem: 160 separate lines of 4 grains on a frictionless floor, velocities (-v,0,0,v), the
middle pair pressed together; a far column of 64 grains lands and triggers the pass. Fine-converged; what does the pass change?"""
import os,sys,numpy as np
from peclet import dem
g=10.;dt=.01;gdt=g*dt;K=160
for v in (.25,.5,1.,1.5,2.,3.,4.,6.):
    col=np.array([(90.,90.,(.5+k)*.995) for k in range(64)]); ln=np.array([((i%16)*5+2+a*.995,(i//16)*3+2,.4975) for i in range(K) for a in range(4)]); P=np.r_[ln,col]; N=len(P); n4=4*K
    s=dem.Simulation(N); s.initialize_shape('sphere',radius=.5); s.set_domain((0,0,-1),(100,100,80)); s.set_periodic(False,False,False); s.set_gravity((0,0,-g)); s.add_plane((0,0,0),(0,0,1)); s.set_material_params(0.,0.,0.)
    s.set_solver_iterations(0,8); s.set_dt(dt); s.set_sleeping(False); s.set_stabilization('multilevel'); s.set_positions(np.c_[P,np.ones(N)].astype('f4'))
    V=np.zeros((N,3),'f4'); V[:n4:4,0]=-v*gdt; V[3:n4:4,0]=v*gdt; V[n4:,2]=-10*gdt; s.set_velocities(V)
    F=np.zeros((N,3),'f4'); F[1:n4:4,0]=(v+.3)*g; F[2:n4:4,0]=-(v+.3)*g; s.set_external_forces(F)
    for f in ('l.log','l.bin'):
        if os.path.exists(f): os.remove(f)
    os.environ.update(MLD_LOG='l.log',MLD_B='l.bin'); s.step(); os.environ.update(MLD_LOG='',MLD_B='')
    b=open('l.bin','rb').read(); st,n,it,lv=np.frombuffer(b,'i4',4); X=np.frombuffer(b,'f4',30*n,16).reshape(5,n,6)[:,:,:3].astype(float)/gdt
    o=lambda i:.5*(X[i][3:n4:4,0]-X[i][0:n4:4,0]); m=lambda i:np.abs(X[i][:n4,0].reshape(-1,4)[:,1:3]).max()
    ke=lambda i:(X[i][:n4]**2).sum(); a=o(1); ch=np.abs(X[1][:n4]-X[0][:n4]).max(1).reshape(-1,4).max(1)>.01
    print('v %.2f: cycles %d levels %d | outer speed before %.3f, control %.3f, V* %.3f; after pass mean %.3f min %.3f | lines changed %.0f%% | max |pass-V*| %.3f | KE lost %.0f%% (control %.0f%%) | probe change %.1e'%(v,it,lv,o(0).mean(),o(3).mean(),o(4).mean(),a.mean(),a.min(),100*ch.mean(),np.abs(X[1]-X[4])[:n4].max(),100*(1-ke(1)/ke(0)),100*(1-ke(3)/ke(0)),np.abs(X[2]-X[0])[:n4].max()),flush=True)

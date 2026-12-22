"""One sphere between two planes 2a closer than its diameter: deepest overlap a projection leaves. Theory 2a/(2-w)."""
import os,numpy as np
from peclet import dem
a=0.01
for w in ('0.5','1.0','1.5'):
    os.environ['DIAG_OMEGA']=w
    for it in (26,200):
        s=dem.Simulation(1); s.initialize_shape('sphere',radius=.5); s.set_domain((-2,)*3,(2,)*3); s.set_periodic(False,False,False); s.set_gravity((0,0,0)); s.set_solver_iterations(it,it)
        s.add_plane((0,0,-(.5-a)),(0,0,1)); s.add_plane((0,0,.5-a),(0,0,-1)); s.set_positions(np.array([[0,0,0,1.]],'f4')); s.set_scales(np.ones(1,'f4'))
        z=[]
        for _ in range(4): s.relax(); z.append(float(s.get_positions()[0][2]))
        print('w',w,'iters',it,'z after relax',np.round(z,5),'deepest overlap/a %.3f theory %.3f'%((abs(z[-1])+a)/a,2/(2-float(w))))

import sys; from rep import *
L=L_of(); o=[]
for k in (3500,4150,4300):
    z=state(k); s=make(z['pos'],z['quat'],z['scale'],L,26); s.relax(); o.append(np.array(s.get_positions())[:,:3])
np.save(sys.argv[1],np.array(o))

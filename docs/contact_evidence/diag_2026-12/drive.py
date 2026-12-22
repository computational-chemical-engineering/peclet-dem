"""drive.py K0 NSTEPS MODE(relax|step|pack) ITERS SCALEFAC TAG -- replay; one line per 25 + summary"""
import sys
from rep import *
k,n,mode,it,sf,tag=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),float(sys.argv[5]),sys.argv[6]
L=L_of(); z=state(k); s=make(z['pos'],z['quat'],z['scale']*sf,L,it,vel=z['vel'],ang=z['ang'])
if mode!='relax': s.set_thermostat(0.75,1e-3)
p=np.array(s.get_positions())[:,:3]; o0=s.compute_overlaps(); H=[]; t=time.time()
for j in range(n):
    if mode=='relax': s.relax()
    else:
        s.step(); o=ov(s)
        if mode=='pack' and o>0.0022:
            for _ in range(4):
                s.relax(); r=ov(s)
                if r>=0.98*o: break
                o=r
    q=np.array(s.get_positions())[:,:3]; H.append((np.linalg.norm(pbc(q-p,L),axis=1).max(),s.compute_overlaps())); p=q
    if H[-1][0]>1.0: break
H=np.array(H); a=analytic(p,np.array(s.get_quaternions()).reshape(-1,4),z['scale']*sf,L)
w=lambda c:' '.join('%.3f'%c[i:i+max(1,n//8)].max() for i in range(0,len(c),max(1,n//8)))
print(f"{tag:22s} k{k} {mode} it{it} sf{sf} ov0 {o0:.3f} | dx: {w(H[:,0])} | committed ov: {w(H[:,1])} | end {H[-1,1]:.4f} analytic {a[0]:.3f} | steps {len(H)} RUNAWAY={H[-1,0]>1.0} {time.time()-t:.0f}s",flush=True)

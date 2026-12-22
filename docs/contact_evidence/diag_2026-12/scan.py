import os,sys; from rep import *; from lp import *
L=L_of()
for k in map(int,sys.argv[1:]):
    z=state(k); s=make(z['pos'],z['quat'],z['scale'],L,26); os.environ['DIAG_DUMP']=f'd{k}.bin'; s.relax(); os.environ['DIAG_DUMP']=''
    D=load(f'd{k}.bin'); J,C0,A,B=rows(D); sg,x,r=smax(J,C0); P=pairs(D); inf=[p for p in P if p[5]<-1e-5]
    dx=np.linalg.norm(D['X'][-1]-D['X'][0],axis=1)
    par={}
    for p in P: par.setdefault((min(p[0],p[1]),max(p[0],p[1])),set()).add(tuple(np.round((D['q'][p[2],:3]-D['q'][p[0],:3]-D['q'][p[3],:3]+D['q'][p[1],:3])/L*(1 if p[0]<p[1] else -1)).astype(int)))
    print(k,'sc %.4f deepest C0 %.4f | global LP slack %.5f %s |x|max %.3f | infeasible pairs %d/%d | two-image pairs %d | dem dx max %.3f lam max %.3g sum %.3g iters %d'%(z['scale'],C0.min(),sg,'INFEASIBLE' if sg<-1e-5 else 'feasible',np.abs(x-x.reshape(-1,3).mean(0).repeat(22).reshape(3,22).T.ravel()).max(),len(inf),len(P),sum(len(v)>1 for v in par.values()),dx.max(),D['lam'].max(),D['lam'].sum(),len(D['X'])-1),flush=True)

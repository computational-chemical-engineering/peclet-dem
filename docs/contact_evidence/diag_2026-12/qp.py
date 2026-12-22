"""Feasible linearised problems: dem's converged projection vs the exact least-displacement QP (serial, no copies)."""
import os,numpy as np
from mini import *; from lp import *
def exact(D,n=20000,tol=1e-10):
    J,C0,A,B=rows(D); J=J.toarray(); d=(J**2).sum(1); d[d==0]=1; lam=np.zeros(len(C0)); x=np.zeros(J.shape[1])
    act=np.nonzero(C0<0.3)[0]
    for k in range(n):
        m=0
        for c in act:
            l=max(0,lam[c]-(C0[c]+J[c]@x)/d[c]); e=l-lam[c]
            if e: lam[c]=l; x+=J[c]*e; m=max(m,abs(e))
        if m<tol: break
    return x.reshape(-1,3),k,(C0+J@x).min()
for shape,N,h,L,seed,its in (('sphere',6,0,3.,1,3000),('sphere',6,0,3.,2,3000),('sphere',12,0,4.,1,3000)):
    s,last,q=jam(shape,N,seed,L,h); s.set_solver_iterations(its,its)
    for f in (1.002,1.005,1.01,1.03,1.06,1.1):
        os.environ['DIAG_DUMP']=''; g,p0=last; r=np.random.default_rng(9); p=np.ones((N,4),'f4'); p[:,:3]=p0[:,:3]+r.normal(size=(N,3))*(.03 if f<1.02 else 0)*g
        s.set_positions(p); s.set_quaternions(q); s.set_scales(np.ones(N,'f4')); s.set_growth_params(0.,g*f*(.97 if f<1.02 else 1))
        os.environ['DIAG_DUMP']='q.bin'; s.relax(); D=load('q.bin'); J,C0,A,B=rows(D); sg,_,_=smax(J,C0)
        X=(D['X'][-1]-D['X'][0]).astype(float); k_=D['q'][:,4]/D['q'][:,3]
        line='%s N%d seed%d f%.3f rows %d kmax %d minC0 %.4f LPslack %.4f iters %d |x|max %.4f resid minC %.5f lamsum %.3g'%(shape,N,seed,f,len(C0),k_.max(),C0.min(),sg,len(D['X'])-1,np.abs(X).max(),(C0+J@X.ravel()).min(),D['lam'].sum())
        if sg>1e-6: xe,ke,re=exact(D); line+=' | exact |x| %.4f  max|dem-exact| %.2e'%(np.abs(xe).max(),np.abs(xe-X).max())
        print(line,flush=True)

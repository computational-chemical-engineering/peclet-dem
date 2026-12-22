"""Infeasible state: what one projection leaves (deepest linearised row) vs start and LP optimum; omega / iterations / compliance, dem (split copies) vs serial (no copies)."""
import os,numpy as np
from mini import *; from lp import *
def serial(D,om,n):
    J,C0,A,B=rows(D); J=J.toarray(); d=(J**2).sum(1); d[d==0]=1; lam=0*C0; x=np.zeros(J.shape[1]); 
    for k in range(n):
        for c in range(len(C0)):
            l=max(0,lam[c]-om*(C0[c]+J[c]@x)/d[c]); x+=J[c]*(l-lam[c]); lam[c]=l
    r=C0+J@x; return r.min(),np.abs(x).max(),x
def lsq(D):
    from scipy.optimize import minimize
    J,C0,_,_=rows(D); J=J.toarray(); f=lambda x:((v:=np.minimum(0,C0+J@x))@v,2*J.T@v); r=minimize(f,np.zeros(J.shape[1]),jac=True,method='BFGS',options=dict(gtol=1e-12,maxiter=5000)); return (C0+J@r.x).min(),np.abs(r.x-np.tile(r.x.reshape(-1,3).mean(0),D['nr'])).max()
for N,L,seed in ((6,3.,1),(6,3.,2),(12,4.,1)):
    os.environ.update(DIAG_DUMP='',DIAG_OMEGA='1.5',DIAG_EPS='0'); s,last,q=jam('sphere',N,seed,L,0)
    for f in (1.03,1.1):
        g,p0=last; p=np.ones((N,4),'f4'); p[:,:3]=p0[:,:3]; out=[]
        for om in ('1.5','1.0','0.5'):
          for it in (26,27,400):
            s.set_solver_iterations(it,it); s.set_positions(p); s.set_scales(np.ones(N,'f4')); s.set_growth_params(0.,g*f)
            os.environ.update(DIAG_DUMP='q.bin',DIAG_OMEGA=om); s.relax(); os.environ['DIAG_DUMP']=''; D=load('q.bin'); J,C0,A,B=rows(D); X=(D['X'][-1]-D['X'][0]).astype(float); out.append('w%s it%d: %.3f'%(om,it,(C0+J@X.ravel()).min()/g/f))
        sg,_,_=smax(J,C0); a=serial(D,1.5,26); b=serial(D,1.0,26); c=serial(D,1.,400); l=lsq(D)
        print('N%d seed%d f%.2f start %.3f LPopt %.3f LSQ %.3f | dem %s | serial w1.5 %.3f w1.0 %.3f w1.0it400 %.3f'%(N,seed,f,C0.min()/g/f,sg/g/f,l[0]/g/f,' '.join(out),a[0]/g/f,b[0]/g/f,c[0]/g/f),flush=True)

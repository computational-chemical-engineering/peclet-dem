from lp import *
for k in (2000,4000,4150,4200,4250,4300,4330):
    D=load(f'd{k}.bin'); J,C0,A,B=rows(D); m=len(C0); r=np.arange(m); n3=3*D['nr']
    tA=np.cross(D['rA'],D['n']); tB=-np.cross(D['rB'],D['n'])
    Q=sp.csr_matrix((np.concatenate([tA.ravel(),tB.ravel()]),(np.tile(np.repeat(r,3),2),np.concatenate([(3*A[:,None]+np.arange(3)).ravel(),(3*B[:,None]+np.arange(3)).ravel()]))),shape=(m,n3))
    JJ=sp.hstack([J,Q]).tocsr(); out=[]
    s0=smax(J,C0)[0]
    for th in (0.01,0.05):
        n=2*n3; c=np.zeros(n+1); c[-1]=-1; bd=[(-.3,.3)]*n3+[(-th,th)]*n3+[(None,.01)]
        R=linprog(c,A_ub=sp.hstack([-JJ,np.ones((m,1))]).tocsr(),b_ub=C0,bounds=bd,method='highs',options=dict(time_limit=60)); out.append('th<=%.2f: %.5f'%(th,-R.fun) if R.fun is not None else 'th %.2f none'%th)
    print(k,'translation slack %.5f'%s0,*out,flush=True)

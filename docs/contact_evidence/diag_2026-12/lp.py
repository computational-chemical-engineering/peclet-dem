"""Feasibility audit of a dumped position phase: rows n.(dA-dB)+C0 >= s, d per REAL body (images folded)."""
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
def load(f):
    b=open(f,'rb').read(); hd=np.frombuffer(b,'i4',4); nr,npt,nc,it=map(int,hd); o=16
    ri=np.frombuffer(b,'i4',npt,o); o+=4*npt
    q=np.frombuffer(b,'f4',5*npt,o).reshape(npt,5); o+=20*npt
    rec=np.dtype([('ab','i4',2),('t','f4',11)]); c=np.frombuffer(b,rec,nc,o); o+=rec.itemsize*nc
    rest=np.frombuffer(b,'f4',-1,o); lam=rest[len(rest)-nc:]; X=rest[:len(rest)-nc].reshape(-1,nr,3)
    return dict(nr=nr,npt=npt,nc=nc,ri=ri,q=q,ab=c['ab'],n=c['t'][:,:3].astype(float),rA=c['t'][:,4:7].astype(float),rB=c['t'][:,7:10].astype(float),dist=c['t'][:,10].astype(float),X=X,lam=lam)
def rows(D):
    a,b=D['ab'].T; p=D['q'][:,:3].astype(float)
    C0=np.einsum('ij,ij->i',D['n'],p[a]+D['rA']-p[b]-D['rB'])
    A,B=D['ri'][a],D['ri'][b]; m=D['nc']; r=np.arange(m)
    J=sp.csr_matrix((np.concatenate([D['n'].ravel(),-D['n'].ravel()]),(np.concatenate([np.repeat(r,3)]*2),np.concatenate([(3*A[:,None]+np.arange(3)).ravel(),(3*B[:,None]+np.arange(3)).ravel()]))),shape=(m,3*D['nr']))
    return J,C0,A,B
def smax(J,C0,box=None):
    n=J.shape[1]; c=np.zeros(n+1); c[-1]=-1
    Aub=sp.hstack([-J,np.ones((J.shape[0],1))]).tocsr()
    bd=[(-box,box) if box else (None,None)]*n+[(None,1.0)]
    r=linprog(c,A_ub=Aub,b_ub=C0,bounds=bd,method='highs'); return (r.x[-1],r.x[:-1],r) if r.status==0 else (np.nan,None,r)
def pairs(D):
    """per slot pair (one image of a pair): own LP; returns list (A,B,slot pair,min C0,s*)"""
    J,C0,A,B=rows(D); lo=np.minimum(*D['ab'].T); hi=np.maximum(*D['ab'].T); key=lo.astype('i8')*100000+hi
    out=[]
    for k in np.unique(key):
        i=np.nonzero(key==k)[0]
        if C0[i].min()>=0: continue
        N=D['n'][i]; r=linprog([0,0,0,-1],A_ub=np.c_[-N,np.ones(len(i))],b_ub=C0[i],bounds=[(None,None)]*3+[(None,1)],method='highs')
        out.append((int(A[i[0]]),int(B[i[0]]),int(lo[i[0]]),int(hi[i[0]]),float(C0[i].min()),float(r.x[-1]),float((N@N.T).min())))
    return out

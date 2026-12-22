import numpy as np,sys
p,N=sys.argv[1],int(sys.argv[2]); L=float(sys.argv[3])
A={k:np.load(f'{p}{k}.npy') for k in sys.argv[4:]}
K=list(A)
def dd(a,b):
    d=a-b; n=3*N; d[:,:n]-=L*np.round(d[:,:n]/L); return np.abs(d)
for i in range(len(K)-1):
    x,y=K[i],K[i+1]; d=dd(A[x],A[y]); m=d.max(1); j=np.nonzero(m)[0]
    if len(j)==0: print(p,x,y,'bitwise identical over',len(m),'steps'); continue
    f=j[0]; print(p,x,y,'first diff step',f,' pos %.2e quat %.2e v %.2e w %.2e'%(d[f,:3*N].max(),d[f,3*N:7*N].max(),d[f,7*N:10*N].max(),d[f,10*N:].max()))
    print('   pos diff at +1,5,20,50,100,300:',['%.1e'%d[min(f+k,len(m)-1),:3*N].max() for k in (1,5,20,50,100,300)])

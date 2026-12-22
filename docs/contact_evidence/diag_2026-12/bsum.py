import sys,numpy as np
for fn in sys.argv[1:]:
    b=open(fn,'rb').read(); o=0; nA=1600; out=[]; gdt=.1
    while o<len(b):
        if o+16+120*2240+4>len(b): break
        st,n,it,lv=np.frombuffer(b,'i4',4,o); o+=16; F=np.frombuffer(b,'f4',30*n,o).reshape(5,n,6).astype(float); o+=120*n; k=np.frombuffer(b,'i4',1,o)[0]; o+=4
        V=F[:,:,:3]/gdt; vb,va,pr,ct,vs=V; N=lambda x:np.linalg.norm(x,axis=1); A=np.arange(n)<nA
        conv=A&(N(pr-vb)<=.04); ke=lambda v,m:(v[m]**2).sum()/m.sum()
        if conv.sum()<10: out.append((st,it,lv,conv.sum()/nA)+(np.nan,)*11); continue
        out.append((st,it,lv,conv.sum()/nA,N(va-vb)[conv].max(),np.median(N(va-vb)[conv]),N(ct-vb)[conv].max(),N(vs-vb)[conv].max(),N(va-vs)[conv].max(),N(ct-vs)[conv].max(),N(vb-vs)[conv].max(),ke(vb,conv),ke(va,conv),ke(ct,conv),ke(vs,conv)))
    X=np.array(out); print(fn,'passes',len(X)); np.set_printoptions(precision=3,suppress=True,linewidth=200)
    print('  step cycles levels convfrac | pass-before max, median | control-before max | V*-before max | pass-V* max | ctrl-V* max | before-V* max | KE before pass ctrl V*')
    for r in X[:6]: print('  ',' '.join('%.3g'%v for v in r))
    print('  median all',' '.join('%.3g'%v for v in np.nanmedian(X,0))); print('  max all   ',' '.join('%.3g'%v for v in np.nanmax(X,0)))

import sys,re,numpy as np
for fn in sys.argv[1:]:
    R=[];P=[]
    for l in open(fn):
        if l.startswith('NEXT'):
            x=[float(re.search(r'prevPass (\d)',l).group(1))]+[float(v) for v in re.findall(r'(?:vstart|r0|vN|rN|sweeps|vconv) ([-\d.e+naif]+)',l)]; a=x[1:7]; b=x[7:13]; R.append([x[0]]+a+b)
        elif l.startswith('PASS'): P.append([float(re.search(k+r' ([-\d.e+naif]+)',l).group(1)) for k in ('res','levels','iters','defect_before','after','maxdefect','vmax_before')]+[float(l.split()[-1])])
    R=np.array(R);P=np.array(P)
    if len(P): print(fn,'PASSES',len(P),'median: trigger res %.3g levels %g cycles %g defect before %.2g after %.2g max defect/gdt %.3g vmax before %.3g after %.3g'%tuple(np.median(P,0)))
    for q,nm in ((1,'after a pass'),(0,'control')):
        r=R[R[:,0]==q] if len(R) else R
        if len(r): m=np.median(r,0); print('  %-12s n=%d | stored: vstart %.3g r0 %.3g vN %.3g rN %.3g sweeps %g | zero: vstart %.3g r0 %.3g vN %.3g rN %.3g sweeps %g | stored/zero sweeps %.2f; stored better r0 %.0f%% vN %.0f%% sweeps %.0f%%'%(nm,len(r),*m[1:6],*m[7:12],np.median(r[:,5]/r[:,11]),100*(r[:,2]<=r[:,8]).mean(),100*(r[:,3]<=r[:,9]).mean(),100*(r[:,5]<=r[:,11]).mean()))

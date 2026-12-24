from core import *
import separate as sep
from register import warp
D=R.parent/'research/out/separate'
def estimate(c,k):
    src=c+'_'+k+'.npz'
    d=load(OUT/'drift'/src)
    p=load(OLD.parent/'pulse'/src)
    t,u,w=d['t'],d['u'],p['visibility']
    n=int(d['size'])
    # Traces in field of width 352. Background is estimated from periphery.
    delta=(p['flow'][:,3:5]+p['flow'][:,5:7])*np.diff(t)[:,None]*352./192.
    w=np.sqrt(w[:-1]*w[1:])
    stats=dict(t=t,u=u,zero=np.zeros((len(t),2)),previous=d['shift'])
    for mode in ('pulse','slow','joint','wave'):
        a,b=sep.split(t,u,delta,w,d['links'],mode)
        stats[mode]=(a+b)*n/352.
        if mode in ('joint','wave'):
            stats[mode+'_slow']=a*n/352.;stats[mode+'_fast']=b*n/352.
    stats['combined']=stats['previous']+stats['joint_fast']
    stats['direct']=np.vstack([np.zeros((1,2)),np.cumsum(delta*n/352.,axis=0)])
    np.savez_compressed(D/src,**stats)
def score(c,k,z):
    a=load(D/(c+'_'+k+'.npz'))
    idx=rot.frames(z,c,k)
    u=a['u']
    rows1=[]
    for group,lag in [('adjacent',1),('quarter',2),('repeat',0)]:
        for i in idx:
            j=int(np.argmin(abs(u-u[i]-1.))) if not lag else i+lag
            if j not in idx or (not lag and abs(u[j]-u[i]-1.)>.055):continue
            m=rot.mask(z,c,k,i);ref=rot.mask(z,c,k,j)
            for name in ['zero','previous','direct','pulse','slow','joint_slow','joint','wave','combined']:
                pred=warp(m,a[name][j]-a[name][i])
                dice=2.*(pred&ref).sum()/max(1,pred.sum()+ref.sum())
                rows1.append(dict(case=c,view=k,i=i,j=j,group=group,mode=name,dice=dice))
    return rows1
def main():
    D.mkdir(parents=True,exist_ok=True)
    dump(D/'synthetic.json',sep.simulate())
    series=[('C0'+str(i),k) for i in range(1,7) for k in ('AB' if i==3 else 'ABC')]
    for c,k in series:estimate(c,k)
    dump(D/'freeze.json',{p.name:rot.sha(p) for p in D.glob('C??_?.npz')})
    records=[]
    for c,k in series:
        with ZipFile(ARCH/(c+'.zip')) as z:records.extend(score(c,k,z))
    rot.writecsv(D/'pairs.csv',records)
    summary=[]
    for group in ('adjacent','quarter','repeat'):
        for method in dict.fromkeys(r['mode'] for r in records):
            def values(n):
                vals={(c,k):[r['dice'] for r in records if r['case']==c and r['view']==k and r['group']==group and r['mode']==n] for c,k in series}
                return np.array([np.median(v) for v in vals.values() if v]),sum(map(len,vals.values()))
            b,_=values('zero');v,num=values(method)
            summary.append(dict(group=group,mode=method,n_series=len(v),intervals=num,
                 median=float(np.median(v)),mean=float(np.mean(v)),improved=int(sum(v>b)),delta=np.median(v-b)))
            print(group,method,len(v),num,round(np.median(v),4),int(sum(v>b)))
    rot.writecsv(D/'summary.csv',summary)
if __name__=='__main__':main()

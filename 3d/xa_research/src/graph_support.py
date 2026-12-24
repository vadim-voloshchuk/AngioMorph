"""Inductive case-held-out simplified graph convolution with a ridge head, NumPy only."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[1]/'out'
SRC=ROOT/'branch'
OUT=ROOT/'graph_support'
FEATURES=['log_length','straightness','mean_radius','radius_cv','radius_delta','thin_share',
          'coverage','axis','log_degree','nearest_endpoint']
MODES=['constant','small_radius','ridge','sgc2','ridge_sgc2']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,a):p.write_text(json.dumps(a,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def table(p,a):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=a[0]);wr.writeheader();wr.writerows(a)
def graph(xyz,radii,thin,offsets,reliability):
    """Nodes are original fragments. Adjacency uses only their 3D endpoints."""
    ends=[];rows=[]
    for k,(i,j) in enumerate(zip(offsets[:-1],offsets[1:])):
        p=xyz[i:j];r=radii[i:j];length=np.linalg.norm(np.diff(p,axis=0),axis=-1).sum()
        ends.append(p[[0,-1]])
        rows.append([np.log1p(length),np.linalg.norm(p[-1]-p[0])/max(length,1.e-8),
                     r.mean(),r.std()/max(r.mean(),1.e-8),abs(r[0]-r[-1]),thin[i:j].mean(),*reliability[k,:2]])
    ends=np.array(ends)
    dist=np.linalg.norm(ends[:,None,:,None,:]-ends[None,:,None,:,:],axis=-1).min(axis=(2,3))
    np.fill_diagonal(dist,np.inf)
    W=np.where(dist<=9.6,np.exp(-.5*(dist/4.8)**2),0.)
    X=np.column_stack([rows,np.log1p(W.sum(axis=1)),np.minimum(20.,dist.min(axis=1))])
    np.fill_diagonal(W,1.)
    root=np.sqrt(W.sum(axis=1))
    return X,W/(root[:,None]*root[None,:])

def load():
    groups=[]
    frozen=read(SRC/'freeze.json')
    for q in read(SRC/'protocol.json')['paired_folds']:
        name=q['case']+'_'+q['pair'];d=SRC/'pred'/name
        assert sha(d/'fit.json')==frozen[name] and sha(d/'hypotheses.npz')==read(d/'fit.json')['prediction']
        with np.load(d/'hypotheses.npz',allow_pickle=False) as m:
            n=int(m['base'])
            assert np.all(m['source'][:n]<0)
            x,a=graph(m['xyz'],m['radii'],m['thin'],m['offsets'][:n+1],m['inputs'][:n])
            valid=np.flatnonzero(m['eligible'][:n])
        with np.load(d/'evaluation.npz',allow_pickle=False) as e:
            hits=e['flags'][:,:,valid].sum(axis=0)
            t=len(e['frames'])
        groups.append(dict(name=name,case=q['case'],pair=q['pair'],x=x,a=a,valid=valid,
                           y=hits[0]/t,negative=hits[1:].mean(axis=0)/t,hits=hits[0],frames=t))
    assert len(groups)==15 and sum(len(g['valid']) for g in groups)==257
    assert sum(g['hits'].sum() for g in groups)==29 and sum(g['frames'] for g in groups)==173
    return groups

def fit(train,test):
    assert set(g['case'] for g in train).isdisjoint(g['case'] for g in test)
    train_x=np.vstack([g['x'][g['valid']] for g in train])
    center=train_x.mean(axis=0);scale=np.maximum(train_x.std(axis=0),1e-6)
    def data(group):
        out=[]
        for g in group:
            x=(g['x']-center)/scale
            h=g['a']@(g['a']@x)
            out.append(np.column_stack([x,h])[g['valid']])
        return np.vstack(out)
    tx=data(train);vx=data(test)
    ty=np.concatenate([g['y'] for g in train]);mu=ty.mean()
    # Constant and inverse-radius weighted baselines, with the same mean on training data.
    inv=lambda x:1./np.maximum(.05,x[:,2]*scale[2]+center[2])
    preds={'constant':np.full(len(vx),mu),'small_radius':np.clip(mu*inv(vx)/inv(tx).mean(),0,1)}
    p=len(FEATURES)
    for name,idx in [('ridge',slice(0,p)),('sgc2',slice(p,None)),('ridge_sgc2',slice(None))]:
        a=tx[:,idx];b=vx[:,idx]
        z=a-a.mean(axis=0)
        coef=np.linalg.solve(z.T@z+(.25*len(a))*np.eye(a.shape[1]),z.T@(ty-mu))
        preds[name]=np.clip(mu+(b-a.mean(axis=0))@coef,0,1)
    return preds
def top(values):
    # Fractional ties remove ordering bias for constant and clipped predictors.
    k=max(1,int(np.ceil(.2*len(values))))
    v=np.sort(values)[-k]
    selected=(values>v).astype(float);eq=values==v
    selected[eq]=(k-selected.sum())/eq.sum()
    assert abs(selected.sum()-k)<1e-6
    return selected
def metrics(y,neg,p):
    w=top(p)
    avg=lambda x:float(w@x/w.sum())
    return dict(mse=float(np.mean((p-y)**2)),mae=float(np.mean(abs(p-y))),
                rate=float(y.mean()),top_rate=avg(y),top_shifted=avg(neg),excess=avg(y-neg),
                any=float((y>0).mean()),top_any=avg(y>0))
def synthetic():
    # Graph permutation equivariance, no cross-index smoothing between disconnected traces.
    x=np.array([[0,0,0],[1,0,0],[2,1,0],[3,1,0],[30,1,0],[31,2,1]],float)
    r=np.arange(1,7)*.1
    def run(ids):
        xx=x.reshape(3,2,3)[ids].reshape(-1,3)
        rr=r.reshape(3,2)[ids].ravel()
        return graph(xx,rr,rr>.35,np.arange(4)*2,np.ones((3,2)))
    f,a=run([0,1,2]);idx=[2,0,1];g,b=run(idx)
    assert a[2,0]==a[2,1]==0 and a[2,2]==1
    assert np.allclose((a@a@f)[idx],b@b@g)
    assert np.allclose(top(np.zeros(10)),.2)
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    spec=dict(code=sha(Path(__file__)),baseline=sha(SRC/'freeze.json'),modes=MODES,features=FEATURES,
              retrospective=True,split='leave one study out across all projections',ridge_alpha_per_node=.25,
              decisions='all frozen eligible original fragments, top 20 percent per held study; average all 5 studies equally')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==spec
    else:save(OUT/'protocol.json',spec)
    synthetic()
    graphs=load();cases=sorted({g['case'] for g in graphs})
    assert len(cases)==5
    rows=[];detail=[]
    for c in cases:
        train=[g for g in graphs if g['case']!=c];test=[g for g in graphs if g['case']==c]
        assert len(train)==12 and len(test)==3
        pred=fit(train,test)
        # Replacing all held outcomes must leave every prediction identical.
        altered=fit(train,[{k:v for k,v in g.items() if k not in ('y','negative','hits','frames')} for g in test])
        assert all(np.array_equal(pred[k],altered[k]) for k in MODES)
        y=np.concatenate([g['y'] for g in test]);neg=np.concatenate([g['negative'] for g in test])
        for k in MODES:
            rows.append(dict(case=c,model=k,n=len(y),**metrics(y,neg,pred[k])))
        i=0
        for g in test:
            for j in g['valid']:
                detail.append(dict(case=c,pair=g['pair'],path=int(j),target=y[i],shifted=neg[i],
                                   **{k:pred[k][i] for k in MODES}))
                i+=1
        assert i==len(y)
    summary=[]
    for mode in MODES:
        curr=[v for v in rows if v['model']==mode]
        macro={k:float(np.mean([v[k] for v in curr])) for k in metrics(y,neg,pred[mode])}
        base=[v for v in rows if v['model']=='constant']
        lin=[v for v in rows if v['model']=='ridge']
        d=np.array([v['mse']-w['mse'] for v,w in zip(curr,lin)])
        jack=[np.delete(d,i).mean() for i in range(len(d))]
        summary.append(dict(model=mode,**macro,mse_better_constant=sum(v['mse']<w['mse'] for v,w in zip(curr,base)),
                            mse_better_ridge=int((d<0).sum()),jack_min=float(min(jack)),jack_max=float(max(jack))))
    table(OUT/'summary.csv',summary);table(OUT/'studies.csv',rows);table(OUT/'predictions.csv',detail)
    save(OUT/'report.json',dict(summary=summary,n=len(detail),any=sum(int(v['target']>0) for v in detail),
         total_nodes=sum(len(g['x']) for g in graphs),frames=sum(g['frames'] for g in graphs),
         synthetic_permutation=True,held_label_ablation=True))
    for v in summary:print(v['model'],*[round(float(x),7) for x in list(v.values())[1:]])
    print('positive',sum(int(v['target']>0) for v in detail))
if __name__=='__main__':main()

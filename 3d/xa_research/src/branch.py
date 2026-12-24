"""Pair-only branch hypotheses and a held-axis diagnostic. No file or network access."""
import numpy as np
import cv2 as cv
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

MODES=('base','near','mask','tangent','selective')
OFFSETS=np.array([[0,0],[8,0],[-8,0],[0,8],[0,-8]])
SPEC=dict(modes=list(MODES),spacing_u=.18,max_gap_u=4.8,min_gap_u=.8,
          mask_min=.85,axis_min=.50,min_cos=.55,radius_ratio=2.2,margin=.12,
          thin_radius_512=2.,native_tolerance=2.,max_axis_angle_deg=35.,
          min_projected_length_512=4.,fraction=.60,frame_fraction=.50,
          negative_offsets_512=OFFSETS.tolist())


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def uv(P,x):
    q=x@P[:,:3].T+P[:,3]
    assert np.min(q[:,2])>0.
    return q[:,:2]/q[:,2:]


def edge(x,r):
    x=np.asarray(x,float);r=np.broadcast_to(r,(len(x),))
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=1))]
    assert arc[-1]>0 and np.all(r>0)
    a=np.linspace(0,arc[-1],max(3,1+int(np.ceil(arc[-1]/SPEC['spacing_u']))))
    p=np.column_stack([np.interp(a,arc,v) for v in x.T])
    return dict(x=p,r=np.interp(a,arc,r),source=-1,target=-1,ends=(),cosine=1.,ratio=1.)


def skeleton(mask):
    s=skeletonize(np.ascontiguousarray(mask))
    yx=np.argwhere(s)
    tree=cKDTree(yx[:,::-1])
    width=cv.distanceTransform(mask.astype(np.uint8),cv.DIST_L2,cv.DIST_MASK_PRECISE)
    thin=(width[s]-.5)*512./len(mask)<=SPEC['thin_radius_512']
    return tree,thin


def describe(items,masks,cameras):
    offsets=np.cumsum([0]+[len(q['x']) for q in items])
    x=np.vstack([q['x'] for q in items])
    r=np.hstack([q['r'] for q in items])
    u=[];a=[];width=[]
    for mask,P in zip(masks,cameras):
        n=len(mask)
        tree,_=skeleton(mask)
        p=uv(P,x)
        i,j=np.floor(p+.5).astype(int).T
        ok=(i>=0)&(j>=0)&(i<n)&(j<n)
        ok[ok]=mask[j[ok],i[ok]]
        u.append(ok)
        d=tree.query(p)[0]
        a.append(d<=2.*n/512.)
        f=np.linalg.norm(np.cross(P[0,:3],P[2,:3]))
        width.append(f*r/(x@P[2,:3]+P[2,3])*512./n)
    for item,i,j in zip(items,offsets,offsets[1:]):
        item['coverage']=min(float(y[i:j].mean()) for y in u)
        item['axis']=min(float(y[i:j].mean()) for y in a)
        item['thin']=np.maximum(width[0][i:j],width[1][i:j])<=SPEC['thin_radius_512']


def proposals(parts):
    x=np.vstack([item['x'] for item in parts])
    ids=np.repeat(np.arange(len(parts)),[len(q['x']) for q in parts])
    first=np.cumsum([0]+[len(q['x']) for q in parts])
    tree=cKDTree(x)
    seen=set()
    for i,source in enumerate(parts):
        for side in [0,-1]:
            start=source['x'][side]
            vec=unit(start-source['x'][min(5,len(source['x'])-1) if side==0 else -min(6,len(source['x']))])
            near=np.array(tree.query_ball_point(start,SPEC['max_gap_u']),int)
            for j in np.unique(ids[near]):
                if j==i:continue
                target=parts[j]
                q=near[ids[near]==j]-first[j]
                k=q[np.argmin(np.linalg.norm(target['x'][q]-start,axis=1))]
                end=target['x'][k]
                diff=end-start;d=float(np.linalg.norm(diff))
                if d<SPEC['min_gap_u']:continue
                direction=unit(diff)
                keys=[(int(i),int(side))]
                finish=direction
                if k<=2 or k>=len(target['x'])-3:
                    another=0 if k<=2 else -1
                    keys.append((int(j),another))
                    ix=min(5,len(target['x'])-1)
                    finish=unit(target['x'][ix if another==0 else -1-ix]-target['x'][another])
                token=tuple(sorted(keys)) if len(keys)==2 else (keys[0],int(j),int(k))
                if token in seen:continue
                seen.add(token)
                cosine=float(min(vec@direction,finish@direction))
                r=source['r'][side];s=target['r'][k]
                e=edge([start,end],[r,s])
                e.update(source=int(i),target=int(j),ends=tuple(keys),gap=d,cosine=cosine,
                         ratio=float(max(r,s)/min(r,s)))
                yield e


def select(items,count,mode):
    n=len(items)
    out=np.zeros(n,bool);out[:count]=True
    if mode=='base':return out
    if mode=='selective':
        out[:count]=[e['axis']>=.75 and e['coverage']>=.90 for e in items[:count]]
    candidates=[];competition={}
    guarded=mode in ('tangent','selective')
    for k in range(count,n):
        e=items[k]
        if not (out[e['source']] and out[e['target']]):continue
        if mode!='near' and (e['coverage']<SPEC['mask_min'] or e['axis']<SPEC['axis_min']):continue
        cost=e['gap']/SPEC['max_gap_u']
        if mode!='near':cost+=1.-e['axis']+2.*(1.-e['coverage'])
        if guarded:
            if e['cosine']<SPEC['min_cos'] or e['ratio']>SPEC['radius_ratio']:continue
            cost+=.8*(1.-e['cosine'])+.3*np.log(e['ratio'])
        candidates.append((cost,k))
        for end in e['ends']:competition.setdefault(end,[]).append((cost,k))
    parent=np.arange(count);used=set()
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    for cost,k in sorted(candidates):
        e=items[k];ends=e['ends']
        if any(end in used for end in ends):continue
        if guarded and any(any(j!=k and c<cost+SPEC['margin'] for c,j in competition[end]) for end in ends):
            continue
        i,j=root(e['source']),root(e['target'])
        if i==j:continue
        parent[i]=j
        out[k]=True
        used.update(ends)
    return out


def reconstruct(paths,masks,cameras):
    parts=[edge(x,r) for x,r in paths]
    candidates=list(proposals(parts))
    items=parts+candidates
    describe(items,masks,cameras)
    chosen=np.stack([select(items,len(parts),m) for m in MODES])
    offsets=np.cumsum([0]+[len(q['x']) for q in items])
    return dict(xyz=np.vstack([q['x'] for q in items]),radii=np.hstack([q['r'] for q in items]),
        thin=np.hstack([q['thin'] for q in items]),offsets=offsets,selected=chosen,base=len(parts),
        source=np.array([q['source'] for q in items]),target=np.array([q['target'] for q in items]),
        inputs=np.array([[q['coverage'],q['axis'],q['cosine'],q['ratio']] for q in items]))


def projected(candidates,P,n):
    active=np.any(candidates['selected'],axis=0)
    ids=np.flatnonzero(active)
    p=uv(P,candidates['xyz'])
    offsets=candidates['offsets']
    x=[];t=[];which=[];valid=[]
    for k in ids:
        i,j=offsets[k:k+2];q=p[i:j]
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        # Uniform projected sampling prevents foreshortened trajectories gaining weight.
        u=np.linspace(0,arc[-1],max(3,1+int(np.ceil(arc[-1]/.75))))
        curve=np.column_stack([np.interp(u,arc,v) for v in q.T])
        thin=np.interp(u,arc,candidates['thin'][i:j])>.5
        use=thin & (u>=.08*arc[-1]) & (u<=.92*arc[-1])
        valid.append(use.sum()>=4 and arc[-1]*512./n>=SPEC['min_projected_length_512'] and thin.mean()>=.6)
        which.extend([k]*len(u))
        x.append(curve);t.append(unit(np.gradient(curve,axis=0)))
    xy=np.vstack(x);tangent=np.vstack(t);which=np.array(which)
    eligible=np.zeros(len(active),bool);eligible[ids]=valid
    # Keep only thin locations in the central 84% for path confirmation.
    keep=np.zeros(len(xy),bool)
    begin=0
    for k,curve in zip(ids,x):
        i,j=offsets[k:k+2]
        q=p[i:j];arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        u=np.linspace(0,arc[-1],len(curve))
        keep[begin:begin+len(u)]=(np.interp(u,arc,candidates['thin'][i:j])>.5)&(u>=.08*arc[-1])&(u<=.92*arc[-1])
        begin+=len(u)
    return xy,tangent,which,eligible,keep


def reference(m):
    tree,thin=skeleton(m)
    pts=tree.data
    _,idx=tree.query(pts,k=min(len(pts),7))
    q=pts[idx]-pts[idx].mean(axis=1,keepdims=True)
    lambdas,vec=np.linalg.eigh(q.transpose(0,2,1)@q)
    tangent=vec[:,:,-1]
    oriented=lambdas[:,1]>2.*lambdas[:,0]
    return tree,thin,tangent,oriented


def evaluate(model,proj,ref,n):
    xy,tan,which,eligible,keep=proj
    tree,thin,tangent,oriented=ref
    count=len(eligible)
    use=keep&eligible[which]
    ids=which[use];support=[]
    if not len(ids):return np.zeros((len(OFFSETS),count),bool),np.zeros((len(MODES),3))
    total=np.bincount(ids,minlength=count)
    for dx in OFFSETS:
        d,j=tree.query(xy[use]+dx*n/512.)
        directional=np.abs((tangent[j]*tan[use]).sum(axis=1))>=np.cos(np.deg2rad(SPEC['max_axis_angle_deg']))
        ok=(d<=SPEC['native_tolerance'])&thin[j]&oriented[j]&directional
        positive=np.bincount(ids,weights=ok,minlength=count)
        support.append(eligible&(positive>=total*SPEC['fraction']))
    data=[]
    for selected in model['selected']:
        take=selected[which]
        if not take.any():data.append([0.,0.,0.]);continue
        d=tree.query(xy[take])[0]
        pr=float((d<=2.).mean())
        back=cKDTree(xy[take]).query(tree.data)[0]
        recall=float((back<=2.).mean())
        data.append([pr,2*pr*recall/max(pr+recall,1.e-9),float((back[thin]<=2.).mean()) if thin.any() else np.nan])
    return np.array(support),np.array(data)

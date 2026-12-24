"""Portable geometric, topological and terminology checks for reconstructed tube axes."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EPS=1e-6
# Jitter in native pixels. The negative positions are normalized to a 512 grid.
JITTER=np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1]],float)
NEG=8*np.stack([np.cos(np.arange(8)*np.pi/4),np.sin(np.arange(8)*np.pi/4)],-1)
RULES=dict(arm_length_u=5.,central_samples=13,mask_fraction=.80,axis_fraction=.55,
           max_axis_angle_deg=35,axis_radius_native=2.,junction_radius_512=3.,
           jitter_min=3,jitter_trials=5,anchor_margin=.075,required_views=2,
           repeated_fraction=.50,minimum_positive_frames=3,negative_copies=8,
           gap_limit_u=4.8,side_min_deg=24.,bend_max_deg=60.,max_radius_ratio=2.5,
           thin_radius_512=2.,min_arm_projection_512=3.)
COS=np.cos(np.deg2rad(35))
# Typical routes only. Alternate anatomy remains possible even for a rejected assignment.
TERMS={
 'LM':('ствол левой коронарной артерии',['ROOT'],'left_ostium'),
 'RCA':('правая коронарная артерия',['ROOT'],'right_ostium'),
 'LAD':('передняя межжелудочковая ветвь',['LM','ROOT'],'anterior_groove'),
 'LCX':('огибающая ветвь',['LM','ROOT'],'left_av_groove'),
 'RI':('промежуточная ветвь',['LM'],'between_lad_lcx'),
 'DIA':('диагональная ветвь',['LAD'],'anterolateral_wall'),
 'SEP':('перегородочная ветвь',['LAD','PDA'],'septum'),
 'OM':('ветвь тупого края',['LCX'],'lateral_wall'),
 'PDA':('задняя межжелудочковая ветвь',['RCA','LCX'],'posterior_groove'),
 'PL':('заднебоковая ветвь',['RCA','LCX'],'posterolateral_wall'),
 'RV':('правожелудочковая ветвь',['RCA'],'right_ventricle'),
 'ATR':('предсердная ветвь',['LCX','RCA'],'atrial_wall')}
LANDMARKS=dict(left_ostium='левое венечное устье',right_ostium='правое венечное устье',
 anterior_groove='передняя межжелудочковая борозда',left_av_groove='левая предсердно-желудочковая борозда',
 between_lad_lcx='отдельное отхождение между двумя определёнными ветвями при тройном делении',
 anterolateral_wall='переднебоковая стенка левого желудочка',septum='вход в межжелудочковую перегородку',
 lateral_wall='боковая стенка левого желудочка',posterior_groove='задняя межжелудочковая борозда',
 posterolateral_wall='заднебоковая стенка левого желудочка',right_ventricle='правый желудочек',
 atrial_wall='стенка предсердия')
REASONS={
 'no_origin':'Устье и ориентация кровотока не подтверждены.',
 'no_landmark':'Нет независимого анатомического ориентира.',
 'unlinked':'Указана отдельная ось без родительского узла.',
 'seed':'Корень алгоритма не определяет анатомическое устье.',
 'no_control':'Нет независимого третьего вида.',
 'fit_only':'Все доступные виды использованы при построении.',
 'weak_axis':'Менее двух входов поддерживают ход оси и её направление.',
 'weak_joint':'Не прослеживается непрерывный переход и необходимые плечи на двух входах.',
 'unstable':'Попадание теряется при сдвиге входа на один пиксель.',
 'ambiguous':'Конкурирующий родитель имеет близкую поддержку.',
 'null':'Смещённое положение также проходит проверку.',
 'no_repeat':'Недостаточно повторных совпадений на независимом ракурсе.',
 'no_thin':'Недостаточная опора на размеченную тонкую ось.',
 'wide':'Критерий тонкости в двух входах не выполнен.',
 'gap':'Разрыв превышает размер окна поиска.',
 'short':'Для двух плеч нет достаточной длины.',
 'bend':'Направление в месте перехода резко изменяется.',
 'parallel':'Новая ветвь не отделяется по направлению от соседней оси.',
 'ratio':'Слишком большой перепад локальных радиусов для модели.',
 'near_others':'Другой участок проходит рядом с этой осью. Слияние не выполнялось.',
 'multi':'В одном узле сходятся не менее четырёх плеч. Единственная бифуркация не установлена.',
 'cycle':'Возникает цикл или повторное использование одного конца.',
 'time_sparse':'Нет сопоставимых пар временных оценок.',
 'geometry_supported':'Пройдены геометрические проверки, включая независимый вид. Имя остаётся открытым.'}
STATUS={'accepted':'Поддержано по геометрии','uncertain':'Недостаточно данных','rejected':'Отклонено правилом проверки'}
def nomenclature(parent=None,landmarks=(),verified_root=False,verified_chain=False,daughters=0):
    """Do not infer anatomy from rotation, degree or tube thickness."""
    if not verified_root or not verified_chain:return []
    landmarks=set(landmarks)
    return [k for k,(_,parents,site) in TERMS.items() if parent in parents and site in landmarks
            and (k!='RI' or daughters>=3)
            and (parent!='ROOT' or k in ('LM','RCA') or 'independent_ostium' in landmarks)]

def arc(x):
    return np.r_[0,np.cumsum(np.linalg.norm(np.diff(x,axis=0),axis=-1))]
def sample(x,n=13,length=None,skip=.0):
    a=arc(x)
    u=np.linspace(skip,1.,n)*(a[-1] if length is None else min(length,a[-1]))
    return np.stack([np.interp(u,a,s) for s in x.T],axis=-1)
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)
def angle(a,b):
    if min(np.linalg.norm(a),np.linalg.norm(b))<EPS:return None
    return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))
def uv(P,x):
    p=x@P[:,:3].T+P[:,3]
    if np.min(p[...,2])<=0:raise ValueError('Nonpositive depth')
    return p[...,:2]/p[...,2:]
def validate(paths):
    """Only explicit parent indices define connected nodes. No implicit geometric snaps."""
    by={p['id']:p for p in paths}
    if not paths or len(by)!=len(paths):raise ValueError('Duplicate or absent ID')
    sites={};roots=[];depth={}
    for k,p in by.items():
        x=np.asarray(p['xyz'],float);r=np.asarray(p['radii'],float)
        if x.ndim!=2 or len(x)<2 or x.shape[1]!=3 or r.shape!=(len(x),):raise ValueError('Shape')
        if not (np.isfinite(x).all() and np.isfinite(r).all() and np.all(r>0)):raise ValueError('Radius or coordinates')
        if not (np.diff(arc(x))>EPS).all():raise ValueError('Zero step')
        parent=p.get('parent')
        if parent is None:
            roots.append(k);continue
        j=p.get('parent_index')
        if parent not in by or type(j)!=int or not 0<=j<len(by[parent]['xyz']):raise ValueError('Parent index')
        if np.linalg.norm(np.asarray(by[parent]['xyz'][j])-x[0])>EPS:raise ValueError('Detached node')
        sites.setdefault((parent,j),[]).append(k)
    for k in by:
        trail=[];cur=k
        while cur is not None:
            if cur in trail:raise ValueError('Cycle')
            trail.append(cur);cur=by[cur].get('parent')
        depth[k]=len(trail)-1
    # Merge only explicitly identified parent/child starts, transitively.
    canon={}
    for (p,j),children in sites.items():
        while j==0 and by[p].get('parent') is not None:
            p,j=by[p]['parent'],by[p]['parent_index']
        canon.setdefault((p,j),[]).extend(children)
    details=[];radials={}
    for (p,j),children in canon.items():
        par=by[p];xyz=np.asarray(par['xyz']);rr=np.asarray(par['radii'])
        arms=[];ids=[]
        for tag,x,r in [('toward_start',xyz[:j+1][::-1],rr[:j+1][::-1]),('toward_end',xyz[j:],rr[j:])]+[
               (child,np.asarray(by[child]['xyz']),np.asarray(by[child]['radii'])) for child in children]:
            if len(x)<2:continue
            u=arc(x);window=(u>=min(.8,.3*u[-1]))&(u<=3.)
            radius=float(np.median(r[window])) if window.any() else float(r[0])
            arms.append((sample(x,2,3.)[1]-x[0],radius));ids.append(tag)
        degree=len(arms)
        for child in children:radials[child]=degree
        angles=[round(angle(a[0],b[0]),2) for i,a in enumerate(arms) for b in arms[:i]
                if angle(a[0],b[0]) is not None]
        ratios={}
        if 'toward_start' in ids and degree>=3:
            ratios={str(k):round(sum(a[1]**k for a in arms[1:])/arms[0][1]**k,4) for k in (2,7/3,3)}
        details.append(dict(parent=p,index=j,children=children,degree=degree,xyz=xyz[j].tolist(),
             arm_ids=ids,angles_deg=angles,arm_radii_u=[a[1] for a in arms],power_ratio=ratios))
    nodes=len(roots)+len(by)+sum(0<j<len(by[p]['xyz'])-1 for p,j in canon)
    edges=len(by)+sum(0<j<len(by[p]['xyz'])-1 for p,j in canon)
    assert edges-nodes+len(roots)==0
    return dict(roots=roots,depth=depth,nodes=nodes,edges=edges,cycles=0,junctions=details,degree=radials)
def reference(mask):
    s=skeletonize(np.ascontiguousarray(mask>0));pts=np.argwhere(s)[:,::-1].astype(float)
    if len(pts)<8:raise ValueError('No usable axis')
    tree=cKDTree(pts)
    nearest=tree.query(pts,k=7)[1]
    q=pts[nearest];q-=q.mean(axis=1,keepdims=True)
    lambdas,vec=np.linalg.eigh(q.transpose(0,2,1)@q)
    orient=lambdas[:,1]>2*lambdas[:,0]
    width=(ndi.distance_transform_edt(mask)[s]-.5)*512./len(mask)
    # Count distinct occupied arcs on the 8-connected neighbour ring.
    a=np.pad(s,1);n=len(s)
    offsets=[(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    pre=[a[1+i:1+i+n,1+j:1+j+n][s] for i,j in offsets]
    tips=np.sum([p&~pre[k-1] for k,p in enumerate(pre)],axis=0)
    forks=pts[tips>=3]
    return tree,vec[:,:,-1],orient,width,cKDTree(forks) if len(forks) else None,mask
def evaluate(xyz,P,ref,offsets):
    """Uniform 3D samples on each arm. Nearest skeleton criterion per sample."""
    tree,tan,ori,w,fork,mask=ref
    n=len(mask);p=uv(P,xyz)
    t=unit(np.gradient(p,axis=-2))
    loc=p[None]+offsets[:,None,None,:]
    d,j=tree.query(loc,workers=1)
    near=d<=2
    agree=near&ori[j]&(np.abs((tan[j]*t[None]).sum(-1))>=COS)
    thin=agree&(w[j]<=2.)
    a,b=np.floor(loc+.5).astype(int).transpose(3,0,1,2)
    visible=(a>=0)&(a<n)&(b>=0)&(b<n)&mask[b.clip(0,n-1),a.clip(0,n-1)]
    span=np.linalg.norm(np.diff(p,axis=-2),axis=-1).sum(-1)*512/n
    ok=(agree.mean(-1)>=.55)&(visible.mean(-1)>=.8)&(span[None]>=3.)
    return dict(mask=visible.mean(-1),near=near.mean(-1),axis=agree.mean(-1),thin=thin.mean(-1),
                hit=ok,thin_hit=ok&(thin.mean(-1)>=.55),span=span)
def form_link(parent,index,child,child_r,parent_r,explicit=False):
    """Both parent arms are retained at an interior attachment."""
    root=parent[index];end=child[0]
    gap=float(np.linalg.norm(root-end))
    past=parent[:index+1][::-1];fut=parent[index:]
    if arc(past)[-1]<arc(fut)[-1]:past,fut=fut,past
    child_arm=sample(child,length=5.,skip=.13)
    p_arm=sample(past,length=5.,skip=.13)
    f_arm=sample(fut,length=5.,skip=.13)
    gap_x=np.linspace(root,end,13)
    side=arc(fut)[-1]>=1.
    vec=child_arm[-1]-end
    theta=angle(vec,p_arm[-1]-root)
    other=angle(vec,f_arm[-1]-root)
    bend=angle(end-root,vec) if gap>EPS else 0.
    if theta is None:theta=0.
    min_angle=min(theta,other) if other is not None and side else theta
    fail=[]
    ratio=float(child_r/parent_r)
    if gap>RULES['gap_limit_u']:fail.append('gap')
    if arc(child)[-1]<2. or arc(past)[-1]<2.:fail.append('short')
    if side and min_angle<24.:fail.append('parallel')
    if not side and theta<120. and not explicit:fail.append('bend')
    if bend is None or bend>60:fail.append('bend')
    if ratio>2.5 or (not side and ratio<.4):fail.append('ratio')
    return dict(arms=np.stack([child_arm,p_arm,f_arm,gap_x]),root=root,side=bool(side),gap=gap,
          radius=float(child_r),angle_deg=float(min_angle),ratio=ratio,issues=sorted(set(fail)))
def links_eval(links,P,ref,offsets):
    n=len(ref[-1]);N=len(links)
    xyz=np.stack([e['arms'] for e in links])
    val=evaluate(xyz.reshape(-1,13,3),P,ref,offsets)
    shape=(len(offsets),N,4)
    hit=val['hit'].reshape(shape);near=val['near'].reshape(shape)
    cover=val['mask'].reshape(shape);axis=val['axis'].reshape(shape)
    side=np.array([e['side'] for e in links])
    root=uv(P,np.stack([e['root'] for e in links]))
    if ref[4] is None:fork=np.zeros((len(offsets),N),bool)
    else:fork=ref[4].query(root[None]+offsets[:,None])[0]<=3.*n/512.
    shared=hit[:,:,0]&hit[:,:,1]&(~side|(hit[:,:,2]&fork))
    gap_ok=(near[:,:,3]>=.55)&(cover[:,:,3]>=.80)
    valid=shared&gap_ok
    rad=np.array([e['radius'] for e in links])
    dep=xyz[:,0]@P[2,:3]+P[2,3]
    magnification=np.linalg.norm(np.cross(P[0,:3],P[2,:3]))/dep
    thin=(np.median(magnification,axis=-1)*rad*512/n)<=2.
    observed=val['thin_hit'].reshape(shape)[:,:,0]
    quality=np.minimum(axis[:,:,0],axis[:,:,1])*.5+.25*cover[:,:,3]+.25*near[:,:,3]
    return dict(hit=valid,thin_hit=valid&observed,thin=thin,fork=fork,gap=gap_ok,score=quality,
                child=hit[:,:,0],parent=hit[:,:,1],other=hit[:,:,2])
def repeated(hits):
    return (np.sum(hits,axis=0)>=3)&(np.mean(hits,axis=0)>=.50)


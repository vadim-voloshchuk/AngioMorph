"""Sensitivity to a wrong second principal point on held-out synthetic trees."""
import gimm5 as g
from gimm5 import T, np, OUT, tensor
import gimm5_predict as m


@T.no_grad()
def main():
    net=m.load_weights(g.build())
    unfitted=g.build().eval()
    rng=np.random.default_rng(g.SEED+30541)
    offsets=(0.,.75,1.5,3.)
    bag={}
    for k in range(32):
        images,cams,points=g.phantom(g.SEED+10000+k)
        p,q=tensor(points)
        angle=rng.uniform(-np.pi,np.pi)
        step=np.array([np.cos(angle),np.sin(angle)])
        _,rnd=m.descriptor_score(unfitted,images,cams,p,q)
        _,learned=m.descriptor_score(net,images,cams,p,q)
        for r in offsets:
            shifted=cams[1].copy()
            shifted[:2]+=step[:,None]*r*shifted[2]
            d=g.pair_dist(p,q,tensor(g.fundamental(cams[0],shifted))).numpy()
            # The input pixels and their correspondences never change. The FiLM
            # conditioning uses the normalized third row, also unaffected.
            models={'epi_only':-d,'random_epi':rnd-.55*d,
                    'trained_epi':learned-.55*d,'trained':learned}
            for name,score in models.items():
                idx=score.argmax(1)
                err=np.linalg.norm(points[1]-points[1][idx],axis=1)
                bag.setdefault((r,name),[]).append(err)
    result=[]
    reference=g.read(OUT/'synthetic.json')
    for (r,name),v in bag.items():
        err=np.concatenate(v)
        row=dict(offset_px=r,method=name,n=len(err),within3=float(np.mean(err<=3)),
                 median_px=float(np.median(err)),p90_px=float(np.quantile(err,.90)))
        if r==0:assert abs(reference[name]['within3']-row['within3'])<1e-8
        result.append(row)
        print(r,name,round(row['within3'],4),round(row['p90_px'],3))
    g.write(OUT/'perturb.json',result)
    print('peak MiB',g.memory())


if __name__=='__main__':main()

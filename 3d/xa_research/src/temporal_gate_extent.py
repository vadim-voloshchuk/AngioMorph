"""Post-hoc spatial extent on the original input cloud. No target masks."""
import temporal_gate as tg
from scipy.spatial import cKDTree
import numpy as np
from collections import defaultdict
import csv


def main():
    frozen=tg.read(tg.OUT/'freeze.json')
    groups=defaultdict(list)
    for k,h in frozen['outputs'].items():
        if k.startswith(('C%02d_'%3)):continue
        path=tg.OUT/(k+'.npz')
        assert tg.digest(path)==h
        with np.load(tg.SRC/(k+'-train.npz')) as z:xyz=z['xyz']
        with np.load(path) as z:
            for m in z:
                if m=='full':continue
                d=cKDTree(xyz[z[m]]).query(xyz,workers=1)[0]
                groups['random' if m.startswith('random') else m].append([np.mean(d<=2),np.percentile(d,95)])
    with (tg.OUT/'extent.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['method','fraction_within_2u','mean_p95_u'])
        for m,rows in groups.items():wr.writerow([m,*np.mean(rows,0)])


if __name__=='__main__':main()

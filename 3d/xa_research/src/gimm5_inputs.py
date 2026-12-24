"""Prepare only skeleton samples and silhouettes from two source views."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import zipfile,json,hashlib
import numpy as np
import cv2 as cv
from skimage.morphology import skeletonize
cv.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'research/out'
TMP=ROOT/'tmp/gimm5_inputs'
N=128
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    TMP.mkdir(parents=True,exist_ok=True)
    idx=read(SRC/'dualclock/inputs.json')
    earlier=read(SRC/'four/freeze.json')
    lengths=[]
    for k,h in sorted(idx.items()):
        src=SRC/'dualclock'/(k+'-train.npz')
        f=SRC/'four'/k/'fit.json'
        assert sha(src)==h and sha(f)==earlier[k]
        c,pair=k.split('_')
        frames=read(f)['frames']
        assert set(frames)==set(pair)
        out={};images=[];cams=[]
        with zipfile.ZipFile(Path('../work/batch/archives')/(c+'.zip')) as z,np.load(src) as data:
            for j,v in enumerate(pair):
                buf=z.read(f'{c}/{v}/masks/frame_{int(frames[v]):04d}.png')
                mask=cv.imdecode(np.frombuffer(buf,np.uint8),0)>0
                n=len(mask);assert mask.shape==(n,n)
                img=cv.resize(mask.astype('f'),(N,N),interpolation=cv.INTER_AREA)
                images.append(cv.GaussianBlur(img,(0,0),.55))
                ratio=N/176.
                H=np.array([[ratio,0,.5*ratio-.5],[0,ratio,.5*ratio-.5],[0.,0.,1.]])
                cams.append(H@data['P'+str(j)])
                y,x=np.nonzero(skeletonize(mask))
                rad=cv.distanceTransform(mask.astype('u1'),cv.DIST_L2,cv.DIST_MASK_PRECISE)[y,x]
                xy=((np.stack([x,y],1)+.5)*N/n-.5)
                # One deterministic sample in each roughly one-pixel bin.
                idxs=np.unique(np.rint(xy*1.6).astype(int),axis=0,return_index=True)[1]
                if len(idxs)>1350:idxs=np.sort(np.random.default_rng(4332).choice(idxs,1350,replace=False))
                out['points'+str(j)]=np.c_[xy,np.maximum(.55,rad-.3)*N/n][idxs]
                lengths.append(len(idxs))
            out['baseline']=data['xyz']
        np.savez_compressed(TMP/(k+'.npz'),**out,images=images,cams=cams)
    print('input pairs',len(idx),'sample count min/median/max',np.percentile(lengths,[0,50,100]))


if __name__=='__main__':main()

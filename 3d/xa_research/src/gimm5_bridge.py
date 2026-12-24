"""Portable CPU definitions + synthetic GIMM training entry point.

The two local files required are gimm5.py and this bridge. Obtain the upstream
checkout separately. No GIMM files, private dataset, or external weights are
distributed here. The operations and loader are local implementations.
"""
import argparse, ast, copy, hashlib, math, sys
from pathlib import Path
import numpy as np
from numpy.linalg import norm

import os
UPSTREAM=Path(os.environ.get('GIMM_UPSTREAM',str(Path(__file__).resolve().parents[1]/'out/five/vendor/GIMM')))
REVISION="1873aef023bb876096f61be371832a840961fd47"
BLOBS={
  "src/loftr/backbone/__init__.py": "51cb90791b508b8754054c948e64fc79b4087857",
  "src/loftr/backbone/resnet_fpn.py": "3296c162558026fee9752161b64f7c731cd9bf98",
  "src/loftr/loftr.py": "980d4bba2e7aac7688971861506e1cac8366138c",
  "src/loftr/loftr_module/fine_preprocess.py": "9f3b492bb4b97d2e3fd49ec280c05d25fa4bfa3b",
  "src/loftr/loftr_module/linear_attention.py": "9a1b0d743fddafef906e768d92270236170dbc47",
  "src/loftr/loftr_module/quadtree_attention.py": "4e16d961381e13054b9c54028b17b71da0e47330",
  "src/loftr/loftr_module/transformer.py": "5c923d02a3586866daf7318ccbe64f8fcdd2632d",
  "src/loftr/utils/coarse_matching.py": "e337461a7e53690defc1e50e603310f41350050e",
  "src/loftr/utils/epipolar.py": "2d2134cced60b58729c19abe5e0c890cb7ae787f",
  "src/loftr/utils/fine_matching.py": "022cb611e2f73b045f01d9506911f6c99f8fde5c",
  "src/loftr/utils/position_encoding.py": "269c0cb24ac3874a152dc31ce1431e8fe83c9da4"
}
INF=1e9


def definitions():
    """Filter the pinned files down to reviewed network and tensor definitions.

    Dependencies like the CUDA-only extension are replaced in a private module
    namespace. No upstream import, top-level expression or script is executed.
    """
    for path,sha in BLOBS.items():
        data=(UPSTREAM/path).read_bytes()
        if hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=sha:
            raise ValueError("Unexpected upstream blob: "+path)
        tree=ast.parse(data,filename=path)
        selected=[]
        for node in tree.body:
            if not isinstance(node,(ast.ClassDef,ast.FunctionDef)):continue
            for n in ast.walk(node):
                if isinstance(n,ast.Call):
                    if isinstance(n.func,ast.Name) and n.func.id in ('__import__','eval','open','exec','globals','compile','input'):
                        raise RuntimeError('Unexpected call')
                    if isinstance(n.func,ast.Attribute) and n.func.attr in ('load','save','system','popen','read','write','request','urlopen','imread','imwrite'):
                        raise RuntimeError('Unexpected IO')
                if isinstance(n,ast.Import):raise RuntimeError('Unexpected runtime import')
                if isinstance(n,ast.ImportFrom) and n.module!='superglue':raise RuntimeError('Unexpected runtime import')
            selected.append(node)
        yield path,ast.Module(body=selected,type_ignores=[])


def _index(feature,idx):
    # feature [B,4N,H,D] and index [B,N,4K,H] -> [B,N,4K,H,D]
    B,L,H,D=feature.shape
    return feature[torch.arange(B,device=feature.device)[:,None,None,None],idx,
                   torch.arange(H,device=feature.device)[None,None,None,:]]


def score_computation_op(query,key,idx):
    return torch.einsum('bnqhd,bnkhd->bnqkh',query,_index(key,idx))


def value_aggregation_op(weights,value,idx):
    # The upstream quadtree repeats the same gather index on four child queries.
    return torch.einsum('bnqkh,bnkhd->bnqhd',weights,_index(value,idx[:,:,0])).contiguous()


def create_meshgrid(h,w,normalized_coordinates=True,device=None):
    if normalized_coordinates:
        xx=torch.linspace(-1,1,w,device=device)
        yy=torch.linspace(-1,1,h,device=device)
    else:
        xx=torch.arange(w,device=device).float()
        yy=torch.arange(h,device=device).float()
    y,x=torch.meshgrid(yy,xx,indexing='ij')
    return torch.stack([x,y],-1)[None]


class dsnt:
    @staticmethod
    def spatial_expectation2d(a,normalized_coordinates=True):
        grid=create_meshgrid(*a.shape[-2:],normalized_coordinates,a.device)
        return torch.einsum('bnhw,bhwd->bnd',a,grid)


def convert_points_to_homogeneous(a):
    return torch.cat([a,torch.ones_like(a[...,:1])],dim=-1)


def test_ops(device):
    # Independent reference, generic head-by-head index_select.
    B,L,H,D=2,7,3,4
    q=torch.randn(B,L,4,H,D,device=device)
    k=torch.randn(B,4*L,H,D,device=device)
    idx=torch.randint(4*L,(B,L,8,H),device=device)
    scores=score_computation_op(q,k,idx)
    result=value_aggregation_op(scores,k,idx[:,:,None].expand(-1,-1,4,-1,-1))
    for b in range(B):
        for h in range(H):
            g=k[b,:,h].index_select(0,idx[b,:,:,h].flatten()).reshape(L,8,D)
            ref=q[b,:,:,h]@g.transpose(-2,-1)
            torch.testing.assert_close(scores[b,:,:,:,h],ref,rtol=1.e-5,atol=1.e-5)
            torch.testing.assert_close(result[b,:,:,h],ref@g,rtol=1.e-5,atol=1.e-5)
    assert torch.allclose(dsnt.spatial_expectation2d(torch.ones(1,2,5,5,device=device)/25),torch.zeros((1,2,2),device=device),atol=1.e-6)



def synthetic_demo(upstream,out,steps=2):
    """Load the adjacent training script without importing P5 modules."""
    import importlib.util
    global UPSTREAM
    UPSTREAM=Path(upstream).resolve(strict=True)
    spec=importlib.util.spec_from_file_location('gimm5',Path(__file__).with_name('gimm5.py'))
    trainer=importlib.util.module_from_spec(spec)
    previous=sys.modules.get('gimm5_bridge')
    try:
        # Legacy import name is bound only while loading the compact model.
        sys.modules['gimm5_bridge']=sys.modules[__name__]
        spec.loader.exec_module(trainer)
    finally:
        if previous is None:del sys.modules['gimm5_bridge']
        else:sys.modules['gimm5_bridge']=previous
    if steps<1:
        raise ValueError('steps must be positive')
    trainer.OUT=Path(out).resolve()
    for name in ('training.json','trained.npz'):
        if (trainer.OUT/name).exists():
            raise FileExistsError('Choose an empty output directory')
    trainer.train(steps)
    info=trainer.read(trainer.OUT/'training.json')
    if trainer.sha(trainer.OUT/'trained.npz')!=info['sha']:
        raise RuntimeError('Weight checksum mismatch')
    print('Trained on synthetic pairs only:',steps,'matches after:',info['smoke_after'])


def main():
    global UPSTREAM
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2)
    parser.add_argument('--out',type=Path,default=Path('synthetic_demo'))
    parser.add_argument('--verify-source',action='store_true')
    args=parser.parse_args()
    UPSTREAM=args.upstream.resolve(strict=True)
    print('revision',REVISION,'verified files',len(list(definitions())),flush=True)
    if not args.verify_source:
        synthetic_demo(UPSTREAM,args.out,args.steps)


if __name__=='__main__':main()

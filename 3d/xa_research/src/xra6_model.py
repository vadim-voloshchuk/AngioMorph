"""XRA-Diff supervised UNet baseline. See DOI 10.1016/j.asoc.2026.116236.

This local adapter uses the public MONAI API and a restricted tensor loader.
It does not import the authors' training or evaluation code. Inputs are
min-max scaled, dual-backprojection intersections already resized to 60^3.
The neural output is a sigmoid score. It is not a calibrated probability.
"""
from pathlib import Path
import hashlib
import sys
import zipfile

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1] / 'out' / 'six' / 'upstream' / 'xra'
WEIGHT_SHA256 = '3d59092148b48afcc5ec34a83e98e125e1a94aac3fed3e49e442e39810920f77'
WHEEL_SHA256 = '3112e6ce63352f2ebb8a324a5c199b026aa8e61e914b4912cda3e890e6f7e7c5'


def _check(path, size, sha):
    if path.stat().st_size != size:
        raise ValueError('File length mismatch: '+path.name)
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            digest.update(chunk)
    if digest.hexdigest() != sha:
        raise ValueError('File checksum mismatch: '+path.name)


def _dependency(root):
    wheel = root/'monai-1.5.1-py3-none-any.whl'
    _check(wheel, 2674860, WHEEL_SHA256)
    deps = root/'deps'
    # The wheel is pinned to the PyPI digest. Validate the local Python
    # package against it rather than trusting a same-named import.
    with zipfile.ZipFile(wheel) as z:
        pkg = deps/'monai'
        names = {p.relative_to(deps).as_posix() for p in pkg.rglob('*.py')}
        if names != {n for n in z.namelist() if n.startswith('monai/') and n.endswith('.py')}:
            raise ValueError('Unexpected MONAI source file set')
        if any((deps/n).read_bytes() != z.read(n) for n in names):
            raise ValueError('Modified MONAI installation')
    sys.path.insert(0,str(deps))
    try:
        import monai
        if Path(monai.__file__).resolve() != (pkg/'__init__.py').resolve() or monai.__version__ != '1.5.1':
            raise RuntimeError('Conflicting MONAI installation')
        from monai.networks.nets import UNet
    finally:
        sys.path.remove(str(deps))
    return UNet


class _Scorer(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    @torch.inference_mode()
    def forward(self, x):
        if x.ndim != 5 or x.shape[1:] != (1,60,60,60) or x.dtype != torch.float32:
            raise ValueError('Expected float32 [batch,1,60,60,60]')
        logits = self.backbone(F.pad(x, (0,4)*3))
        return torch.sigmoid(logits[..., :60, :60, :60])


def load(device='cpu', root=ROOT):
    """Use one pinned official checkpoint, no opt-in globals or training code."""
    root = Path(root)
    p = root/'unet-both.ckpt'
    _check(p, 925777605, WEIGHT_SHA256)
    if torch.serialization.get_unsafe_globals_in_checkpoint(p):
        raise ValueError('Unexpected checkpoint globals')
    UNet = _dependency(root)
    with torch.device('meta'):
        net = UNet(spatial_dims=3, in_channels=1, out_channels=1,
                   channels=(32,64,128,256,512,1024), strides=(2,)*5,
                   num_res_units=2, norm='BATCH')
    weights = torch.load(p, map_location='cpu', weights_only=True, mmap=True)['state_dict']
    if set(weights) != {'model.'+k for k in net.state_dict()} | {'loss_fn.pos_weight'}:
        raise ValueError('Unexpected checkpoint layout')
    state = {k.removeprefix('model.'):v for k,v in weights.items() if k.startswith('model.')}
    for k,target in net.state_dict().items():
        if target.dtype!=state[k].dtype or target.shape!=state[k].shape:
            raise ValueError('Unexpected tensor type or shape')
    net.load_state_dict(state, strict=True, assign=True)
    return _Scorer(net.requires_grad_(False)).to(device).eval()

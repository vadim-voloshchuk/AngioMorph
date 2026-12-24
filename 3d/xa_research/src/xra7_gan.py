"""Independent inference adapter for the XRA-Diff supervised GAN baseline.

The generator follows the DeepCA family. Only tensors from the jointly trained
left/right checkpoint are used. No training scripts or user pickle globals are
imported. See DOI 10.1016/j.asoc.2026.116236 and Zenodo record 17413997.
"""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]/'out'/'seven'/'upstream'/'xra'
WEIGHT_SHA256 = 'fd2e532316e76bbcb68928b7bed4dec69582239b8cbee8876bddcbd7fa72072b'
BYTES = 1671885179


def _check(p):
    if p.stat().st_size != BYTES:
        raise ValueError('GAN checkpoint length mismatch')
    checksum = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            checksum.update(chunk)
    if checksum.hexdigest() != WEIGHT_SHA256:
        raise ValueError('GAN checkpoint checksum mismatch')
    if torch.serialization.get_unsafe_globals_in_checkpoint(p):
        raise ValueError('Unrecognized checkpoint globals')


class _Pair(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        layers = []
        for width in (src,dst):
            layers.extend((nn.Conv3d(width,dst,3,padding=1),
                           nn.InstanceNorm3d(dst,affine=True), nn.ReLU(inplace=True)))
        self.conv_block = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv_block(x)


class _Encode(nn.Module):
    def __init__(self, src, dst):
        super().__init__()
        self.conv_block = _Pair(src,dst)
        self.pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        skip = self.conv_block(x)
        return skip,self.pool(skip)


class _Decode(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.sample = nn.ConvTranspose3d(width,width,2,stride=2)
        self.conv_block = _Pair(width+width//2, min(256,width//2))

    def forward(self, low, skip):
        return self.conv_block(torch.cat((self.sample(low),skip),dim=1))


class _Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        # The extra padding on the last axis yields 8*8*10 = 640 tokens.
        self.conv_layers = nn.Sequential(nn.Sequential(
            nn.Conv3d(512,512,1,padding=(0,0,1),bias=False),nn.ReLU()))
        self.flattener = nn.Flatten(start_dim=2)

    def forward(self, x):
        return self.conv_layers(x).flatten(2).transpose(1,2)


class _Mix(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(512,1536,bias=False)
        self.multi_attn = nn.MultiheadAttention(512,8,bias=False,batch_first=True)

    def forward(self, x):
        triple = self.qkv(x).chunk(3,dim=-1)
        return self.multi_attn(*triple,need_weights=False)[0]


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre_norm = nn.LayerNorm(512)
        self.self_attn = _Mix()
        self.linear1 = nn.Linear(512,2048)
        self.linear2 = nn.Linear(2048,512)
        self.norm1 = nn.LayerNorm(512)
        self.dropout1 = nn.Identity()
        self.dropout2 = nn.Identity()
        self.drop_path = nn.Identity()
        self.activation = F.gelu

    def forward(self, x):
        y = self.norm1(x+self.self_attn(self.pre_norm(x)))
        return y+self.linear2(F.gelu(self.linear1(y)))


class _Latent(nn.Module):
    def __init__(self):
        super().__init__()
        # These checkpoint parameters are deliberately not consumed in
        # inference. The upstream forward disables pooling and position bias.
        self.attention_pool = nn.Linear(512,1)
        self.positional_emb = nn.Parameter(torch.empty(1,640,512))
        self.seq_pool = True
        self.vol_size = 8
        self.blocks = nn.ModuleList(_Layer() for _ in range(8))
        self.norm = nn.LayerNorm(512)
        self.final_linear = nn.Linear(640,512)

    def forward(self, x):
        for layer in self.blocks:
            x = layer(x)
        # Preserve the published contiguous view rather than permuting axes.
        z = self.norm(x).reshape(-1,512,640)
        return self.final_linear(z).reshape(-1,512,8,8,8)


class _Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = _Tokens()
        self.trans = _Latent()

    def forward(self, x):
        return self.trans(self.tokenizer(x))


class _Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1,self.down2,self.down3 = (_Encode(1,64),_Encode(64,128),_Encode(128,512))
        self.bridge,self.viTrans = _Pair(512,512),_Context()
        self.combine = _Pair(1024,1024)
        self.up2,self.up3,self.up4 = (_Decode(1024),_Decode(256),_Decode(128))
        self.conv_class = nn.Conv3d(64,1,1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        buf = []
        z = F.pad(x,(0,4)*3)
        for encoder in (self.down1,self.down2,self.down3):
            skip,z = encoder(z)
            buf.append(skip)
        z = self.combine(torch.cat((self.bridge(z),self.viTrans(z)),dim=1))
        for decoder in (self.up2,self.up3,self.up4):
            z = decoder(z,buf.pop())
        return self.conv_class(z).sigmoid()[..., :60,:60,:60]


class _Frozen(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.generator = model

    @torch.inference_mode()
    def forward(self, x):
        if x.ndim!=5 or x.shape[1:]!=(1,60,60,60) or x.dtype!=torch.float32:
            raise ValueError('Expected float32 [batch,1,60,60,60]')
        return self.generator(x)


def load(device='cuda', root=ROOT):
    """Return a frozen generator for the 60-cube backprojection of xra6_fit."""
    path = Path(root)/'gan-both.ckpt'
    _check(path)
    weights = torch.load(path,weights_only=True,map_location='cpu',mmap=True)['state_dict']
    if any(not k.startswith(('generator.','discriminator.')) for k in weights):
        raise ValueError('Unexpected parameter group')
    tensors = {k.removeprefix('generator.'):v for k,v in weights.items() if k.startswith('generator.')}
    with torch.device('meta'):
        net = _Generator()
    schema = net.state_dict()
    if schema.keys()!=tensors.keys():
        raise ValueError('Unexpected generator keys')
    for k,target in schema.items():
        t = tensors[k]
        if t.dtype!=target.dtype or t.shape!=target.shape or not t.is_contiguous():
            raise ValueError('Unexpected generator tensor layout')
    net.load_state_dict(tensors,strict=True,assign=True)
    return _Frozen(net.requires_grad_(False)).to(device).eval()

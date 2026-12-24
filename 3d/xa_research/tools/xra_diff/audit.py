"""Static disassembly of one known public checkpoint, without deserialization.
Uses pickletools.genops only. No imports from the payload, no dynamic dispatch,
no pickle.load, torch, third-party packages, model code or execution of globals.
Run after fetch.py or use --preview on the incomplete first part for planning.
"""
from pathlib import Path
from dataclasses import dataclass
import argparse, collections, hashlib, io, json, math, pickletools, struct, zipfile, time

ROOT=Path(__file__).resolve().parent
NAME='diffusion-both.ckpt'
GLOBALS={'collections OrderedDict','torch._utils _rebuild_tensor_v2','torch FloatStorage','torch LongStorage'}
WIDTH={'torch FloatStorage':4,'torch LongStorage':8}
LIMIT=4*2**20

@dataclass(frozen=True)
class Symbol:
    name:str

@dataclass(frozen=True)
class Storage:
    key:str
    dtype:str
    device:str
    size:int

@dataclass(frozen=True)
class Tensor:
    storage:Storage
    shape:tuple
    stride:tuple

def check(ok):
    if not ok: raise ValueError('Unrecognized metadata or unsupported layout')

def static(blob):
    # A finite opcode whitelist for this release. REDUCE remains a label;
    # persistent IDs are inert records, BUILD only discards ancillary metadata.
    st=[]; marks=[]; memo={}; stores={}; gl=set()
    def tail():
        j=marks.pop()
        v=st[j:]
        del st[j:]
        return v
    def pairs(d,kv):
        check(type(d)==dict and len(kv)%2==0)
        for i in range(0,len(kv),2):
            k=kv[i]
            check(type(k) in (str,int) and k not in d)
            d[k]=kv[i+1]
    for num,(op,arg,pos) in enumerate(pickletools.genops(io.BytesIO(blob))):
        k=op.name
        check(num<750000 and len(st)<75000 and len(marks)<100 and len(memo)<150000)
        if k=='PROTO':check(arg==2 and pos==0)
        elif k in ('BINUNICODE','BININT','BININT1','BININT2','BINFLOAT'):
            check(not isinstance(arg,str) or len(arg)<8192)
            st.append(arg)
        elif k in ('BINPUT','LONG_BINPUT'):
            check(arg not in memo and 0<=arg<150000)
            memo[arg]=st[-1]
        elif k in ('BINGET','LONG_BINGET'):st.append(memo[arg])
        elif k=='GLOBAL':
            check(arg in GLOBALS)
            gl.add(arg);st.append(Symbol(arg))
        elif k=='EMPTY_DICT':st.append({})
        elif k=='EMPTY_LIST':st.append([])
        elif k=='EMPTY_TUPLE':st.append(())
        elif k=='MARK':marks.append(len(st))
        elif k=='TUPLE':st.append(tuple(tail()))
        elif k in ('TUPLE1','TUPLE2','TUPLE3'):
            n=int(k[-1]); st[-n:]=[tuple(st[-n:])]
        elif k=='NONE':st.append(None)
        elif k in ('NEWTRUE','NEWFALSE'):st.append(k=='NEWTRUE')
        elif k=='SETITEMS':
            v=tail();pairs(st[-1],v)
        elif k=='SETITEM':
            x=st[-2:];del st[-2:];pairs(st[-1],x)
        elif k=='APPENDS':
            v=tail();check(type(st[-1])==list);st[-1].extend(v)
        elif k=='APPEND':
            v=st.pop();check(type(st[-1])==list);st[-1].append(v)
        elif k=='BINPERSID':
            a=st.pop()
            check(type(a)==tuple and len(a)==5 and a[0]=='storage' and type(a[1])==Symbol and a[1].name in WIDTH)
            check(type(a[2])==str and a[2].isdecimal() and type(a[3])==str and type(a[4])==int and 0<a[4]<2**31)
            r=Storage(a[2],a[1].name,a[3],a[4])
            check(stores.setdefault(r.key,r)==r);st.append(r)
        elif k=='REDUCE':
            a=st.pop();label=st.pop()
            check(type(label)==Symbol and type(a)==tuple)
            if label.name=='collections OrderedDict':
                check(not a);st.append({})
            elif label.name=='torch._utils _rebuild_tensor_v2':
                check(len(a)==6 and type(a[0])==Storage and a[1]==0 and type(a[2])==tuple and type(a[3])==tuple)
                check(len(a[2])==len(a[3])<=6 and all(type(x)==int and 0<x<2**31 for x in a[2]+a[3]))
                check(math.prod(a[2])==a[0].size)
                check(all(s==math.prod(a[2][i+1:]) for i,s in enumerate(a[3]) if a[2][i]!=1))
                st.append(Tensor(a[0],a[2],a[3]))
            else:raise ValueError('Unsupported reducer')
        elif k=='BUILD':
            v=st.pop();check(type(st[-1])==dict and type(v)==dict and set(v)=={'_metadata'})
        elif k=='STOP':
            check(len(st)==1 and type(st[0])==dict and not marks)
            return st[0],stores,sorted(gl),pos+1
        else:raise ValueError('Unknown opcode '+k)
    raise ValueError('Missing STOP')

def audit(blob,preview,archive=None):
    state,stores,symbols,stop=static(blob)
    check(stop==1274695 and hashlib.sha256(blob[:stop]).hexdigest()=='1d5651a7438b1aabc9808c212a7f0d4c303a79a28feb997785b29664f53446e5')
    network=state['state_dict']
    storage_list=collections.Counter()
    groups=collections.Counter();buffer_count=collections.Counter()
    inventory={}
    for name,val in network.items():
        check(type(val)==Tensor and type(name)==str)
        module=name.split('.',1)[0]
        check(module in ('model','bp_encoder','p0_encoder','p1_encoder'))
        role='buffer' if name.endswith(('.running_mean','.running_var','.num_batches_tracked')) else 'parameter'
        if role=='buffer':buffer_count[module]+=val.storage.size
        else:
            check(val.storage.dtype=='torch FloatStorage');groups[module]+=val.storage.size
        storage_list[val.storage.key]+=1
        inventory[name]=dict(shape=val.shape,storage=val.storage.key,kind=role,dtype=val.storage.dtype)
    check(max(storage_list.values())==1)
    if not preview:
        check(stop==len(blob))
        entries=archive.infolist()
        names={e.filename:e for e in entries}
        check(len(names)==len(entries))
        storages={n.removeprefix('archive/data/'):f for n,f in names.items() if n.startswith('archive/data/')}
        check(set(storages)==set(stores))
        for key,f in storages.items():
            t=stores[key]
            check(f.file_size==t.size*WIDTH[t.dtype] and f.compress_type==zipfile.ZIP_STORED)
    param=sum(groups.values())
    exp=state['optimizer_states'][0]['state']
    op_count=sum(v['exp_avg'].storage.size for v in exp.values())
    result=dict(preview=preview,lightning=state['pytorch-lightning_version'],epoch=state['epoch'],step=state['global_step'],
        metadata_bytes=stop,metadata_sha256=hashlib.sha256(blob[:stop]).hexdigest(),globals_seen=symbols,
        tensor_count=len(network),storage_count=len(stores),storage_bytes=sum(v.size*WIDTH[v.dtype] for v in stores.values()),
        devices=sorted(set(v.device for v in stores.values())),parameters=param,by_module=dict(groups),buffers=dict(buffer_count),
        state_bytes=sum(v.storage.size*WIDTH[v.storage.dtype] for v in network.values()),adam_moment_elements=op_count,
        fp16_weight_GiB=param*2/2**30,fp32_weight_GiB=param*4/2**30)
    check(groups==dict(model=811030625,bp_encoder=289920,p0_encoder=141056,p1_encoder=141056))
    check(op_count==groups['model'] and param==811602657 and len(network)==2564 and len(stores)==10155)
    check(len(network)==len(storage_list) and len(exp)==sum(1 for k in network if k.startswith('model.')))
    checks={'model.conv_in.weight':(32,2,3,3),'model.transformer_in.proj_in.weight':(512,32),
            'model.transformer_in.transformer_blocks.0.ff.net.0.proj.weight':(4096,512),
            'model.down_blocks.4.attentions.0.transformer_blocks.0.attn2.to_k.weight':(512,1024),
            'model.mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight':(1024,1024),
            'model.conv_out.weight':(1,32,3,3),'bp_encoder.conv1.weight':(64,1,3,3,3),
            'p0_encoder.conv1.weight':(64,1,3,3),'p1_encoder.conv1.weight':(64,1,3,3)}
    check(all(network[k].shape==shape for k,shape in checks.items()))
    blocks={}
    for key,v in network.items():
        name='.'.join(key.split('.')[:3 if key.startswith(('model.down_blocks.','model.up_blocks.')) else 2])
        g=blocks.setdefault(name,dict(entries=0,elements=0))
        g['entries']+=1
        g['elements']+=v.storage.size
    result.update(blocks=blocks)
    if not preview:
        check(archive.read('archive/byteorder')==b'little')
        result['checkpoint_sha256']=json.loads((ROOT/'verified.json').read_text(encoding='utf8'))['sha256']
        (ROOT/'tensors.json').write_text(json.dumps(inventory,indent=2),encoding='utf8')
        (ROOT/'audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    args=cli.parse_args()
    if args.preview:
        p=ROOT/(NAME+'.part-00')
        if not p.exists():p=ROOT/(p.name+'.partial')
        with p.open('rb') as r:
            h=struct.unpack('<IHHHHHIIIHH',r.read(30))
            check(h[0]==0x04034b50 and h[3]==0 and r.read(h[-2])==b'archive/data.pkl')
            r.read(h[-1]);audit(r.read(LIMIT),True)
    else:
        p=ROOT/NAME
        proof=json.loads((ROOT/'verified.json').read_text(encoding='utf8'))
        check(proof['size']==p.stat().st_size)
        with p.open('rb') as r:check(hashlib.file_digest(r,'sha256').hexdigest()==proof['sha256'])
        with zipfile.ZipFile(p) as z:
            meta=z.getinfo('archive/data.pkl')
            check(0<meta.file_size<LIMIT and meta.compress_type==zipfile.ZIP_STORED)
            audit(z.read(meta),False,z)

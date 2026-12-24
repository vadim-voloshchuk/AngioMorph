"""Repack only the validated inference state, preserving bytes and names.

No pickle execution, CUDA, Torch, author code or additional packages are needed.
The original file remains untouched. Refer to README.md for verification steps.
"""
from pathlib import Path
import zipfile, struct, hashlib, json
from audit import ROOT, NAME, LIMIT, check, static, WIDTH

DTYPE={'torch FloatStorage':'F32','torch LongStorage':'I64'}
TARGET=ROOT/'diffusion-both.fp32.safetensors'
SIZE=3246411668
def sha(f):
    with f.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
def convert():
    proof=json.loads((ROOT/'verified.json').read_text(encoding='utf8'))
    audit=json.loads((ROOT/'audit.json').read_text(encoding='utf8'))
    index=json.loads((ROOT/'tensors.json').read_text(encoding='utf8'))
    check(not audit['preview'] and audit['parameters']==811602657 and audit['state_bytes']==SIZE)
    raw=ROOT/NAME
    check(proof['size']==raw.stat().st_size and proof['sha256']==audit['checkpoint_sha256']==sha(raw))
    inventory={}; header={}; pos=0
    partial=ROOT/(TARGET.name+'.building')
    with zipfile.ZipFile(raw) as z:
        check(z.read('archive/byteorder')==b'little')
        info=z.getinfo('archive/data.pkl')
        check(0<info.file_size<LIMIT and info.compress_type==zipfile.ZIP_STORED)
        meta=z.read(info)
        check(hashlib.sha256(meta).hexdigest()==audit['metadata_sha256']=='1d5651a7438b1aabc9808c212a7f0d4c303a79a28feb997785b29664f53446e5')
        parsed,_,_,stop=static(meta)
        chk=parsed['state_dict']
        check(stop==len(meta) and set(chk)==set(index) and len(index)==2564)
        # Walk the members in physical ZIP order to avoid random disk seeks.
        chk=dict(sorted(chk.items(),key=lambda item:z.getinfo('archive/data/'+item[1].storage.key).header_offset))
        for k,r in chk.items():
            f=index[k]
            check(f['shape']==list(r.shape) and f['dtype']==r.storage.dtype and f['storage']==r.storage.key)
            n=r.storage.size*WIDTH[r.storage.dtype]
            info=z.getinfo('archive/data/'+r.storage.key)
            check(info.compress_type==zipfile.ZIP_STORED and info.file_size==n)
            header[k]=dict(dtype=DTYPE[r.storage.dtype],shape=list(r.shape),data_offsets=[pos,pos+n])
            pos+=n
        check(pos==SIZE)
        header['__metadata__']={'source':'https://zenodo.org/records/17413997','license':'CC-BY-4.0','source_sha256':proof['sha256'],'format':'pt'}
        rawheader=json.dumps(header,separators=(',',':')).encode('utf8')
        rawheader+=b' '*(-len(rawheader)%8)
        prefix=struct.pack('<Q',len(rawheader))+rawheader
        # The ZIP reader verifies the CRC of each selected storage on completion.
        if not TARGET.exists():
            with partial.open('wb') as out:
                out.write(prefix)
                for k,r in chk.items():
                    h=hashlib.sha256()
                    with z.open('archive/data/'+r.storage.key) as inp:
                        for b in iter(lambda:inp.read(8*1024**2),b''):
                            h.update(b);out.write(b)
                    inventory[k]=h.digest()
                    check(out.tell()==len(prefix)+header[k]['data_offsets'][1])
        else:
            for k,r in chk.items():
                with z.open('archive/data/'+r.storage.key) as inp:
                    inventory[k]=hashlib.file_digest(inp,'sha256').digest()
    candidate=TARGET if TARGET.exists() else partial
    check(candidate.stat().st_size==SIZE+len(prefix))
    overall=hashlib.sha256()
    with candidate.open('rb') as inp:
        check(inp.read(len(prefix))==prefix)
        overall.update(prefix)
        for k,digest in inventory.items():
            start,end=header[k]['data_offsets']
            check(inp.tell()==start+len(prefix))
            h=hashlib.sha256()
            remaining=end-start
            while remaining:
                b=inp.read(min(remaining,8*1024**2));check(b)
                remaining-=len(b)
                h.update(b);overall.update(b)
            check(h.digest()==digest)
        check(not inp.read(1))
    if candidate!=TARGET:candidate.rename(TARGET)
    result=dict(source=proof['sha256'],name=TARGET.name,bytes=TARGET.stat().st_size,tensors=len(index),tensor_bytes=SIZE,sha256=overall.hexdigest(),validated='Each tensor compared byte-for-byte via SHA-256 to a CRC-checked ZIP member; metadata matched.')
    (ROOT/'export.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))
if __name__=='__main__':convert()

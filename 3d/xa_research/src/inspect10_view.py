"""Write the interactive page locally. Never include it in public builds."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1]
def main():
    out=R/'out/ten/inspector'
    base=(R/'src/inspect10_view.html').read_text(encoding='utf8')
    data=json.loads((out/'data.json').read_bytes())
    assert len(data)==16 and sum(len(z['views']) for z in data)==47
    assert sum(len(z['nodes']) for z in data)==244
    assert base.count('/*DATA*/')==1
    raw=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    doc=base.replace('/*DATA*/',raw)
    h=R/'investigate10.html'
    h.write_bytes(doc.encode('utf8'))
    (out/'html.sha256').write_text(hashlib.sha256(h.read_bytes()).hexdigest(),encoding='ascii')
    print('local HTML',h.stat().st_size)
if __name__=='__main__':main()

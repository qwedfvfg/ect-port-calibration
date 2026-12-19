from pathlib import Path
import json,hashlib,csv,os,time
from models import *
root=Path(__file__).resolve().parents[1]
data=root/'paper/data';results=root/'results';weights=root/'weights'
def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_json(p,x):
    Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.tolist())+'\n',encoding='utf8')
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csvout(p,rows):
    import gzip
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    with (gzip.open if p.suffix=='.gz' else open)(p,'wt',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def getcases(partition,board='G0',res='5'):
    if partition=='test' and not (root/'run_lock.json').exists():raise RuntimeError('Sealed')
    inputs=load_json(data/'cohort.json')
    objs=[]
    for b in inputs:
        if partition!=b['partition'] or (board=='G2' and not b['g2']) or (res=='4' and not b['fine']):continue
        obj=b['id']
        f=data/f'{board}_{res}_{obj}.npz'
        with np.load(f,allow_pickle=False) as x:d=dict(x)
        d.update(b,board=board,x=d['B']-d['A'],y=d['b']-d['a'])
        assert abs(d['L']+d['x']-d['P']).max()<1e-12 and len(d['ids'])>=2
        objs.append(d)
    return objs
def arr(m):
    return {k:(np.array(v) if isinstance(v,list) else v) for k,v in m.items() if k!='members'} | ({'members':[arr(a) for a in m['members']]} if 'members' in m else {})
def saved(p):return {k:arr(y) for k,y in load_json(p).items()}
def subset(d,indices):
    return {k:(v[indices] if k in ('ids','x','y','B','A','a','b','P','T') or (k=='L' and v.ndim==3) else v) for k,v in d.items()}

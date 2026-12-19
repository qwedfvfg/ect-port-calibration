"""Apply the stored Separate or Joint port model to one object per file."""
import sys,argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'code'))
from setport import pred, orbits
import numpy as np

def model(path):
    with np.load(path,allow_pickle=False) as m:
        common=dict(T=m['T'],basis=orbits,mu=m['mu'],sd=m['sd'])
        joint=m['mean'].shape[0]==6
        def head(w):
            return dict(**common,W=w,joint=joint,shape='none' if w.shape[0]==1 else 'all')
        return dict(main=head(m['mean']),diff=head(m['contrast']),repair=True),joint

def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('input',type=Path)
    arg.add_argument('output',type=Path)
    arg.add_argument('--board', choices=['G0','G2','G3'], required=True)
    arg.add_argument('--weights',type=Path,required=True)
    a=arg.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    m,joint=model(a.weights)
    with np.load(a.input,allow_pickle=False) as z:
        X=z['B']-z['A']
        feat=z['feat']
        if X.ndim!=3 or X.shape[1:]!=(18,18) or len(X)<1 or not np.isfinite(X).all():
            raise ValueError('Expected finite n x 18 x 18 matched signed increments.')
        if feat.shape!=(4,) or not np.isfinite(feat).all() or not (feat>0).all():
            raise ValueError('Expected four positive, unlogged geometric descriptors.')
        Y,tau=pred(dict(x=X,feat=feat,board=a.board),m)
        out=dict(response=Y,shift_pF=tau,board=a.board,model='Joint' if joint else 'Separate')
        if 'L' in z:
            L=z['L']
            if L.ndim==3 and np.allclose(L,L[0],rtol=0,atol=1.e-12):L=L[0]
            if L.shape!=(18,18) or not np.isfinite(L).all():raise ValueError('Expected a constant 18 x 18 air matrix.')
            out['published']=L+Y
        if 'ids' in z:out['ids']=z['ids']
    with a.output.open('xb') as f:np.savez_compressed(f,**out)
    print('Saved',a.output,len(Y),'views, shift (pF)',tau)

if __name__=='__main__':main()

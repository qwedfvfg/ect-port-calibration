"""Small-data baseline for a *fixed* sensor and a pre-fitted port calibrator.

All inputs are matched-air response matrices in the same units. The input base
must already be T0 @ R_hybrid @ T0.T. Never use absolute capacitance here.
Only numpy is required. Run this file to execute synthetic checks.
"""
from dataclasses import dataclass
import numpy as np

EDGE = np.triu_indices(18, 1)

def _check(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (18, 18) or not np.isfinite(x).all():
        raise ValueError("Expected finite N x 18 x 18 matrices")
    scale = np.maximum(np.max(abs(x), axis=(1,2)), np.finfo(float).tiny)
    if np.any(np.max(abs(x-x.transpose(0,2,1)), axis=(1,2)) > 1e-6*scale):
        raise ValueError("Inspect non-reciprocal matrices before fitting")
    return (x+x.transpose(0,2,1))/2

def grid_bases(order):
    """order[board,row,col] is a zero-based port in the same physical frame.
    Confirm both boards' mirroring and actual sensor symmetries before use.
    """
    order = np.asarray(order)
    if (order.shape!=(2,3,3) or order.dtype.kind not in 'iu' or
        not np.array_equal(np.sort(order.ravel()), np.arange(18))):
        raise ValueError("Need a confirmed 2 x 3 x 3 map of ports 0..17")
    b = np.zeros((5,18,18))
    for side,i,j in np.ndindex(order.shape):
        k = order[side,i,j]
        b[int(i==1)+int(j==1),k,k] = 1.
        b[4,k,order[1-side,i,j]] = 1.
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1)):
            if 0<=i+di<3 and 0<=j+dj<3:
                b[3,k,order[side,i+di,j+dj]] = 1.
    return b / np.linalg.norm(b, ord=2, axis=(1,2))[:,None,None]

def _pool_features(features, objects):
    label = np.asarray(objects).astype(str)
    x = np.asarray(features,dtype=float)
    if label.ndim!=1 or x.ndim!=2 or len(x)!=len(label) or not np.isfinite(x).all():
        raise ValueError("Features must be finite N x F and labels length N")
    groups = [np.flatnonzero(label==a) for a in np.unique(label)]
    for ix in groups:
        if not np.allclose(x[ix], x[ix[0]],rtol=1e-9,atol=1e-12):
            raise ValueError("Descriptor must be fixed across poses of an object")
    return x,groups

@dataclass
class Calibrator:
    mean: np.ndarray
    scale: np.ndarray
    bases: np.ndarray
    weights: np.ndarray
    cap: float

    def operators(self,features):
        x = np.asarray(features,dtype=float)
        if x.ndim!=2 or x.shape[1:]!=self.mean.shape or not np.isfinite(x).all():
            raise ValueError("Invalid feature shape or values")
        z = np.column_stack([np.ones(len(x)), np.clip((x-self.mean)/self.scale,-3,3)])
        d = np.einsum('nk,kij->nij', z@self.weights, self.bases)
        d /= np.maximum(1.,np.linalg.norm(d,ord=2,axis=(1,2))/self.cap)[:,None,None]
        return np.eye(18)+d

    def predict(self,base,features):
        r = _check(base)
        h = self.operators(features)
        if len(r)!=len(h):
            raise ValueError("Matrix/feature length mismatch")
        return h @ r @ h.transpose(0,2,1)

def fit(base, ref, features, objects, bases, *, ridge=0.1, cap=0.05, diff_weight=0.25):
    """Fit on TRAIN objects only. Group splitting is caller's responsibility.
    Fit a first-order Taylor model by ridge; inference uses full congruence.
    The centered pose term uses a response-energy denominator to avoid
    dividing by tiny reference differences. It is a training loss, not a metric.
    """
    r,y = _check(base), _check(ref)
    x,groups = _pool_features(features,objects)
    b = np.asarray(bases,dtype=float)
    if b.ndim!=3 or b.shape[1:]!=(18,18) or not len(b) or not np.isfinite(b).all():
        raise ValueError("Invalid bases")
    if (r.shape!=y.shape or len(x)!=len(r) or not groups or not (0<cap<1)
        or ridge<=0 or diff_weight<0 or not np.isfinite([ridge,cap,diff_weight]).all()):
        raise ValueError("Check lengths and hyperparameters")
    reps = x[[ix[0] for ix in groups]]
    mean,scale = reps.mean(0),reps.std(0)
    scale = np.where(scale>1e-12,scale,1.)
    z = np.column_stack([np.ones(len(x)),np.clip((x-mean)/scale,-3,3)])
    p = z.shape[1]*len(b)
    gram = ridge*np.eye(p)
    rhs = np.zeros(p)
    i,j=EDGE
    for ix in groups:
        br = b[None] @ r[ix,None]
        jac = (br+br.transpose(0,1,3,2))[:,:,i,j]
        a = np.einsum('f,nkc->ncfk',z[ix[0]],jac).reshape(len(ix),153,p)
        err = (y[ix]-r[ix])[:,i,j]
        energy = np.sum(y[ix][:,i,j]**2)
        if energy<=0:
            raise ValueError("Zero reference energy. Audit this object.")
        for aa,ee,w in [(a,err,1.),(a-a.mean(0),err-err.mean(0),diff_weight)]:
            aa = aa.reshape(-1,p)
            gram += (w/(energy*len(groups))) * (aa.T @ aa)
            rhs += (w/(energy*len(groups))) * (aa.T @ ee.ravel())
    weights = np.linalg.solve(gram,rhs).reshape(z.shape[1],len(b))
    return Calibrator(mean,scale,b,weights,cap)

def _test():
    rng = np.random.default_rng(2026)
    grid = np.arange(18).reshape(2,3,3)  # synthetic convention only
    b = grid_bases(grid)
    ids = np.repeat(np.arange(18),4)
    x = np.repeat(rng.uniform(-1,1,(18,2)),4,axis=0)
    v = rng.normal(size=(len(ids),18,10))
    base = v @ v.transpose(0,2,1)
    h = np.eye(18)+0.015*x[:,0,None,None]*b[3]-0.009*x[:,1,None,None]*b[4]
    ref = h @ base @ h.transpose(0,2,1)
    train,test = ids<12, ids>=12
    assert not set(ids[train]) & set(ids[test])
    m=fit(base[train],ref[train],x[train],ids[train],b,ridge=0.001)
    pred=m.predict(base[test],x[test])
    assert np.linalg.norm(pred-ref[test]) < np.linalg.norm(base[test]-ref[test])
    assert np.linalg.eigvalsh(pred).min()>-1e-10
    assert np.allclose(pred,pred.transpose(0,2,1))
    op=m.operators(x[test])
    assert np.allclose(op[0],op[3])
    assert np.linalg.norm(op-np.eye(18),ord=2,axis=(1,2)).max()<=m.cap+1e-12
    assert np.allclose(pred[0]-pred[1],op[0]@(base[test][0]-base[test][1])@op[0].T)
    perm=grid.transpose(0,2,1).ravel()
    assert np.allclose(pred[:,perm][:,:,perm],m.predict(base[test][:,perm][:,:,perm],x[test]))
    fixed=fit(base,base,np.empty((len(ids),0)),ids,b)
    assert np.allclose(fixed.predict(base,np.empty((len(ids),0))),base)
    print("PASS: synthetic checks only. No ECT accuracy estimate.")
if __name__=="__main__":
    _test()

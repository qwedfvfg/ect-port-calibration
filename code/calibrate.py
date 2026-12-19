"""Port calibration of paired Maxwell increments. Units must agree."""
import numpy as np
def group():
    a=np.arange(18).reshape(2,3,3)
    return np.stack([np.rot90(a[::b,::s,:],k,(1,2)).ravel()
                     for b in (1,-1) for s in (1,-1) for k in range(4)])
G=group()
def sym(a):
    return (a+a.swapaxes(-1,-2))*.5
def pool(a):
    return np.mean(a[G[:,:,None],G[:,None,:]],axis=0)
def power(a,p):
    w,u=np.linalg.eigh(sym(a))
    if w.min()<=0: raise ValueError("Nonpositive calibration spectrum")
    return (u*w**p)@u.T
def fit(x,y,mode='group'):
    h,f=(sym(z.mean(axis=0)) for z in (x,y))
    if mode!='free': h,f=map(pool,(h,f))
    if mode=='trace': return np.eye(18)*np.sqrt(np.trace(f)/np.trace(h))
    if mode=='diag': return np.diag(np.sqrt(f.diagonal()/h.diagonal()))
    if mode not in ('group','free'): raise ValueError(mode)
    s=power(h,.5)
    v=power(h,-.5)
    return sym(v@power(s@f@s,.5)@v)
def apply(x,t):
    return t@x@t.T
def publish(a,b,air,t=None):
    r=b-a
    return air+(apply(r,t) if t is not None else r)

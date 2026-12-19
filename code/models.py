"""Object-shared calibration of matched, signed Maxwell increments."""
import os
for k in ('OMP','MKL','OPENBLAS'):os.environ[k+'_NUM_THREADS']='1'
import numpy as np
from calibrate import sym,fit,apply,G
from residual_calibration import grid_bases
I=np.eye(18);u,v=np.triu_indices(18,1)
grid=grid_bases(np.arange(18).reshape((2,3,3)))
def complete():
    used=set();out=[]
    for i,j in zip(*np.triu_indices(18)):
        if (i,j) in used:continue
        a=np.zeros_like(I)
        for p in G:
            a[p[i],p[j]]=a[p[j],p[i]]=1
            used.update([(p[i],p[j]),(p[j],p[i])])
        out.append(a/np.linalg.norm(a,2))
    return np.stack(out)
orbits=complete()
shuf=np.random.default_rng(42).permutation(18)
scrambled=grid[:,shuf][:,:,shuf]
for p in G:
    for basis in (grid,orbits):
        assert np.allclose(basis[:,p][:,:,p],basis)
def tfit(train,kind):
    x,y=[np.stack([d[k].mean(0) for d in train]) for k in ('x','y')]
    if kind in ('group','free','diag'):return fit(x,y,kind)
    if kind=='port':return np.diag(np.sqrt(y.mean(0).diagonal()/x.mean(0).diagonal()))
    if kind=='scalar':
        a,b=0.,0.
        for d in train:
            z,t=[d[k][:,u,v] for k in ('x','y')]
            a+=np.sum(z*t)/np.sum(t*t);b+=np.sum(z*z)/np.sum(t*t)
        return I*np.sqrt(a/b)
    raise KeyError(kind)
def features(ds):
    x=np.stack([d['feat'] for d in ds])
    assert np.all(x>0) and np.isfinite(x).all()
    return np.log(x)
def scaled(z,model):return np.clip((z-model['mu'])/model['sd'],-3,3)
def bound(coef,basis):
    a=np.einsum('...k,kij->...ij',coef,basis)
    r=np.linalg.norm(a,ord=2,axis=(-2,-1))
    return I+a/np.maximum(1,r/.05)[...,None,None]
def operators(m,ds):
    if 'members' in m:return np.mean([operators(t,ds) for t in m['members']],axis=0)
    if 'W' not in m:return np.broadcast_to(m['T'],(len(ds),18,18))
    if m['kind']=='constant':a=np.tile(m['W'],(len(ds),1))
    else:
        z=scaled(features(ds),m)
        if m['kind']=='mlp':
            h=np.tanh(z@m['U']+m['c'])
            a=.02*np.tanh(h@m['W']+m['b'])
        else:a=np.column_stack((np.ones(len(ds)),z))@m['W']
    return bound(a,m['basis'])@m['T']
def score(m,ds):
    return np.array([np.linalg.norm((apply(d['x'],op)-d['y'])[:,u,v])/np.linalg.norm(d['y'][:,u,v]) for op,d in zip(operators(m,ds),ds)])
def moments(ds,ts,basis,dw=.25):
    """Per-object Gram and projected residual for first-order increment model."""
    mat=[];rhs=[]
    for d,t in zip(ds,ts):
        x=apply(sym(d['x']),t);y=sym(d['y'])
        a=basis[:,None]@x
        j=(a+a.swapaxes(-1,-2))[:,:,u,v].transpose(1,2,0)
        e=(y-x)[:,u,v]
        energy=np.sum(y[:,u,v]**2);assert energy>0
        j=np.concatenate((j,np.sqrt(dw)*(j-j.mean(0)))).reshape(-1,len(basis))
        e=np.concatenate((e,np.sqrt(dw)*(e-e.mean(0)))).ravel()
        mat.append(j.T@j/energy);rhs.append(j.T@e/energy)
    return np.array(mat),np.array(rhs)
def initialize(ds,T,basis,kind):
    z=features(ds)
    m=dict(kind=kind,T=T,basis=basis,mu=z.mean(0),sd=np.where(z.std(0)<1e-12,1.,z.std(0)))
    return m,scaled(z,m)
def ridge(ds,T,lam=.1,kind='linear',basis=grid,dw=.25,shuffle=None,prior=None):
    m,z=initialize(ds,T,basis,kind)
    if shuffle is not None:z=z[np.random.default_rng(shuffle).permutation(len(ds))]
    if kind=='constant':z=z[:,:0]
    z=np.column_stack((np.ones(len(ds)),z))
    ts=operators(prior,ds) if prior is not None else [T]*len(ds)
    q,r=moments(ds,ts,basis,dw)
    p=len(basis)*z.shape[1]
    gram=np.einsum('ni,nj,nkl->ikjl',z,z,q).reshape(p,p)/len(ds)
    rhs=(z.T@r).ravel()/len(ds)
    m.update(W=np.linalg.solve(gram+lam*np.eye(p),rhs).reshape(z.shape[1],-1),lam=lam,dw=dw)
    return m
def train_nn(ds,val,T,seed):
    """Full batch Adam on normalized linearized loss, exact validation metric."""
    m,z=initialize(ds,T,grid,'mlp')
    q,r=moments(ds,[T]*len(ds),grid)
    gen=np.random.default_rng(seed)
    m.update(U=gen.normal(size=(4,8))*.38,c=np.zeros(8),W=gen.normal(size=(8,5))*.12,b=np.zeros(5),seed=seed)
    names=['U','c','W','b'];vel={n:0. for n in names};sq=vel.copy()
    best=np.inf;history=[]
    for it in range(1,801):
        h=np.tanh(z@m['U']+m['c']);w=np.tanh(h@m['W']+m['b'])
        a=.02*w
        d=.04*(np.einsum('nij,nj->ni',q,a)-r)*(1-w**2)/len(ds)
        f=(d@m['W'].T)*(1-h*h)
        for n,g in zip(names,[z.T@f,f.sum(0),h.T@d,d.sum(0)]):
            if n in ['U','W']:g=g+2e-6*m[n]
            vel[n]=.9*vel[n]+.1*g;sq[n]=.999*sq[n]+.001*g*g
            m[n]=m[n]-.015*(vel[n]/(1-.9**it))/(np.sqrt(sq[n]/(1-.999**it))+1e-8)
        err=score(m,val).mean()
        history.append((seed,it,err))
        if err<best:
            best=err;answer=dict(m,epoch=it)
        if it-answer['epoch']>=60:break
    return answer,history
def policy(pool,anchor,T,kind):
    """No target use. Estimate local information using the low-fidelity energy."""
    z=features(pool+[anchor]);z=(z-z.mean(0))/np.maximum(z.std(0),1e-10)
    todo=list(range(len(pool)));chosen=[len(pool)]
    if kind=='design':
        ds=[dict(x=d['x'],y=apply(d['x'],T)) for d in pool+[anchor]]
        q,_=moments(ds,[T]*len(ds),grid)
        z=np.column_stack((np.ones(len(z)),z))
        q=[np.kron(np.outer(t,t),j) for t,j in zip(z,q)]
        info=.1*np.eye(25)+q[-1]
    while todo:
        if kind=='design':
            k=max(todo,key=lambda i:np.linalg.slogdet(info+q[i])[1])
            info+=q[k]
        else:k=max(todo,key=lambda i:min(np.linalg.norm(z[i]-z[j]) for j in chosen))
        todo.remove(k);chosen.append(k)
    return chosen[1:]

def partial(ds,T,intercept_ridge,slope_ridge,zero=False):
    """Secondary analysis. A common group-orbit transform and a shrunken geometric departure."""
    m,z=initialize(ds,T,orbits,'linear')
    ts=[T]*len(ds)
    q,r=moments(ds,ts,orbits)
    z=np.column_stack((np.ones(len(ds)),z))
    gram=np.einsum('ni,nj,nkl->ikjl',z,z,q).reshape(110,110)/len(ds)
    rhs=(z.T@r).ravel()/len(ds)
    penalties=np.repeat([intercept_ridge]+4*[slope_ridge],22)
    w=np.linalg.solve(gram+np.diag(penalties),rhs).reshape(5,22)
    if zero:w[1:]=0
    m.update(W=w,intercept_ridge=intercept_ridge,lam=slope_ridge,dw=.25)
    return m

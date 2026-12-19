"""Mean and centered port regression for fixed, unlabeled sets of views.
Outside training no reference arrays or identifiers are used by the predictor.
"""
from common import *
GAP={'G0':0.,'G2':1.,'G3':.5}
def observed(d):
    return {k:d[k] for k in ('x','feat','board','T')}
def center(x):return x-x.mean(0,keepdims=True)
def norm(x):return np.linalg.norm(x)
def covariates(ds,fit):
    z=scaled(features(ds),fit)
    if fit['shape']=='none':z=z[:,:0]
    elif fit['shape']=='volume':z=z[:,:1]
    a=np.column_stack((np.ones(len(ds)),z))
    if fit['joint']:a=np.column_stack((a,[GAP[d['board']] for d in ds]))
    return a
def portion(d,T,basis,mode):
    x=apply(sym(d['x']),T);y=sym(d['y'])
    a=basis[:,None]@x
    j=(a+a.swapaxes(-1,-2))[:,:,u,v].transpose(1,2,0)
    t=y[:,u,v];r=t-x[:,u,v];e=(t*t).sum()
    ed=max((center(t)**2).sum(),.01*e)
    def parts(a):
        if mode=='mean':return np.broadcast_to(a.mean(0),a.shape)/np.sqrt(e)
        if mode=='diff':return center(a)/np.sqrt(ed)
        if mode=='balanced':return np.concatenate((a/np.sqrt(e),center(a)/np.sqrt(ed)))
        if mode=='old':return np.concatenate((a,.5*center(a)))/np.sqrt(e)
        if mode=='resp':return a/np.sqrt(e)
        raise KeyError(mode)
    p,q=parts(j).reshape(-1,len(basis)),parts(r).ravel()
    return p.T@p,p.T@q
def head(ds,T,mode,shape='all',basis=orbits,lam=.001,slope=1.,delta=.01):
    # Source-only feature scales, equal mean loss per task in the joint problem.
    source=[d for d in ds if d['board']=='G0']
    m,_=initialize(source,T,basis,'set')
    joint=len(source)!=len(ds)
    m.update(mode=mode,shape=shape,joint=joint,lam=lam,slope=slope,delta=delta)
    z=covariates(ds,m)
    a=np.array([1/len(source) if d['board']=='G0' else 1/(len(ds)-len(source)) for d in ds])
    q,r=map(np.stack,zip(*(portion(d,T,basis,mode) for d in ds)))
    p=z.shape[1]*len(basis)
    gram=np.einsum('n,ni,nj,nkl->ikjl',a,z,z,q,optimize=True).reshape(p,p)
    rhs=(z.T@(a[:,None]*r)).ravel()
    penalties=[lam]+[slope]*(z.shape[1]-1-int(joint))+([delta] if joint else [])
    m['W']=np.linalg.solve(gram+np.diag(np.repeat(penalties,len(basis))),rhs).reshape(len(penalties),-1)
    return m
def fitset(ds,T,shape='all',diffshape='none',reg=.01,dreg=.1,mode='mean',basis=orbits):
    main=head(ds,T,mode,shape,basis,delta=reg)
    diff=head(ds,T,'diff',diffshape,basis,lam=.01,delta=dreg) if mode=='mean' else None
    return dict(kind='two' if diff else 'one',main=main,diff=diff,repair=True)
def port(d,m):
    return bound((covariates([d],m)@m['W'])[0],m['basis'])@m['T']
def pred(d,m):
    x=d['x']
    if m.get('kind') in ('ridgeDirect','ridgeResidual'):
        f=wideinput(d)
        if m.get('gap'):f=np.column_stack((f,np.full(len(f),GAP[d['board']])))
        t=((f-m['mean'])/m['std'])@m['W']+m['bias']
        y=np.zeros_like(x);i,j=np.triu_indices(18)
        y[:,i,j]=t;y[:,j,i]=t
        return y+(sym(x) if m['kind']=='ridgeResidual' else 0.),0.
    h=port(d,m['main'])
    if m['diff'] is None:return apply(sym(x),h),0.
    k=port(d,m['diff']);mu=sym(x).mean(0)
    z=sym(apply(mu,h)+apply(sym(x)-mu,k))
    shift=max(0.,-np.linalg.eigvalsh(z).min()) if m['repair'] else 0.
    return z+shift*I,shift
def wideinput(d):
    # Both direct and residual controls see all signed Hybrid entries and rotations.
    i,j=np.triu_indices(18);x=d['x']
    return np.column_stack((np.tile(np.log(d['feat']),(len(x),1)),d['T'][:,:3,:3].reshape(-1,9),sym(x)[:,i,j]))
def unrestricted(ds,residual,lam):
    i,j=np.triu_indices(18)
    a=np.vstack([wideinput(d) for d in ds]);b=np.vstack([sym(d['y']-(d['x'] if residual else 0))[:,i,j] for d in ds])
    mu=a.mean(0);sd=np.where(a.std(0)<1e-14,1.,a.std(0))
    z=(a-mu)/sd;bias=b.mean(0)
    w=z.T@np.linalg.solve(z@z.T+len(z)*lam*np.eye(len(z)),b-bias)
    return dict(kind='ridgeResidual' if residual else 'ridgeDirect',mean=mu,std=sd,bias=bias,W=w,lam=lam)
def quick(d,o):
    y=d['y'][:,u,v];e=o[:,u,v]-y
    return [norm(e)/norm(y),norm(center(e))/norm(center(y))]
def outcome(ds,m):
    return np.mean([quick(d,pred(observed(d),m)[0]) for d in ds],axis=0)
def development():
    anchor=getcases('anchor')[0];train=getcases('train');val=getcases('val');target=getcases('train','G2')
    T=tfit([anchor],'group');ds=[anchor]+train;log=[]
    for name,kw in [('flat',{'shape':'none'}),('full',{}),('geomD',{'diffshape':'all'}),('vol',{'shape':'volume'}),('old',{'mode':'old'}),('balanced',{'mode':'balanced'}),('local',{'basis':grid})]:
        e=outcome(val,fitset(ds,T,**kw))
        print('source',name,100*e)
        log.append(dict(set='val',name=name,reg='',dreg='',response=e[0],pair=e[1]))
        for r in [.001,.01,.1,1.]:
            l=[]
            for d in target:
                sel=[b for b in ds+target if b['id']!=d['id']]
                m=fitset(sel,T,reg=r,dreg=r,**kw)
                l.append(outcome([d],m))
            e=np.mean(l,0)
            print('G2',name,r,100*e)
            log.append(dict(set='G2_LOO',name=name,reg=r,dreg=r,response=e[0],pair=e[1]))
    csvout(results/'development.csv',log)
if __name__=='__main__':development()

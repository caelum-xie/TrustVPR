"""Extract matched top-one proposals for all paired replays."""
from .exp31_model import (CACHE,OUT,PREV,SRC,calibrate,features,json,joblib,np,
                          threadpool_limits,hashlib)
from .exp30 import INPUT,SOURCE,e,W,prev,pd,REPS,ThreadPoolExecutor


def proposals(ix,base,u,d,table,w):
    rows,n=ix.shape
    size=(n+w-1)//w
    def pad(x,val):
        return np.pad(x,((0,0),(0,size*w-n)),constant_values=val).reshape(rows,size,w)
    def select(x):
        z=pad(x,np.inf)
        pos=z.argsort(axis=-1,kind="stable")[:,:,:6]
        good=np.isfinite(np.take_along_axis(z,pos,axis=2))
        return np.minimum(pos+np.arange(size)[None,:,None]*w,n-1),good
    a,ga=select(np.where(base,np.inf,-u[ix]))
    b,gb=select(np.where(base,d[ix],np.inf))
    row=np.arange(rows)[:,None,None]
    l,r=ix[row,a],ix[row,b]
    pair=l[:,:,:,None]*n+r[:,:,None,:]
    tab=table.reshape(-1,4)
    ok=ga[:,:,:,None]&gb[:,:,None,:]&(tab[pair,2]>=0)
    rr,win=np.nonzero(ok.any(axis=(2,3)))
    ids=pair[rr,win]
    scores=np.where(ok[rr,win,:,:,None],tab[ids,:2],-np.inf)
    for h in range(2):
        j=scores[:,:,:,h].reshape(len(rr),a.shape[-1]**2).argmax(1)
        yield rr,win,a[rr,win,j//a.shape[-1]],b[rr,win,j%a.shape[-1]]


def run(scene):
    family=e.FAMILY.get(scene,"NL")
    cfg=json.loads((OUT/"frozen.json").read_text())["models"][family]
    assert scene not in cfg["sources"]
    path=SRC/f"{family}_tree_F0.joblib"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((SRC/"frozen.json").read_text())["models"][family]["models"]["tree_F0"]
    model=joblib.load(path)
    c=np.load(INPUT/f"control_{scene}.npz")
    old=np.load(PREV/f"{scene}.npz")["data"]
    tables=np.load(SOURCE/f"{scene}.npz")
    x,ix=c["x"],c["ix"].astype(int)
    n=len(x)
    original=pd.read_csv(PREV/f"{scene}.csv")
    out={}
    for bi,b in enumerate(e.B):
        table=tables[str(b)]
        base=c[f"base{b}"]
        for wi,w in enumerate(W):
            for h,(rr,win,a,d) in enumerate(proposals(ix,base,c[f"u{b}"][:,0],c[f"d{b}"][:,0],table,w)):
                i,j=ix[rr,a],ix[rr,d]
                np.testing.assert_array_equal(np.bincount(rr,minlength=REPS+1),old[wi,bi,h*4,4])
                ref=original[(original.budget==b)&(original.window==w)&(original.k==h*4)]
                np.testing.assert_array_equal(np.column_stack((a,d))[rr==0],ref[["add","drop"]].values)
                ids,inv=np.unique(i*n+j,return_inverse=True)
                raw=model.predict_proba(features(x[ids//n],x[ids%n],b))
                np.testing.assert_allclose(raw[:,2]-raw[:,0],table[ids//n,ids%n,0],atol=1e-10)
                out[f"{wi}_{bi}_{h}"]=np.column_stack((rr,win,a,d,table[i,j,h],raw[inv]))
    np.savez_compressed(CACHE/f"{scene}.npz",**out)
    print(scene,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,prev.SCENES))

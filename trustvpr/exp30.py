"""Fixed one-proposal experiment using EXP-29 scores and EXP-28 paired routes."""
from .exp29 import (INPUT,CACHE as SOURCE,OUT as OLD,Path,np,pd,e,W,prev,REPS,
                    tempfile,subprocess,ThreadPoolExecutor,threadpool_limits)
CACHE=SOURCE.parent/"exp30"
OUT=OLD.parent/"exp30"
DLL=CACHE/"dotnet/bin/Stop/release/Stop.dll"
METHODS=[a+"_"+b for a in ("tree","rank") for b in ("now","dynamic","cost","stop")]
LOG="k lo hi limit used add drop score cutoff take gain saved".split()


def solve(early,full,u,d,scores,ix,base,b,w):
    rows,n=base.shape
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        src,dst,log=[Path(tmp)/s for s in ("in","out","log")]
        with src.open("wb") as f:
            for val,typ in [([n,rows,b,w],"i4"),(early,"i4"),(full,"i4"),(u,"f8"),(d,"f8"),
                            (scores,"f8"),(ix,"i4"),(base,"u1")]:
                np.asarray(val,dtype=typ).tofile(f)
        subprocess.run(["dotnet",str(DLL),str(src),str(dst),str(log)],check=True)
        return np.fromfile(dst,dtype="i4").reshape(rows,8,11),pd.read_csv(log,names=LOG)


def run(scene):
    c=np.load(INPUT/f"control_{scene}.npz")
    tables=np.load(SOURCE/f"{scene}.npz")
    a,f,ix=c["a"],c["f"],c["ix"].astype(int)
    n=len(a)
    assert np.array_equal(ix[0],np.arange(n))
    g=(f==0).astype(int)-(a==0)
    data=np.empty((3,9,8,16,REPS+1))
    logs=[]
    for j,b in enumerate(e.B):
        table=tables[str(b)]
        base=c[f"base{b}"]
        assert np.all(base.sum(1)==n*b//100)
        loss=np.where(base,f[ix],a[ix])
        for l,w in enumerate(W):
            z,log=solve(a,f,c[f"u{b}"][:,0],c[f"d{b}"][:,0],table,ix,base,b,w)
            log=log.assign(scene=scene,budget=b,window=w,method=log.k.map(dict(enumerate(METHODS))))
            logs.append(log)
            assert np.all(z[:,:,0]<=n//100) and np.all(z[:,:,9]>=z[:,:,10])
            assert np.all(z[:,:,0]+z[:,:,7]+z[:,:,8]==z[:,:,5])
            assert np.all(z[:,::4,4]==z[:,0:1,4])
            assert np.all(z[:,:,4]==z[:,0:1,4])
            assert (z[:,:,9]<=((np.where(c[f"oracle{b}_{w}"],f[ix],a[ix])==0).sum(1)-(loss==0).sum(1))[:,None]).all()
            for k in range(8):
                v=z[:,k]
                assert np.array_equal(v[:,[5,9,10]],z[:,4*(k//4)][:,[5,9,10]])
                take=base[0].copy()
                for row in log[(log.k==k)&(log["take"]==1)].itertuples():
                    i,t=row.add,row.drop
                    assert i//w==t//w and not take[i] and take[t] and row.used<row.limit
                    take[i],take[t]=True,False
                diff=take.astype(int)-base[0]
                assert (diff.sum(),(diff>0).sum(),diff@g,diff@(a-f))==(0,*v[0,:3]),(scene,b,w,k,v[0],diff.sum(),(diff>0).sum(),diff@g,diff@(a-f),log.head())
                dest=data[l,j,k]
                dest[:11]=v.T
                dest[11:]=[(loss==0).sum(1),loss.sum(1),np.full(len(ix),n//100),
                           v[:,0]==n//100,v[:,6]/n]
    pd.concat(logs).to_csv(CACHE/f"{scene}.csv",index=False)
    np.savez_compressed(CACHE/f"{scene}.npz",n=n,data=data)
    print(scene,"OK",flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,prev.SCENES))

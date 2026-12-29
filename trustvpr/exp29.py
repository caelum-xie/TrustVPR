"""Run exact nested ceilings and matched paired replays. No changes to old caches."""
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from .exp29_model import CACHE,OUT,SRC,Path,np,p,e,METHODS,threadpool_limits
from .exp28_extract import CACHE as INPUT
from .exp28_eval import W,prev

DLL=CACHE/"dotnet/bin/Exchange/release/Exchange.dll"
REPS=1000
FIELDS=("candidates","good","high","worse","passed","good_pass","high_pass","worse_pass",
        "proposals","swaps","wins","safe_wins","high_exec","delta","saved","cg","filter","ranked")
DIM=len(FIELDS)+6


def solve(early,full,u,d,scores,ix,base,b,w):
    rows,n=base.shape
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        path=Path(tmp)
        src,dst=path/"in",path/"out"
        with src.open("wb") as f:
            for val,typ in [([n,rows,b,w],"i4"),(early,"i4"),(full,"i4"),(u,"f8"),(d,"f8"),
                            (scores,"f8"),(ix,"i4"),(base,"u1")]:
                np.asarray(val,dtype=typ).tofile(f)
        subprocess.run(["dotnet",str(DLL),str(src),str(dst)],check=True)
        return np.fromfile(dst,dtype="i4").reshape(rows,len(METHODS),DIM)


def run(scene):
    c=np.load(INPUT/f"control_{scene}.npz")
    tables=np.load(CACHE/f"{scene}.npz")
    old=np.load(SRC/f"calls_{scene}.npz")
    a,f,ix=c["a"],c["f"],c["ix"].astype(int)
    n=len(a)
    g=(f==0).astype(int)-(a==0)
    data=np.empty((3,9,len(METHODS),len(FIELDS)+3,REPS+1))
    actions=[]
    for j,b in enumerate(e.B):
        table=tables[str(b)]
        base=c[f"base{b}"]
        assert np.all(base.sum(1)==n*b//100)
        loss=np.where(base,f[ix],a[ix])
        hits=(loss==0).sum(1)
        risk=loss.sum(1)
        for l,w in enumerate(W):
            z=solve(a,f,c[f"u{b}"][:,0],c[f"d{b}"][:,0],table,ix,base,b,w)
            mask=c[f"oracle{b}_{w}"]
            upper=(np.where(mask,f[ix],a[ix])==0).sum(1)-hits
            assert (z[:,:,15]<=upper[:,None]).all()
            assert np.all(abs(z[:,:,13])*100<=2*n)
            # Check all 1001 sampled routes independently against the EXP-26 controller.
            score=np.where((table[:,:,0]>0)&(table[:,:,2]>=0),table[:,:,0],-np.inf)
            ref=p.route(ix,base,c[f"u{b}"],c[f"d{b}"],dict(tree=score),w)["tree"]
            np.testing.assert_array_equal(ref[0],old[f"{w}_{b}_tree_F0"])
            actual=base.copy()
            for h in range(3):
                ids=np.flatnonzero(z[:,1,9]>h)
                actual[ids,z[ids,1,18+2*h]]=True
                actual[ids,z[ids,1,19+2*h]]=False
            np.testing.assert_array_equal(actual,ref)
            for k,name in enumerate(METHODS):
                v=z[:,k]
                dest=data[l,j,k]
                dest[:len(FIELDS)]=v[:,:len(FIELDS)].T
                dest[-3:]=[hits,risk,upper]
                take=base[0].copy()
                for h in range(v[0,9]):
                    i,t=v[0,18+2*h:20+2*h]
                    assert i//w==t//w and not take[i] and take[t] and not base[0,i] and base[0,t]
                    take[i],take[t]=True,False
                    actions.append(dict(scene=scene,window=w,budget=b,method=name,add=i,drop=t,
                        hit_gain=g[i]-g[t],risk_saved=int(a[i]-f[i]-a[t]+f[t]),
                        score=table[i,t,k//5],p_worse=table[i,t,3]))
                assert take.sum()==n*b//100
                diff=take.astype(int)-base[0]
                assert (diff@g,diff@(a-f))==tuple(v[0,13:15])
            if j in (0,8) and l==2:
                print(scene,b,flush=True)
    pd.DataFrame(actions).to_csv(CACHE/f"{scene}_actions.csv",index=False)
    np.savez_compressed(CACHE/f"{scene}_replay.npz",n=n,data=data)


if __name__=="__main__":
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,prev.SCENES))

"""TrustVPR v0.3: exact SALAD rankings, candidate reachability and Top-1 parity."""
from pathlib import Path
from zipfile import ZipFile
import json
import numpy as np
import pandas as pd
from .salad import CHECKPOINT_SHA256,CONFIG

OUT=Path("results/exp35")
CACHE=Path("data/features/exp35")
SCENES=("NL1","NL2","GP1","GP2","GP3","Corridor","Oxford_Night","Oxford_Day","KITTI","Tokyo")


def fresh(key,files):
    with np.load(CACHE/f"{key}.npz") as z:
        assert str(z["weights"])==CHECKPOINT_SHA256
        np.testing.assert_array_equal(z["files"],files)
        return z["features"]


def legacy(rows):
    seq=rows[0][0].split("/")[-2]
    path,=Path("data/features/salad").glob("*/"+seq+".npz")
    with np.load(path) as z:
        meta=json.loads(str(z["metadata"]))
        assert meta["checkpoint_sha256"]==CHECKPOINT_SHA256 and meta["configuration"]==CONFIG
        ids=z["frame_ids"]
        mapping={int(t):i for i,t in enumerate(ids)}
        assert len(mapping)==len(ids)
        return z["descriptors"][[mapping[t[1]] for t in rows]]


def inputs(s,scenes):
    if s in ("KITTI","Tokyo"):
        kit=s=="KITTI"
        folder=Path("results")/("exp20" if kit else "exp21")
        m=pd.read_csv(folder/"manifest.csv")
        n=300 if kit else 35
        if kit:
            assert np.array_equal(m["query"],np.arange(len(m))>=n)
            files=[f"{v:06d}.png" for v in m.frame]
            keys=m.frame.tolist()
            pos=m[["x","z"]].to_numpy()
        else:
            assert (m.time[:n]=="D").all() and (m.view[:n]=="F").all()
            files=m.file.tolist()
            keys=files
            pos=m[["x","y"]].to_numpy()
        features=fresh(s,files)
        seq=list(zip(files,keys,pos))
        with np.load(folder/("kitti.npz" if kit else "tokyo.npz")) as z:
            old=z["full" if kit else "12"].astype(int)
        return seq[:n],seq[n:],features[:n],features[n:],old
    r,q=scenes[s]
    if s.startswith(("GP","NL")):
        a,b=legacy(r),legacy(q)
    else:
        a=fresh(("Oxford_Night" if s.startswith("Oxford") else s)+"r",[v[0] for v in r])
        b=fresh(s+"q",[v[0] for v in q])
    old=np.load("results/exp19/features.npz")[f"322_{s}_full"].astype(int)
    return r,q,a,b,old


def rank(a,b):
    for x in (a,b):
        assert x.shape[1]==8448 and np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=2e-5)
    # Use double precision for the cosine on the stored descriptors.
    def unit(x):
        x=x.astype(float)
        return x/np.linalg.norm(x,axis=1,keepdims=True)
    sim=unit(b)@unit(a).T
    return sim,np.argsort(-sim,axis=1,kind="stable")


def evaluate(s,scenes,labels):
    r,q,a,b,old=inputs(s,scenes)
    n=len(q)
    assert len(r)==len(a)>=10 and len(b)==len(old)==n
    sim,order=rank(a,b)
    files,ids,pos=map(np.asarray,zip(*r))
    names,frames,points=map(np.asarray,zip(*q))
    assert not set(names)&set(files)
    error=np.linalg.norm(points[:,None]-pos,axis=2)
    lim=[2,5,20] if pos.shape[1]==1 else [25,50,200]
    risk=np.array([0,1,3,10])[np.searchsorted(lim,error)]
    good=risk==0
    ii=np.arange(n)
    assert good.any(1).all()
    np.testing.assert_array_equal(risk[ii,old],labels)
    first=np.take_along_axis(good,order,axis=1).argmax(1)+1
    best=order[ii,first-1]
    top=order[:,0]
    unit="frames" if lim[0]==2 else "m"
    z=pd.DataFrame(dict(scene=s,i=ii,query_id=frames,query_file=names,gallery=len(r),
        distance_unit=unit,tolerance=lim[0],positive_refs=good.sum(1),
        old_top1=old,old_file=files[old],old_error=error[ii,old],old_hit=good[ii,old],
        top1=top,top1_file=files[top],top1_error=error[ii,top],risk=risk[ii,top],
        same_id=old==top,same_hit=good[ii,old]==good[ii,top],top1_margin=sim[ii,top]-sim[ii,order[:,1]],
        old_score_gap=sim[ii,top]-sim[ii,old],first_valid_rank=first,first_valid_file=files[best],
        first_valid_cosine=sim[ii,best],hit1=first==1))
    for k in [5,10]:
        z[f"hit{k}"]=first<=k
        z[f"recoverable{k}"]=(first>1)&(first<=k)
        z[f"min_error{k}"]=np.take_along_axis(error,order[:,:k],axis=1).min(1)
    z["bucket"]=np.select([first==1,first<=5,first<=10],["correct","2-5","6-10"],default=">10")
    if s=="Tokyo":
        m=pd.read_csv("results/exp21/manifest.csv").iloc[len(r):]
        for col in ("site","time","view"):z[col]=m[col].values
    if s.startswith(("GP","NL")):
        src=s.lower()+"_salad"+("_test" if s.startswith("NL") else "")
        v=pd.read_csv(Path("results")/src/"per_query.csv")
        np.testing.assert_array_equal(names,v.query_image)
        np.testing.assert_array_equal(ids[order[:,:10]],v[[f"rank_{j}_frame" for j in range(1,11)]].values)
    k=order[:,:10].ravel()
    u=np.repeat(ii,10)
    long=pd.DataFrame(dict(scene=s,i=u,query_file=names[u],rank=np.tile(np.arange(1,11),n),
        ref_index=k,ref_id=ids[k],ref_file=files[k],cosine=sim[u,k],distance=error[u,k],
        unit=unit,positive=good[u,k],risk=risk[u,k]))
    for j in range(10):
        z[f"ref_{j+1}"]=order[:,j]
        z[f"cosine_{j+1}"]=sim[ii,order[:,j]]
    return z,long


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with ZipFile("data/deploy17/frames.zip") as pack:
        scenes=json.loads(pack.read("config.json"))["scenes"]
    labels=pd.read_csv("results/exp21/queries.csv.gz").query("depth==10")
    tables=[]
    for s in SCENES:
        v=labels[labels.scene==s].sort_values("i")
        np.testing.assert_array_equal(v.i,np.arange(len(v)))
        z,long=evaluate(s,scenes,v.full.to_numpy())
        print(s,len(z),z[["same_id","same_hit","hit1","hit5","hit10"]].sum().tolist())
        tables.append((z,long))
    q,r=(pd.concat(t,ignore_index=True) for t in zip(*tables))
    assert len(q)==2556 and len(r)==25560 and not r.duplicated(["scene","i","ref_index"]).any()
    q.to_csv(OUT/"queries.csv",index=False)
    r.to_csv(OUT/"candidates.csv",index=False)
    q[~q.same_id].to_csv(OUT/"top1_changes.csv",index=False)
    q[~q.hit1].to_csv(OUT/"misses.csv",index=False)
    q.groupby("scene").agg(n=("i","size"),same_id=("same_id","sum"),same_hit=("same_hit","sum"),
        old_hits=("old_hit","sum"),new_hits=("hit1","sum")).to_csv(OUT/"parity.csv")


if __name__=="__main__":main()

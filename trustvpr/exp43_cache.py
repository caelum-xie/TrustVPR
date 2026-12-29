"""Recover coordinates for prefix candidates that can participate in a replacement."""
from pathlib import Path
import numpy as np
import pandas as pd
from .exp40_local import (freeze,DEV,SCENES,Local,Images,torch,cv2,detect,subset,match,decode_image)
from .exp41_evidence import inliers

OUT=Path("results/exp43")
CACHE=Path("data/features/exp43")


def candidates():
    log=pd.read_csv("results/exp42/queries.csv",usecols=["scene","method","i","budget","pairs"])
    k=log[(log.method=="fixed8")&(log.budget==100)][["scene","i","pairs"]]
    a=pd.read_csv("results/exp40/pairs.csv",usecols=["scene","i","query_file","rank","ref_file","F","matches"])
    a=a.merge(k,how="left",on=["scene","i"],validate="m:1").sort_values(["scene","i","rank"])
    a=a[a["rank"]<=a.pairs].copy()
    g=a.groupby(["scene","i"])
    a["eligible"]=(a.F>=8)&(a.F>=g.F.transform("first")+3)
    return a[g.eligible.transform("max")&(a.eligible|a["rank"].eq(1))]


def cached(s,i,z):
    prior=Path("data/features/exp41")/f"{s}_{i}.npz"
    if prior.exists():
        with np.load(prior) as d:return {str(j):d[str(j)] for j in z["rank"]}
    if s not in DEV:return None
    root=Path("data/features/exp37")/f"{s}_640"
    b=pd.read_csv(root/f"{i//10}.csv")
    b=b[(b.i==i)&(b.cap==512)].set_index("rank")
    with np.load(root/f"{i//10}.npz") as raw:
        bounds,pts=raw["bounds"],raw["points"]
    return {str(j):pts[bounds[v]:bounds[v+1]] for j in z["rank"] for v in [int(b.at[j,"offset"])]}


@torch.inference_mode()
def main():
    freeze()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    images=Images()
    engine=Local()
    engine.point.conf.max_num_keypoints=None
    def extract(name):
        return subset(detect(engine,decode_image(images.read(name)),640),512)
    p=candidates()
    p.to_csv(OUT/"manifest.csv",index=False)
    for s in (*DEV,*(s for s in SCENES if s not in DEV)):
        refs={}
        for n,(i,z) in enumerate(p[p.scene==s].groupby("i")):
            path=CACHE/f"{s}_{i}.npz"
            if path.exists():continue
            points=cached(s,i,z)
            if points is None:
                q=extract(z.query_file.iat[0])
                points={}
                for r in z.itertuples():
                    if r.ref_file not in refs:refs[r.ref_file]=extract(r.ref_file)
                    points[str(r.rank)]=match(engine,q,refs[r.ref_file])
            for r in z.itertuples():
                xy=points[str(r.rank)]
                assert len(xy)==r.matches and inliers(xy).sum()==r.F,(s,i,r.rank)
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**points)
            tmp.replace(path)
            if n%40==39:print(s,n+1,flush=True)
        print(s,"done",flush=True)


if __name__=="__main__":
    main()

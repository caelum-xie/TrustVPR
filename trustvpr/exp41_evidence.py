"""Restore EXP-40 local coordinates and detection counts for the 87 failed lists."""
from pathlib import Path
import pandas as pd
import numpy as np
from .exp40_local import freeze,DEV,Local,torch,cv2,Images,decode_image,detect,subset,match

OUT=Path("results/exp41")
CACHE=Path("data/features/exp41")
SRC=Path("results/exp40")


def failed():
    z=pd.read_csv(SRC/"failure_cases.csv")
    z=z[(z.budget==100)&(z.stage=="ranking")]
    p=pd.read_csv(SRC/"pairs.csv").merge(z[["scene","i","full_rank"]],on=["scene","i"],validate="m:1")
    assert len(z)==87 and len(p)==870 and p.positive.sum()==170
    return p.sort_values(["scene","i","rank"])


def inliers(xy):
    mask=np.zeros(len(xy),bool)
    if len(xy)>=8:
        mat,m=cv2.findFundamentalMat(np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:]),
                                    cv2.FM_RANSAC,3.,.99,500)
        if mat is not None and m is not None and np.isfinite(mat).all():mask=m.ravel().astype(bool)
    return mask


def area(x):
    if len(x)<3:return 0.
    return cv2.contourArea(cv2.convexHull(x.copy()))


@torch.inference_mode()
def main():
    freeze()
    OUT.mkdir(parents=True,exist_ok=True)
    CACHE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    engine=Local()
    engine.point.conf.max_num_keypoints=None
    images=Images()
    p=failed()
    rows=[]
    for s,g in p.groupby("scene"):
        refs={}
        def point(name):
            return subset(detect(engine,decode_image(images.read(name)),640),512)
        for i,z in g.groupby("i"):
            path=CACHE/f"{s}_{i}.npz"
            if not path.exists():
                data={}
                if s in DEV:
                    root=Path("data/features/exp37")/f"{s}_640"
                    b=pd.read_csv(root/f"{i//10}.csv")
                    b=b[(b.i==i)&(b.cap==512)].sort_values("rank")
                    np.testing.assert_array_equal(b.matches,z.matches)
                    np.testing.assert_array_equal(b.F,z.F)
                    with np.load(root/f"{i//10}.npz") as raw:
                        bounds,pts=raw["bounds"],raw["points"]
                    for r in b.itertuples():
                        data[str(r.rank)]=pts[bounds[r.offset]:bounds[r.offset+1]]
                        data["n"+str(r.rank)]=[r.nq,r.nr]
                else:
                    q=point(z.query_file.iat[0])
                    for r in z.itertuples():
                        if r.ref_file not in refs:refs[r.ref_file]=point(r.ref_file)
                        ref=refs[r.ref_file]
                        data[str(r.rank)]=match(engine,q,ref)
                        data["n"+str(r.rank)]=[q["keypoints"].shape[1],ref["keypoints"].shape[1]]
                np.savez_compressed(path,**data)
            with np.load(path) as data:
                for r in z.itertuples():
                    xy=data[str(r.rank)]
                    nq,nr=data["n"+str(r.rank)]
                    mask=inliers(xy)
                    assert (len(xy),mask.sum())==(r.matches,r.F),(s,i,r.rank,len(xy),mask.sum(),r.matches,r.F)
                    rows.append(dict(scene=s,i=i,rank=r.rank,nq=nq,nr=nr,inlier_fraction=r.F/max(r.matches,1),
                                     query_hull_px=area(xy[mask,:2]),reference_hull_px=area(xy[mask,2:])))
        print(s,len(g),flush=True)
        pd.DataFrame(rows).to_csv(OUT/"evidence.csv",index=False)


if __name__=="__main__":
    main()

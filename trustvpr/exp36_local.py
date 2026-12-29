"""Single-query local verification of the frozen SALAD shortlist."""
import sys,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import cv2
from .exp36_global import Images,CACHE,OUT,SOURCE,ORDER,decode_image,clock

ROOT=Path("data/models/LightGlue-main")
HUB=Path("data/weights/lightglue/hub")
MAXPOINTS=128
LONG=384


def select(support):
    # Prefer earlier SALAD rank on ties; require evidence to displace the incumbent.
    j=int(np.argmax(support))
    return j if support[j]>=8 and support[j]-support[0]>=3 else 0


def image(im):
    w,h=im.size
    shape=tuple(max(8,8*round(s*LONG/max(w,h)/8)) for s in (w,h))
    return cv2.resize(np.asarray(im.convert("L")),shape,interpolation=cv2.INTER_AREA)


def geometric(a,b):
    if len(a)<8:return 0
    H,mask=cv2.findHomography(a,b,cv2.RANSAC,3.0,maxIters=500,confidence=.99)
    return int(mask.sum()) if H is not None and np.isfinite(H).all() else 0


class Local:
    def __init__(self):
        sys.path.insert(0,str(ROOT.resolve()))
        torch.hub.set_dir(str(HUB.resolve()))
        from lightglue import SuperPoint,LightGlue
        self.point=SuperPoint(max_num_keypoints=MAXPOINTS).eval()
        self.glue=LightGlue(features="superpoint",flash=False,width_confidence=-1).eval()
        self.sift=cv2.SIFT_create(nfeatures=MAXPOINTS)
        self.bf=cv2.BFMatcher(cv2.NORM_L2)

    def sf(self,im):
        k,d=self.sift.detectAndCompute(image(im),None)
        return np.array([v.pt for v in k[:MAXPOINTS]],np.float32),None if d is None else d[:MAXPOINTS]

    def sp(self,im):
        g=image(im)
        x=torch.from_numpy(g)[None,None].float()/255
        pred=self.point({"image":x})
        pred["image_size"]=torch.tensor([[g.shape[1],g.shape[0]]],dtype=torch.float32)
        return pred

    def sift_match(self,a,b):
        if a[1] is None or b[1] is None or len(b[0])<2:return 0,0
        pairs=self.bf.knnMatch(a[1],b[1],k=2)
        ok=[(i.queryIdx,i.trainIdx) for i,j in pairs if i.distance<.75*j.distance]
        if len(ok)<8:return len(ok),0
        l,r=np.array(ok).T
        return len(ok),geometric(a[0][l],b[0][r])

    def learned(self,a,b):
        if min(a["keypoints"].shape[1],b["keypoints"].shape[1])<1:
            return 0,0,0,0.
        v=self.glue({"image0":a,"image1":b})
        m=v["matches"][0].numpy()
        t=clock()
        count=geometric(a["keypoints"][0].numpy()[m[:,0]],b["keypoints"][0].numpy()[m[:,1]])
        return len(m),count,v["stop"],(clock()-t)*1000

    def compute(self,im,refs):
        start=clock()
        a=self.sf(im)
        sf_ms=1000*(clock()-start)
        start=clock()
        b=self.sp(im)
        sp_ms=1000*(clock()-start)
        result=[]
        for ref_s,ref_l in refs:
            start=clock()
            sm,si=self.sift_match(a,ref_s)
            mid=clock()
            lm,li,layers,geo=self.learned(b,ref_l)
            end=clock()
            result.append(dict(sf_ms=sf_ms,sp_ms=sp_ms,sift_matches=sm,sift_inliers=si,
                matches=lm,inliers=li,layers=layers,sift_ms=(mid-start)*1000,
                glue_ms=(end-mid)*1000-geo,geometry_ms=geo))
        for k in (5,10):
            for field in ("sift_inliers","matches","inliers"):
                t=clock()
                j=select([v[field] for v in result[:k]])
                result[k-1][field+"_select_ms"]=(clock()-t)*1000
                result[k-1][field+"_chosen"]=j
        return result


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    engine=Local()
    images=Images()
    cfg=dict(long_edge=LONG,max_points=MAXPOINTS,threads=torch.get_num_threads(),opencv=cv2.__version__,
             torch=torch.__version__,width_confidence=-1,depth_confidence=.95,ratio=.75,threshold_px=3,
             min_support=8,margin=3,weights={p.name:digest(p) for p in (HUB/"checkpoints").glob("*.pth")},
             code={p.name:digest(p) for p in (ROOT/"lightglue").glob("*.py")},source=digest(SOURCE/"candidates.csv"))
    (OUT/"local.json").write_text(json.dumps(cfg,indent=2))
    df=pd.read_csv(SOURCE/"candidates.csv",usecols=["scene","i","query_file","rank","ref_file"])
    start=clock()
    for s in ORDER:
        dest=CACHE/(s+"_local.csv")
        if dest.exists():continue
        table=df[df.scene==s].sort_values(["i","rank"])
        refs={}
        for f in table.ref_file.unique():
            im=decode_image(images.read(f))
            refs[f]=(engine.sf(im),engine.sp(im))
        print(s,"refs",len(refs),round(clock()-start,1),flush=True)
        rows=[]
        for i,g in table.groupby("i"):
            im=decode_image(images.read(g.query_file.iat[0]))
            candidates=[refs[f] for f in g.ref_file]
            if i==0:engine.compute(im,candidates)
            scores=engine.compute(im,candidates)
            for j,v in enumerate(scores):
                rows.append(dict(scene=s,i=i,rank=j+1,**v))
            if i%50==0:print(s,i,round(clock()-start,1),flush=True)
        pd.DataFrame(rows).fillna(-1).to_csv(dest,index=False)
        print(s,"done",len(rows),round(clock()-start,1),flush=True)


if __name__=="__main__":main()

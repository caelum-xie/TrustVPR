"""EXP-37. Freeze SALAD lists. Share SuperPoint detections and matching across geometry rules."""
from pathlib import Path
from .exp36_local import (np,pd,torch,cv2,Images,decode_image,Local,ROOT,HUB,
                          SOURCE,clock,digest,json,OUT as OLD,CACHE as PREV)
OUT=OLD.parent/"exp37"
CACHE=PREV.parent/"exp37"
SCENES=("Tokyo","KITTI","GP3")
SIZES=(384,640,1024)
CAPS=(128,512,1024)


def detect(engine,im,size):
    w,h=im.size
    shape=tuple(max(8,8*round(s*size/max(w,h)/8)) for s in (w,h))
    g=cv2.resize(np.asarray(im.convert("L")),shape,interpolation=cv2.INTER_AREA)
    pred=engine.point({"image":torch.from_numpy(g)[None,None].float()/255})
    pred["image_size"]=torch.tensor([shape],dtype=torch.float32)
    return pred


def subset(p,cap):
    scores=p["keypoint_scores"][0]
    if len(scores)<=cap:return p
    ids=torch.topk(scores,cap,sorted=True).indices
    return {k:v if k=="image_size" else v.index_select(1,ids) for k,v in p.items()}


def solve(x,y,kind):
    if len(x)<8:return 0
    if kind=="H":
        mat,mask=cv2.findHomography(x,y,cv2.RANSAC,3.,maxIters=500,confidence=.99)
    else:
        mat,mask=cv2.findFundamentalMat(x,y,cv2.FM_RANSAC,3.,.99,500)
    if mat is None or mask is None or not np.isfinite(mat).all():return 0
    return int(np.count_nonzero(mask))


def match(engine,q,r):
    a,b=q["keypoints"][0],r["keypoints"][0]
    if min(len(a),len(b))==0:return np.empty((0,4),np.float32)
    m=engine.glue(dict(image0=q,image1=r))["matches"][0]
    return torch.cat([a[m[:,0]],b[m[:,1]]],dim=1).numpy()


def compute(engine,im,refs,size):
    start=clock()
    query=detect(engine,im,size)
    point_ms=(clock()-start)*1000
    rows=[]
    coords=[]
    # Reuse the identical match only if neither query nor reference changes.
    last={}
    for cap in CAPS:
        t=clock()
        q=subset(query,cap)
        extract=point_ms+(clock()-t)*1000
        for j,ref in enumerate(refs):
            r=ref[cap]
            key=(j,q["keypoints"].shape[1],r["keypoints"].shape[1])
            if key in last:
                pair=last[key]
            else:
                t=clock()
                xy=match(engine,q,r)
                elapsed=1000*(clock()-t)
                x,y=np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:])
                t=clock()
                h=solve(x,y,"H")
                mid=clock()
                f=solve(x,y,"F")
                end=clock()
                pair=dict(matches=len(x),H=h,F=f,match_ms=elapsed,H_ms=1000*(mid-t),
                          F_ms=1000*(end-mid),offset=len(coords))
                coords.append(xy)
                last[key]=pair
            rows.append(dict(cap=cap,rank=j+1,nq=q["keypoints"].shape[1],nr=r["keypoints"].shape[1],
                             extract_ms=extract,**pair))
    return rows,coords


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    prev=json.loads((OLD/"local.json").read_text())
    for folder,key in [(ROOT/"lightglue","code"),(HUB/"checkpoints","weights")]:
        for name,sha in prev[key].items():assert digest(folder/name)==sha
    assert digest(SOURCE/"candidates.csv")==prev["source"]
    engine=Local()
    engine.point.conf.max_num_keypoints=None
    images=Images()
    cfg=dict(sizes=SIZES,caps=CAPS,scenes=SCENES,threads=4,opencv=cv2.__version__,torch=torch.__version__,
             minimum=8,margin=3,geometry="H and F, RANSAC, 3px, 500, .99",source=prev["source"],
             weights=prev["weights"],joint="log(1+support) + 10 * cosine")
    (OUT/"local.json").write_text(json.dumps(cfg,indent=2))
    df=pd.read_csv(SOURCE/"candidates.csv",usecols=["scene","i","query_file","rank","ref_file"])
    start=clock()
    for size in SIZES:
        for s in SCENES:
            table=df[df.scene==s].sort_values(["i","rank"])
            folder=CACHE/f"{s}_{size}"
            folder.mkdir(exist_ok=True)
            batches=sorted(set(table.i//10))
            if all((folder/f"{b}.csv").exists() for b in batches):continue
            refs={}
            for name in table.ref_file.unique():
                p=detect(engine,decode_image(images.read(name)),size)
                refs[name]={k:subset(p,k) for k in CAPS}
            print(size,s,"refs",len(refs),round(clock()-start,1),flush=True)
            warm=True
            for b,batch in table.groupby(table.i//10):
                dest=folder/f"{b}.csv"
                if dest.exists():continue
                rows=[];coords=[]
                for i,g in batch.groupby("i"):
                    im=decode_image(images.read(g.query_file.iat[0]))
                    candidates=[refs[f] for f in g.ref_file]
                    if warm:
                        compute(engine,im,candidates,size)
                        warm=False
                    scores,xy=compute(engine,im,candidates,size)
                    for v in scores:
                        v["offset"]+=len(coords)
                        rows.append(dict(scene=s,size=size,i=i,**v))
                    coords.extend(xy)
                np.savez_compressed(folder/f"{b}.npz",points=np.vstack(coords),
                                    bounds=np.cumsum([0]+[len(v) for v in coords]))
                tmp=folder/f"{b}.tmp"
                pd.DataFrame(rows).to_csv(tmp,index=False)
                tmp.replace(dest)
                if b%5==0:print(size,s,i,round(clock()-start,1),flush=True)
            print(size,s,"done",round(clock()-start,1),flush=True)


if __name__=="__main__":main()


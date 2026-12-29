"""Freeze EXP-39 before collecting new F-inlier evidence, without reading query labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .exp35 import SCENES
from .exp37_local import (torch,cv2,Images,Local,decode_image,detect,subset,match,solve,
                          digest,clock,ROOT,HUB,OLD,SOURCE,SCENES as DEV)

NEW = tuple(s for s in SCENES if s not in DEV)
OUT = Path("results/exp40")
CACHE = Path("data/features/exp40")


def evidence(engine,im,refs):
    t = clock()
    q = subset(detect(engine,im,640),512)
    extract = (clock()-t)*1000
    for j,r in enumerate(refs):
        t = clock()
        xy = match(engine,q,r)
        mid = clock()
        f = solve(np.ascontiguousarray(xy[:,:2]),np.ascontiguousarray(xy[:,2:]),"F")
        end = clock()
        yield dict(rank=j+1,F=f,matches=len(xy),extract_ms=extract,
                   match_ms=(mid-t)*1000,F_ms=(end-mid)*1000)


def freeze():
    prev = json.loads((OLD/"local.json").read_text())
    for folder,key in [(ROOT/"lightglue","code"),(HUB/"checkpoints","weights")]:
        for name,sha in prev[key].items():assert digest(folder/name)==sha
    assert digest(SOURCE/"candidates.csv")==prev["source"]
    files = ["trustvpr/"+name+".py" for name in ("exp39","exp38","exp37_report","exp37_local","spatial_gain","spatial","distill")]
    cfg = dict(dev=list(DEV),held_out=list(NEW),policies=["stop5","stop3","balanced5","K10"],
               budgets=list(range(10,100,10)),margin_prior="pooled development only for new scenes",
               size=640,cap=512,threads=4,torch=torch.__version__,opencv=cv2.__version__,
               code={f:digest(Path(f)) for f in files},source=prev["source"],weights=prev["weights"])
    path = OUT/"frozen.json"
    if path.exists():assert json.loads(path.read_text())==cfg
    else:path.write_text(json.dumps(cfg,indent=2))


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    freeze()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(3601)
    engine = Local()
    engine.point.conf.max_num_keypoints = None
    images = Images()
    data = pd.read_csv(SOURCE/"candidates.csv",usecols=["scene","i","query_file","ref_file","rank"])
    start = clock()
    for s in NEW:
        folder = CACHE/s
        folder.mkdir(exist_ok=True)
        table = data[data.scene==s].sort_values(["i","rank"])
        if all((folder/f"{b}.csv").exists() for b in set(table.i//10)):continue
        refs = {}
        for name in table.ref_file.unique():
            refs[name] = subset(detect(engine,decode_image(images.read(name)),640),512)
        print(s,len(table)//10,"queries",len(refs),"refs",round(clock()-start),flush=True)
        warm = True
        for b,batch in table.groupby(table.i//10):
            path = folder/f"{b}.csv"
            if path.exists():continue
            rows = []
            for i,g in batch.groupby("i"):
                im = decode_image(images.read(g.query_file.iat[0]))
                bank = [refs[name] for name in g.ref_file]
                if warm:
                    list(evidence(engine,im,bank))
                    warm = False
                for v in evidence(engine,im,bank):
                    rows.append(dict(scene=s,i=i,**v))
            tmp = path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp,index=False)
            tmp.replace(path)
            if b%10==0:print(s,i,round(clock()-start),flush=True)
        print(s,"done",round(clock()-start),flush=True)


if __name__=="__main__":
    main()

"""Measure batch-one CPU SALAD retrieval on the same images. Keep EXP-35 ranks fixed."""
import json,time,hashlib
from zipfile import ZipFile
from pathlib import Path
import torch
import pandas as pd
import numpy as np
from .salad import SequenceFeatures
from .exp35 import OUT as SOURCE,inputs
from .image_archive import decode_image

OUT=SOURCE.parent/"exp36"
CACHE=Path("data/features/exp36")
ORDER=["Tokyo","KITTI","GP3","Corridor","GP1","GP2","NL1","NL2","Oxford_Night","Oxford_Day"]
clock=time.perf_counter


class Images:
    def __init__(self):
        self.pack=ZipFile("data/deploy17/frames.zip")
        self.tokyo=ZipFile("data/tokyo21/tokyo.zip")
        self.scenes=json.loads(self.pack.read("config.json"))["scenes"]
        self.sha={}
        for f in ["exp20","exp21"]:
            df=pd.read_csv(Path("results")/f/"manifest.csv")
            for row in df.itertuples():
                key=f"{row.frame:06d}.png" if f=="exp20" else row.file
                self.sha[key]=row.sha256

    def read(self,key):
        if key not in self.sha:return self.pack.read(key)
        v=self.tokyo.read(key) if "/" in key else (Path("data/kitti20/official")/key).read_bytes()
        assert hashlib.sha256(v).hexdigest()==self.sha[key]
        return v


@torch.inference_mode()
def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6)
    images=Images()
    enc=SequenceFeatures(CACHE,"cpu",1)
    enc.load_model()
    meta=dict(torch=torch.__version__,threads=6,device="cpu",provenance=enc.provenance)
    (OUT/"global.json").write_text(json.dumps(meta,indent=2))
    t0=clock()
    for s in ORDER:
        path=CACHE/f"{s}_global.csv"
        if path.exists():continue
        _,q,desc,_,_=inputs(s,images.scenes)
        db=torch.from_numpy(desc)
        rows=[]
        for j in [-1,*range(len(q))]:
            key=q[max(0,j)][0]
            buf=images.read(key)
            start=clock()
            im=decode_image(buf)
            decoded=clock()
            batch=enc.transform(im)[None]
            v=torch.nn.functional.normalize(enc.encode_batch(batch).float())
            encoded=clock()
            idx=torch.topk(v@db.T,10,dim=1).indices[0].tolist()
            done=clock()
            if j<0:continue
            rows.append(dict(scene=s,i=j,query_file=key,live_top1=idx[0],decode_ms=1000*(decoded-start),
                encode_ms=1000*(encoded-decoded),search_ms=1000*(done-encoded),global_ms=1000*(done-start)))
            if j%100==0:print(s,j,round(clock()-t0,1),flush=True)
        pd.DataFrame(rows).to_csv(path,index=False)
        print(s,"done",len(q),round(clock()-t0,1),flush=True)


if __name__=="__main__":main()

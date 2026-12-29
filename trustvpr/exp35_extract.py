"""Recover full SALAD descriptors for the five scenes with only Top-1 retained."""
from pathlib import Path
import time
import numpy as np
from .exp28_extract import sources,decode_image,SequenceFeatures,torch,F
from .salad import CHECKPOINT_SHA256

CACHE=Path("data/features/exp35")


@torch.inference_mode()
def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(6)
    enc=SequenceFeatures(CACHE,"cpu",8)
    enc.load_model()
    start=time.monotonic()
    for name,files,read in sources():
        if not name.startswith(("Oxford","Corridor","KITTI","Tokyo")):continue
        path=CACHE/(name+".npz")
        if path.exists():
            prev=np.load(path)
            assert np.array_equal(prev["files"],files) and str(prev["weights"])==CHECKPOINT_SHA256
            continue
        features=[]
        for i in range(0,len(files),8):
            x=torch.stack([enc.transform(decode_image(read(f))) for f in files[i:i+8]])
            assert x.shape[1:]==(3,322,322)
            features.append(F.normalize(enc.encode_batch(x).float()).numpy())
            if i%80==0:print(name,i,len(files),round(time.monotonic()-start,1),flush=True)
        np.savez(path,files=files,features=np.vstack(features),weights=CHECKPOINT_SHA256)
        print("done",name,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":main()

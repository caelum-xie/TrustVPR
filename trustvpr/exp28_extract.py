"""Auxiliary frozen GeM and spatial statistics; no projected head or teacher labels."""
from pathlib import Path
from zipfile import ZipFile
import json,hashlib,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .image_archive import decode_image
from .salad import SequenceFeatures

OUT=Path("results/exp28")
CACHE=Path("data/features/exp28")
LAYERS=(6,8,10)


def sources():
    with ZipFile("data/exit18/train.zip") as z:
        for i,files in enumerate(json.loads(z.read("train.json"))):
            yield "train"+str(i),files,z.read
    with ZipFile("data/deploy17/frames.zip") as z:
        seen=set()
        for scene,(r,q) in json.loads(z.read("config.json"))["scenes"].items():
            if scene.startswith("val"):
                continue
            for suffix,seq in zip(("r","q"),(r,q)):
                files=[v[0] for v in seq]
                if files[0] in seen:
                    continue
                seen.add(files[0])
                yield scene+suffix,files,z.read
    for scene,folder in (("KITTI","exp20"),("Tokyo","exp21")):
        df=pd.read_csv(Path("results")/folder/"manifest.csv")
        if scene=="KITTI":
            files=[f"{i:06d}.png" for i in df.frame]
            read=lambda f:(Path("data/kitti20/official")/f).read_bytes()
        else:
            z=ZipFile("data/tokyo21/tokyo.zip")
            files=df.file.tolist()
            read=z.read
        digests=dict(zip(files,df.sha256))
        def checked(f):
            a=read(f)
            assert hashlib.sha256(a).hexdigest()==digests[f]
            return a
        yield scene,files,checked
        if scene=="Tokyo":
            z.close()


def pool(net,x):
    t=net.norm(x)[:,1:].float()
    pooled=t.clamp_min(1e-6).pow(3).mean(1).pow(1/3)
    return F.normalize(pooled),t


def spatial(t):
    u=F.normalize(t,dim=-1)
    grid=u.reshape(len(t),23,23,-1)
    near=(grid[:,1:]*grid[:,:-1]).sum(-1).flatten(1)
    far=(grid[:,:,:11]*grid[:,:,12:]).sum(-1).flatten(1)
    amp=t.norm(dim=-1)
    return torch.stack([u.mean(1).norm(dim=1),near.mean(1),near.std(1),
                        far.mean(1),far.std(1),amp.std(1)/amp.mean(1),
                        amp.max(1).values/amp.mean(1)],1)


@torch.inference_mode()
def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6)
    enc=SequenceFeatures(CACHE,"cpu",8)
    enc.load_model()
    net=enc.model["backbone"]
    start=time.monotonic()
    for name,files,read in sources():
        dest=CACHE/(name+".npz")
        if dest.exists():
            assert np.array_equal(np.load(dest)["files"],files)
            continue
        batches=[]
        for i in range(0,len(files),8):
            batch=torch.stack([enc.transform(decode_image(read(f))) for f in files[i:i+8]])
            assert batch.shape[1:]==(3,322,322)
            x=net.prepare_tokens_with_masks(batch)
            series=[]
            for k,block in enumerate(net.blocks,1):
                x=block(x)
                if k in LAYERS:
                    vec,t=pool(net,x)
                    series.append(vec)
                if k==10:
                    break
            batches.append(torch.cat([*series,spatial(t)],dim=1).numpy())
            if i%160==0:
                print(name,i,len(files),round(time.monotonic()-start,1),flush=True)
        np.savez(dest,files=files,data=np.vstack(batches))
        print("done",name,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()

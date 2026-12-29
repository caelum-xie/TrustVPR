"""Independent Tokyo 24/7 viewpoint plus illumination protocol."""
import csv
from zipfile import ZipFile
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from .exp21_fetch import OUT,ROOT,URL
from .exp20_fetch import digest
from . import deploy_gpu as gpu
from .salad import SequenceFeatures
from .image_archive import decode_image

LOCK="cc795a79344471873b0670c68fe03f7c2326ea943db89ff41486a06ad1f9865e"


def records(z):
    assert z.testzip() is None
    rows = []
    for name in sorted(z.namelist()):
        if not name.endswith(".csv"):
            continue
        row = next(csv.reader([z.read(name).decode("utf-8-sig").strip()]))
        path = name[:-4]+".jpg"
        assert row[0].strip()==Path(path).name
        rows.append(dict(file=path,x=float(row[-2]),y=float(row[-1]),view=row[3],time=row[5],
                         lat=float(row[1]),lon=float(row[2])))
    df = pd.DataFrame(rows)
    assert len(df.file.unique())==len(df)
    df["site"]=df.groupby(["x","y"],sort=False).ngroup()
    # Only the lowest image ID is used for duplicate annotations in a cell.
    keep = ~df.duplicated(["site","view","time"])
    ref = df[keep & (df.view=="F") & (df.time=="D")]
    query = df[keep & df.site.isin(ref.site) & df.view.isin(["L","R"]) & df.time.isin(["S","N"])]
    df["role"]="unused"
    df.loc[ref.index,"role"]="reference"
    df.loc[query.index,"role"]="query"
    df.to_csv(OUT/"inventory.csv",index=False)
    print(df.groupby(["role","view","time"]).size(),flush=True)
    assert len(ref)>=10 and len(query)>=40
    # Randomized, reproducible reference indexing and query order, without labels in scoring.
    rng=np.random.default_rng(2101)
    seq=pd.concat([ref.iloc[rng.permutation(len(ref))],query.iloc[rng.permutation(len(query))]],ignore_index=True)
    seq["sha256"]=[hashlib.sha256(z.read(f)).hexdigest() for f in seq.file]
    assert seq.sha256.is_unique and set(query.site)<=set(ref.site)
    assert np.allclose(seq.groupby("site")[["lat","lon"]].std().fillna(0),0,atol=1e-5)
    seq.to_csv(OUT/"manifest.csv",index=False)
    return seq,len(ref)


@torch.inference_mode()
def main():
    assert digest(OUT/"frozen.json")==LOCK
    torch.set_num_threads(6)
    with ZipFile(ROOT/"tokyo.zip") as z:
        df,n=records(z)
        enc=SequenceFeatures(ROOT,"cpu",8)
        enc.load_model()
        net=enc.model["backbone"]
        heads=torch.load("results/exit18/run18/heads.pt",weights_only=True,map_location="cpu")
        buf={k:[] for k in (*heads,12)}
        brightness=[]
        for start in range(0,len(df),8):
            images=[decode_image(z.read(f)) for f in df.file.iloc[start:start+8]]
            brightness.extend(float(np.asarray(im.convert("L").resize((64,64))).mean()) for im in images)
            batch=torch.stack([enc.transform(im) for im in images])
            assert batch.shape[-2:]==(322,322)
            x=net.prepare_tokens_with_masks(batch)
            for k,block in enumerate(net.blocks,1):
                x=block(x)
                if k in heads:
                    buf[k].append(gpu.gem(net,x,heads[k]))
            v=gpu.aggregate(enc,net.norm(x))
            if start==0:
                torch.testing.assert_close(v,F.normalize(enc.encode_batch(batch).float()))
            buf[12].append(v)
            if start%40==0:
                print(start,flush=True)
    out=dict(lock=LOCK,manifest=digest(OUT/"manifest.csv"),brightness=brightness)
    for k,lst in buf.items():
        a=torch.cat(lst)
        out[str(k)]=gpu.lookup(a[n:],a[:n]) if k!=12 else (a[n:]@a[:n].T).argmax(1).numpy()
    np.savez_compressed(OUT/"tokyo.npz",**out)
    meta = dict(url=URL,ref=n,queries=len(df)-n,sites=df.site.nunique(),precision="CPU float32",
                zip_sha256=hashlib.file_digest((ROOT/"tokyo.zip").open("rb"),"sha256").hexdigest())
    (OUT/"tokyo.json").write_text(json.dumps(meta,indent=2))
    print(meta)


def load():
    z=np.load(OUT/"tokyo.npz")
    assert str(z["lock"])==digest(OUT/"frozen.json")==LOCK and str(z["manifest"])==digest(OUT/"manifest.csv")
    df=pd.read_csv(OUT/"manifest.csv")
    df["role"]=df.file.map(pd.read_csv(OUT/"inventory.csv").set_index("file").role)
    assert list(df.role)==["reference"]*35+["query"]*140
    df["intensity"]=z["brightness"]
    ref=df[df.role=="reference"]
    query=df[df.role=="query"].copy()
    d=np.linalg.norm(query[["x","y"]].values[:,None]-ref[["x","y"]].values,axis=2)
    assert np.all(d.min(1)==0)
    def risk(idx,label):
        err=d[np.arange(len(d)),idx.astype(int)]
        query[label+"_m"]=err
        return np.array([0,1,3,10])[np.searchsorted([25,50,200],err)]
    full=risk(z["12"],"full")
    data={k:(z[str(k)][:,1:].astype(float),risk(z[str(k)][:,0],f"gem{k}"),full) for k in (6,8,10)}
    query["day_intensity"]=query.site.map(ref.set_index("site").intensity)
    query.to_csv(OUT/"tokyo_errors.csv",index=False)
    return data,query.site.values


if __name__=="__main__":
    main()

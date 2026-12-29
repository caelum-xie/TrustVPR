"""Frozen SALAD block probes and resumable per-sequence extraction."""
from pathlib import Path
from zipfile import ZipFile
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from . import salad, gardens_point as gp, nordland as nl
from .image_archive import read_image, verify_archive

SIZE = 140
DEPTHS = (4,6,8,10,12)
CACHE = Path(f"data/features/exit_{SIZE}")
OUT = Path("results/early_exit")


def load():
    torch.set_num_threads(6)
    enc = salad.SequenceFeatures(CACHE,"cpu",8)
    enc.load_model()
    enc.transform.transforms[0].size = [SIZE,SIZE]
    return enc


def stages(model,batch,probes=DEPTHS):
    net = model["backbone"]
    x = net.prepare_tokens_with_masks(batch)
    for i,block in enumerate(net.blocks,1):
        x = block(x)
        if i in probes:
            yield str(i),normalize(net.norm(x[:,0]))
    z = net.norm(x)
    p = z[:,1:].transpose(1,2).reshape(len(x),768,SIZE//14,SIZE//14)
    yield "full",normalize(model["aggregator"]((p,z[:,0])))


def groups():
    yield "validation",nl,nl.NL_EXPERIMENTS,nl.ROUTE_SPLITS["validation"]
    yield "test",nl,nl.NL_EXPERIMENTS,nl.ROUTE_SPLITS["test"]
    yield "external",gp,gp.GP_EXPERIMENTS,slice(None)


def path(split,label):
    return CACHE/(split+"_"+label.replace(" ","_")+".npz")


@torch.inference_mode()
def extract(splits=None):
    CACHE.mkdir(parents=True,exist_ok=True)
    enc = load()
    checked = set()
    start = time.perf_counter()
    for split,ds,pairs,part in (groups() if splits is None else splits):
        if ds not in checked:
            verify_archive(ds.DEFAULT_ARCHIVE,ds.ORIGINAL_ARCHIVE_MD5)
            checked.add(ds)
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,pair in pairs.items():
                for label,frames in zip(pair,ds.read_sequences(archive,e)):
                    dest = path(split,label)
                    if dest.exists():
                        continue
                    frames = frames[part]
                    batches = []
                    for i in range(0,len(frames),8):
                        x = torch.stack([enc.transform(read_image(archive,f)) for f in frames[i:i+8]])
                        z = dict(stages(enc.model,x))
                        if i==0:
                            torch.testing.assert_close(z["full"],normalize(enc.encode_batch(x)),atol=1e-5,rtol=1e-4)
                        batches.append(z)
                        if i%80==0:
                            print(split,label,i,time.perf_counter()-start,flush=True)
                    np.savez(dest,ids=[f.number for f in frames],**{k:torch.cat([b[k] for b in batches]).numpy() for k in z})


if __name__=="__main__":
    extract()

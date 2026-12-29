"""Cache frozen spatial tokens only, with EXP-11 frame and CLS alignment checks."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from torch.nn.functional import normalize
from .exit_features import load, groups, read_image, verify_archive, SIZE
from .distill import TRAIN, read

CACHE = Path(f"data/features/spatial_{SIZE}")


def path(split,label,k):
    return CACHE/f"{split}_{label.replace(' ','_')}_{k}.npy"


def stages(model,batch,probes):
    net = model["backbone"]
    x = net.prepare_tokens_with_masks(batch)
    for i,block in enumerate(net.blocks,1):
        x = block(x)
        if str(i) in probes:
            yield str(i),net.norm(x)
    z = net.norm(x)
    p = z[:,1:].transpose(1,2).reshape(len(x),768,SIZE//14,SIZE//14)
    yield "full",normalize(model["aggregator"]((p,z[:,0])))


@torch.inference_mode()
def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    enc = load()
    checked = set()
    for split,ds,pairs,part in (TRAIN,*groups()):
        if ds not in checked:
            verify_archive(ds.DEFAULT_ARCHIVE,ds.ORIGINAL_ARCHIVE_MD5)
            checked.add(ds)
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,pair in pairs.items():
                for label,frames in zip(pair,ds.read_sequences(archive,e)):
                    files = {k:path(split,label,k) for k in ("8","10")}
                    if all(p.exists() for p in files.values()):
                        continue
                    frames = frames[part]
                    base = read(split,label)
                    np.testing.assert_array_equal(base["ids"],[f.number for f in frames])
                    buf = {k:np.empty((len(frames),(SIZE//14)**2,768),np.float32) for k in files}
                    for i in range(0,len(frames),8):
                        batch = torch.stack([enc.transform(read_image(archive,f)) for f in frames[i:i+8]])
                        for k,v in stages(enc.model,batch,files):
                            torch.testing.assert_close(normalize(v[:,0]),base[k][i:i+8],atol=1e-5,rtol=1e-4)
                            buf[k][i:i+8] = v[:,1:].numpy()
                            if k=="10":
                                break
                        if i%200==0:
                            print(split,label,i,flush=True)
                    for k,p in files.items():
                        tmp = p.with_suffix(".tmp.npy")
                        np.save(tmp,buf[k])
                        tmp.replace(p)
                    del buf


if __name__=="__main__":
    main()

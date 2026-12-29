"""Frozen inference only. KITTI sequence 00 is never used by the training module."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from .exp20_fetch import ROOT,OUT,digest,select
from . import deploy_gpu as gpu
from .image_archive import decode_image
from .salad import SequenceFeatures

LOCK = "7aa1d8ef45e4289b4d3b906b9399495c5143ff08b4fa58c4e7db5f30a53f351a"


@torch.inference_mode()
def main():
    assert digest(OUT/"frozen.json")==LOCK
    torch.set_num_threads(6)
    enc = SequenceFeatures(ROOT,"cpu",8)
    enc.load_model()
    net = enc.model["backbone"]
    heads = torch.load("results/exit18/run18/heads.pt",map_location="cpu",weights_only=True)
    rows = select()
    buf = {k:[] for k in (*heads,12)}
    checks = []
    for start in range(0,len(rows),8):
        batch = []
        for i in rows.frame.iloc[start:start+8]:
            p = ROOT/"official"/f"{i:06d}.png"
            for _ in range(180):
                try:
                    im = decode_image(p.read_bytes())
                    assert im.size==(1241,376)
                    break
                except OSError:
                    time.sleep(3)
            else:
                raise FileNotFoundError(p)
            batch.append(enc.transform(im))
            checks.append(digest(p))
        batch = torch.stack(batch)
        assert batch.shape[2:]==(322,322)
        x = net.prepare_tokens_with_masks(batch)
        for j,block in enumerate(net.blocks,1):
            x = block(x)
            if j in heads:
                buf[j].append(gpu.gem(net,x,heads[j]))
        full = gpu.aggregate(enc,net.norm(x))
        buf[12].append(full)
        if start==0:
            torch.testing.assert_close(full,F.normalize(enc.encode_batch(batch).float()))
        if start%80==0:
            print(start,flush=True)
    import pandas as pd
    for _ in range(100):
        if (OUT/"manifest.csv").exists() and "crc32" in (OUT/"manifest.csv").read_text():
            break
        time.sleep(2)
    assert checks==pd.read_csv(OUT/"manifest.csv").sha256.tolist()
    out = dict(lock=LOCK,manifest=digest(OUT/"manifest.csv"),precision="CPU float32")
    for k,parts in buf.items():
        a = torch.cat(parts)
        if k==12:
            out["full"] = (a[300:]@a[:300].T).argmax(1).numpy()
        else:
            out[str(k)] = gpu.lookup(a[300:],a[:300])
    np.savez_compressed(OUT/"kitti.npz",**out)


if __name__=="__main__":
    main()

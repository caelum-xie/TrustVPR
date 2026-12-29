"""Colab script. Recreate EXP-17/18 query paths with both resolutions and heads."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import deploy_gpu as gpu


def prepare():
    with open("frames.zip","wb") as f:
        for i in range(112):
            f.write(Path(f"chunk{i:03}").read_bytes())
    assert hashlib.file_digest(open("frames.zip","rb"),"sha256").hexdigest()=="857054ecf03d3604649322bee305f1e939731acc24caa806137f4b506e844be3"
    with ZipFile("frames.zip") as z:
        for name in ["head.pt","trustvpr/salad.py","trustvpr/feature_cache.py","trustvpr/image_archive.py"]:
            z.extract(name)


@torch.inference_mode()
def main():
    prepare()
    from trustvpr.image_archive import decode_image
    from trustvpr.salad import SequenceFeatures
    torch.set_num_threads(1)
    enc = SequenceFeatures(Path("."),"cuda",1)
    enc.load_model()
    net = enc.model["backbone"]
    assert "T4" in torch.cuda.get_device_name()
    heads = torch.load("heads.pt",weights_only=True,map_location="cuda")
    heads[0] = torch.load("head.pt",weights_only=True,map_location="cuda")
    results = {"gpu":subprocess.check_output(["nvidia-smi","-L"],text=True),
               "meta":json.dumps(enc.provenance),"head_sha":hashlib.sha256(Path("heads.pt").read_bytes()).hexdigest()}
    with ZipFile("frames.zip") as z:
        scenes = json.loads(z.read("config.json"))["scenes"]
        for size in (322,140):
            enc.transform.transforms[0].size = [size,size]
            keys = (0,6,8,10) if size==322 else (0,10)
            cache = {}

            def encode(seq,bs):
                key = (seq[0][0],bs)
                if key in cache:
                    return cache[key]
                buf = {k:[] for k in (*keys,12)}
                for i in range(0,len(seq),bs):
                    batch = torch.stack([enc.transform(decode_image(z.read(f[0]))) for f in seq[i:i+bs]]).cuda()
                    assert batch.shape[-2:]==(size,size)
                    with gpu.amp():
                        x = net.prepare_tokens_with_masks(batch)
                        for j,block in enumerate(net.blocks,1):
                            x = block(x)
                            for k in keys:
                                if (k or 10)==j:
                                    with torch.autocast("cuda",enabled=False):
                                        buf[k].append(gpu.gem(net,x,heads[k]))
                        y = net.norm(x)
                        p = y[:,1:].transpose(1,2).reshape(len(y),768,size//14,size//14)
                        v = F.normalize(enc.model["aggregator"]((p,y[:,0])).float())
                        buf[12].append(v)
                    if i==0:
                        torch.testing.assert_close(v,F.normalize(enc.encode_batch(batch).float()),atol=2e-5,rtol=2e-4)
                cache[key] = {k:torch.cat(v) for k,v in buf.items()}
                return cache[key]

            for scene,(r,q) in scenes.items():
                bank,query = encode(r,8),encode(q,1)
                prefix = f"{size}_{scene}_"
                results[prefix+"full"] = np.array([(v@bank[12].T).argmax().item() for v in query[12].split(1)])
                for k in keys:
                    results[prefix+str(k)] = np.vstack([gpu.lookup(u,bank[k]) for u in query[k].split(1)])
                print(size,scene,flush=True)
    np.savez_compressed("exp19.npz",**results)
    print(hashlib.sha256(Path("exp19.npz").read_bytes()).hexdigest())


if __name__=="__main__":
    main()

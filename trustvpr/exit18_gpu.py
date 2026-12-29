"""EXP-18 Colab job, launched after input verification in exit18_launch."""
import csv
import gzip
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
import deploy_gpu as gpu
import training18 as tr
from trustvpr.image_archive import decode_image
from trustvpr.salad import SequenceFeatures

OUT = Path("run18")
DEPTHS = (6,8,10)
gpu.decode_image = decode_image


@torch.inference_mode()
def encode(enc,frames,batch_size):
    net = enc.model["backbone"]
    buf = {k:[] for k in (*DEPTHS,12)}
    for start in range(0,len(frames),batch_size):
        batch = torch.stack([enc.transform(decode_image(f)) for f in frames[start:start+batch_size]]).cuda()
        assert batch.shape[1:]==(3,322,322)
        with gpu.amp():
            x = net.prepare_tokens_with_masks(batch)
            for i,block in enumerate(net.blocks,1):
                x = block(x)
                if i in DEPTHS:
                    with torch.autocast("cuda",enabled=False):
                        p = net.norm(x)[:,1:].float().clamp_min(1e-6).pow(3).mean(1).pow(1/3)
                        buf[i].append(p.cpu())
            v = gpu.aggregate(enc,net.norm(x))
            buf[12].append(v.cpu())
        if start==0:
            torch.testing.assert_close(v,F.normalize(enc.encode_batch(batch).float()),atol=2e-5,rtol=2e-4)
    return {k:torch.cat(v) for k,v in buf.items()}


def risk(e):
    return (e>2).astype(int)+2*(e>5)+7*(e>20)


def train(data,k):
    features,errors,logs = [],[],[]
    for fold in range(3):
        train_idx,test = tr.split(fold)
        assert np.min(abs(train_idx[:,None]-test))>25
        torch.manual_seed(1111)
        head,log = tr.fit_head(*(torch.cat([s[j][train_idx] for s in data]) for j in (k,12)))
        logs.extend(dict(fold=fold,**r) for r in log)
        emb = [tr.project(s[k][test],head) for s in data]
        for i in (1,0):
            z = gpu.lookup(emb[i],emb[1-i])
            full = (data[i][12][test]@data[1-i][12][test].T).argmax(1).numpy()
            errors.append(abs(np.stack([z[:,0],full])-np.arange(len(test))))
            features.append(z[:,1:])
    # Third fold uses exactly the original 655 training positions.
    np.testing.assert_array_equal(train_idx,np.arange(655))
    early,full = np.hstack(errors)
    gain = (full<=2).astype(int)-(early<=2).astype(int)
    multi = 10*gain+risk(early)-risk(full)
    raw = torch.from_numpy(np.vstack(features))
    center,scale = raw.mean(0),raw.std(0).clamp_min(1e-6)
    x = ((raw-center)/scale).numpy()
    models = {"confidence":tr.fit(x,(early>2).astype(int))}
    for g,y in (("within_gain",gain),("within_multi",multi)):
        i,j = tr.sample_pairs(x,y,"within")
        diff = x[i]-x[j]
        models[g] = tr.fit(np.vstack([diff,-diff]),np.repeat([1,0],len(i)))
    np.savez_compressed(OUT/f"oof{k}.npz",features=raw.numpy(),early=early,full=full)
    return head,dict(center=center.tolist(),scale=scale.tolist(),models=models),logs


@torch.inference_mode()
def validation(enc,heads,trained,read,scenes):
    ref,q = scenes["val_NL1"]
    assert scenes["val_NL2"]==[q,ref]
    galleries = [encode(enc,read(seq),8) for seq in (ref,q)]
    queries = [encode(enc,read(seq),1) for seq in (ref,q)]
    cuts = {}
    for k in DEPTHS:
        features = []
        for i in (1,0):
            a,b = [tr.project(s[k].cuda(),heads[k]) for s in (queries[i],galleries[1-i])]
            features.extend(gpu.lookup(u,b)[0,1:] for u in a.split(1))
        cuts[k] = {}
        for g in trained[k]["models"]:
            scores = gpu.Controller(trained[k],g,None,50,340).score(np.array(features))
            a = np.sort(-scores)
            ranks = np.searchsorted(a,-scores,side="right")
            cuts[k][g] = -a[np.percentile(ranks,gpu.B,method="higher")[::-1]-1]
            assert np.all(np.diff(cuts[k][g])>0)
    return cuts


@torch.inference_mode()
def evaluate(name,scene,enc,heads,trained,cuts,read,rng):
    ref,q = scene
    net = enc.model["backbone"]
    frames = read(q)
    feats = encode(enc,read(ref),8)
    banks = {k:tr.project(feats[k].cuda(),heads[k]) for k in DEPTHS}
    full = feats[12].cuda()
    coords = np.array([r[2] for r in ref])
    events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
    controls = {(k,g,b):gpu.Controller(trained[k],g,cuts[k][g],b,len(q))
                for k in DEPTHS for g in cuts[k] for b in gpu.B}
    controls[0,"SALAD",100] = None
    keys = list(controls)
    for i in range(60):
        k = DEPTHS[i%3]
        g = list(cuts[k])[(i//3)%3]
        ctrl = None if i%5==0 else gpu.Controller(trained[k],g,cuts[k][g],50,2)
        gpu.query(frames[i],ctrl,enc,net,heads[k],banks[k],full,events,k)
    torch.cuda.empty_cache()
    temp = OUT/f"{name}.partial"
    with gzip.open(temp,"wt",compresslevel=2,newline="") as stream:
        for i,blob in enumerate(frames):
            results = {}
            for pos,idx in enumerate(rng.permutation(len(keys))):
                k,g,b = keys[idx]
                r = gpu.query(blob,controls[k,g,b],enc,net,heads.get(k),banks.get(k),full,events,k or 10)
                path = 12 if r["call"] else k
                assert results.setdefault(path,r["pred"])==r["pred"]
                err = np.linalg.norm(coords[r["pred"]]-q[i][2])
                r["prefix_ms"] = r.pop("blocks1_10")
                r["suffix_ms"] = r.pop("blocks11_12")
                row = dict(scene=name,i=i,frame=q[i][1],depth=k,gate_name=g,budget=b,
                           position=pos,error=err,**r)
                if i==pos==0:
                    writer = csv.DictWriter(stream,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if i%30==0:
                print(name,i,flush=True)
    assert all(c.left==c.remaining==0 for c in controls.values() if c)
    temp.replace(OUT/f"{name}.csv.gz")


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    assert "T4" in torch.cuda.get_device_name()
    enc = SequenceFeatures(Path("."),"cuda",1)
    enc.load_model()
    meta = dict(enc.provenance,uuid=subprocess.check_output(["nvidia-smi","-L"],text=True),
                cuda=torch.version.cuda,side=322,seed=1818,inputs=json.loads(Path("inputs.json").read_text()))
    (OUT/"hardware.json").write_text(json.dumps(meta,indent=2))
    with ZipFile("train.zip") as z:
        data = [encode(enc,[z.read(f) for f in seq],8) for seq in json.loads(z.read("train.json"))]
    heads,trained,logs = {},{},{}
    with threadpool_limits(limits=1):
        for k in DEPTHS:
            print("training",k,flush=True)
            heads[k],trained[k],logs[k] = train(data,k)
    torch.save(heads,OUT/"heads.pt")
    (OUT/"loss.json").write_text(json.dumps(logs))
    heads = {k:{a:v.cuda() for a,v in h.items()} for k,h in heads.items()}
    rng = np.random.default_rng(1818)
    with ZipFile("frames.zip") as z:
        def read(seq):
            return [z.read(r[0]) for r in seq]
        scenes = json.loads(z.read("config.json"))["scenes"]
        print("validation",flush=True)
        cuts = validation(enc,heads,trained,read,scenes)
        (OUT/"gates.json").write_text(json.dumps(dict(trained=trained,cuts=cuts),default=lambda a:a.tolist()))
        for name,scene in scenes.items():
            if not name.startswith("val_"):
                evaluate(name,scene,enc,heads,trained,cuts,read,rng)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()

"""EXP-17 runner. Execute in the directory containing frames.zip on one Tesla T4."""
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter_ns as clock
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

B = list(range(10,100,10))
RANK = np.array(B)/100
OUT = Path("run17")


class Controller:
    def __init__(self, trained, gate, cuts, b, n):
        m = trained["models"][gate]
        self.w = np.array(m["w"][0])
        self.bias = m["bias"][0]
        self.center = np.array(trained["center"])
        self.scale = np.array(trained["scale"])
        self.cuts = cuts
        self.rate = b/100
        self.price = 1-self.rate
        self.left = n*b//100
        self.remaining = n

    def score(self,f):
        return ((f-self.center)/self.scale)@self.w+self.bias

    def step(self,f):
        score = self.score(f)
        rank = np.interp(score,self.cuts,RANK,left=0,right=1)
        call = int(self.left>0 and (rank>=self.price or self.left==self.remaining))
        self.price += .05*(call-self.rate)
        self.left -= call
        self.remaining -= 1
        return score,call


def prefix(net,x,depth=10):
    x = net.prepare_tokens_with_masks(x)
    for i in range(depth):
        x = net.blocks[i](x)
    return x


def gem(net,x,head):
    p = net.norm(x)[:,1:].float().clamp_min(1e-6).pow(3).mean(1).pow(1/3)
    return F.normalize(F.linear(p-head["center"],head["weight"]))


def finish(net,x,depth=10):
    for i in range(depth,12):
        x = net.blocks[i](x)
    return net.norm(x)


def aggregate(enc,z):
    p = z[:,1:].transpose(1,2).reshape(len(z),768,23,23)
    return F.normalize(enc.model["aggregator"]((p,z[:,0])).float())


def lookup(u,bank):
    values,idx = (u@bank.T).topk(10)
    gap = values[:,:1]-values[:,1:]
    return torch.stack((idx[:,0].float(),values[:,0],gap[:,0],gap[:,3],gap[:,8],
                        values.std(1),((idx-idx[:,:1]).abs()<=2).float().mean(1),
                        (idx[:,0]-idx[:,1]).abs().float().log1p()),1).cpu().numpy()


def amp():
    return torch.autocast("cuda",dtype=torch.float16,cache_enabled=False)


def gallery(enc,net,head,frames):
    a,b = [],[]
    for start in range(0,len(frames),8):
        batch = torch.stack([enc.transform(decode_image(f)) for f in frames[start:start+8]]).cuda()
        assert batch.shape[1:]==(3,322,322)
        with amp():
            x = prefix(net,batch)
            v = aggregate(enc,finish(net,x))
        if not start:
            torch.testing.assert_close(v,F.normalize(enc.encode_batch(batch).float()),atol=2e-5,rtol=2e-4)
        a.append(gem(net,x,head))
        b.append(v)
    return torch.cat(a),torch.cat(b)


def calibrate(enc,net,head,scenes,read,trained):
    scores = {}
    for s in ("val_NL1","val_NL2"):
        ref,q = scenes[s]
        bank,_ = gallery(enc,net,head,read(ref))
        features = []
        for blob in read(q):
            img = enc.transform(decode_image(blob))[None].cuda()
            with amp():
                x = prefix(net,img)
            features.append(lookup(gem(net,x,head),bank)[0,1:])
        for g in trained["models"]:
            scores.setdefault(g,[]).extend(Controller(trained,g,None,50,len(q)).score(np.array(features)))
    cuts = {}
    for g,v in scores.items():
        a = np.sort(-np.array(v))
        ranks = np.searchsorted(a,-np.array(v),side="right")
        cuts[g] = -a[np.percentile(ranks,B,method="higher")[::-1]-1]
        assert np.all(np.diff(cuts[g])>0)
    (OUT/"cuts.json").write_text(json.dumps({g:x.tolist() for g,x in cuts.items()}))
    return cuts


def query(blob,ctrl,enc,net,head,bank,full,events,depth=10):
    torch.cuda.reset_peak_memory_stats()
    t0 = clock()
    im = decode_image(blob)
    t1 = clock()
    batch = enc.transform(im)[None]
    t2 = clock()
    events[0].record()
    batch = batch.cuda(non_blocking=True)
    events[1].record()
    with amp():
        x = prefix(net,batch,depth)
        events[2].record()
        score,call,gate_ms = 0.,1,0.
        if ctrl is not None:
            with torch.autocast("cuda",enabled=False):
                u = gem(net,x,head)
                events[3].record()
                row = lookup(u,bank)[0]
                pred = int(row[0])
                events[4].record()
                t3 = clock()
                score,call = ctrl.step(row[1:])
                gate_ms = (clock()-t3)/1e6
        if call:
            events[5].record()
            z = finish(net,x,depth)
            events[6].record()
            v = aggregate(enc,z)
            events[7].record()
    if call:
        pred = (v@full.T).argmax().item()
        events[8].record()
    end = clock()
    events[8 if call else 4].synchronize()

    def ms(i):
        return events[i].elapsed_time(events[i+1])

    return dict(pred=pred,score=score,call=call,ms=(end-t0)/1e6,decode=(t1-t0)/1e6,
                preprocess=(t2-t1)/1e6,h2d=ms(0),blocks1_10=ms(1),
                gem=ms(2) if ctrl else 0,early_search=ms(3) if ctrl else 0,gate=gate_ms,
                blocks11_12=ms(5) if call else 0,aggregation=ms(6) if call else 0,
                full_search=ms(7) if call else 0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def evaluate(name,scene,enc,net,head,read,trained,cuts,rng):
    ref,q = scene
    frames = read(q)
    bank,full = gallery(enc,net,head,read(ref))
    coords = np.array([r[2] for r in ref])
    events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
    controls = {(g,b):Controller(trained,g,cuts[g],b,len(q)) for g in cuts for b in B}
    controls["SALAD",100] = None
    keys = list(controls)
    for i in range(45):
        g = list(cuts)[i%3]
        ctrl = None if i%5==0 else Controller(trained,g,cuts[g],50,2)
        query(frames[i],ctrl,enc,net,head,bank,full,events)
    torch.cuda.empty_cache()
    with (OUT/f"{name}.csv").open("w") as stream:
        for i,blob in enumerate(frames):
            for j,k in enumerate(rng.permutation(len(keys))):
                g,b = keys[k]
                r = query(blob,controls[g,b],enc,net,head,bank,full,events)
                err = np.linalg.norm(coords[r["pred"]]-q[i][2])
                row = dict(scene=name,i=i,frame=q[i][1],gate_name=g,budget=b,position=j,error=err,**r)
                if i==j==0:
                    writer = csv.DictWriter(stream,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            if i%50==0:
                stream.flush()
                print(name,i,flush=True)
    assert all(c.left==c.remaining==0 for c in controls.values() if c)


@torch.inference_mode()
def main():
    global decode_image
    from trustvpr.image_archive import decode_image
    from trustvpr.salad import SequenceFeatures
    torch.set_num_threads(1)
    assert "T4" in torch.cuda.get_device_name()
    enc = SequenceFeatures(Path("."),"cuda",1)
    enc.load_model()
    net = enc.model["backbone"]

    cfg = json.loads(Path("config.json").read_text())
    trained = cfg["lock"]["trained"]
    scenes = cfg["scenes"]
    OUT.mkdir(exist_ok=True)
    metadata = dict(enc.provenance,device_info=subprocess.check_output(["nvidia-smi","-L"],text=True),
                    cuda=torch.version.cuda,seed=1717,side=322,
                    pack=hashlib.file_digest(open("frames.zip","rb"),"sha256").hexdigest())
    (OUT/"hardware.json").write_text(json.dumps(metadata,indent=2))
    rng = np.random.default_rng(1717)
    with ZipFile("frames.zip") as z:
        def read(seq):
            return [z.read(r[0]) for r in seq]
        # Full-only reference before the GeM weights and index enter GPU memory.
        solo = {}
        events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
        for name,(ref,q) in scenes.items():
            if name.startswith("val_"):
                continue
            blobs = read(ref)
            full = torch.cat([F.normalize(enc.encode_batch(torch.stack([
                enc.transform(decode_image(f)) for f in blobs[j:j+8]]).cuda()).float())
                for j in range(0,len(blobs),8)])
            torch.cuda.empty_cache()
            solo[name] = max(query(f,None,enc,net,None,None,full,events)["peak_mib"]
                             for f in read(q[:10]))
            del full
        (OUT/"solo.json").write_text(json.dumps(solo))
        head = torch.load("head.pt",weights_only=True,map_location="cuda")
        cuts = calibrate(enc,net,head,scenes,read,trained)
        for name,scene in scenes.items():
            if not name.startswith("val_"):
                evaluate(name,scene,enc,net,head,read,trained,cuts,rng)
    print("COMPLETE",flush=True)


if __name__=="__main__":
    main()

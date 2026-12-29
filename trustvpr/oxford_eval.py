"""EXP-16 frozen GeM-10 and SALAD on two new Oxford traversals."""
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from . import robust_rank as rr
from .spatial_features import load,stages
from .oxford_fetch import ROOT,selection,local,valid

OUT = Path("results/independent")
GATES = ("confidence","within_gain","within_multi")
SCENES = ("reference","Oxford_Night","Oxford_Day")
LIMITS = (25,50,200)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    source = rr.OUT/"frozen.json"
    old = json.loads(source.read_bytes())
    models = old["trained"]
    models["models"] = {g:models["models"][g] for g in GATES}
    lock = dict(trained=models,cuts={g:old["cuts"][g] for g in GATES},
                source_sha256=digest(source),head_sha256=digest(rr.sp.OUT/"model.pt"),
                limits_metres=LIMITS,primary="paired equal-call mean R1 over nine budgets by traversal",
                sensitivity_metres=[15,20,30],blocks=[20,10,40],seeds=2000)
    rows = list(selection())
    if not (OUT/"manifest.csv").exists():
        rr.write_table(OUT/"manifest.csv",rows)
    else:
        import csv
        with (OUT/"manifest.csv").open() as stream:
            assert list(csv.DictReader(stream))==[{k:str(v) for k,v in r.items()} for r in rows]
    lock["manifest_sha256"] = digest(OUT/"manifest.csv")
    path = OUT/"locked.json"
    content = json.dumps(lock,indent=2)
    if path.exists() and path.read_text()!=content:
        raise ValueError("Model, dataset or protocol changed")
    path.write_text(content)
    return lock


@torch.inference_mode()
def extract(rows,run,enc,head):
    x,y = [],[]
    for start in range(0,len(rows),8):
        group = rows[start:start+8]
        until = time.monotonic()+600
        while not all(valid(r) for r in group):
            if time.monotonic()>until:
                raise ValueError([r["path"] for r in group if not valid(r)])
            time.sleep(2)
        images = []
        for row in group:
            with Image.open(local(row)) as im:
                assert im.size==(320,224)
                images.append(enc.transform(im.convert("RGB")))
        batch = torch.stack(images)
        out = dict(stages(enc.model,batch,("10",)))
        x.append(rr.d.project(rr.sp.pool(out["10"][:,1:],"gem"),head))
        y.append(out["full"])
        if start==0:
            torch.testing.assert_close(out["full"],torch.nn.functional.normalize(enc.encode_batch(batch)),
                                       atol=1e-5,rtol=1e-4)
        if start%80==0:
            print(run,start,flush=True)
    return torch.cat(x),torch.cat(y)


def main():
    lock = freeze()
    enc = load()
    head = torch.load(rr.sp.OUT/"model.pt",map_location="cpu",weights_only=True)[0]["gem"]["10"]
    all_rows = list(selection())
    assert len({v["sha"] for v in all_rows})==len(all_rows)
    details = []
    for i,name in enumerate(SCENES):
        rows = [v for v in all_rows if v["run"]==i]
        stamps = np.array([r["timestamp"] for r in rows])
        assert (np.diff(stamps)>0).all()
        coords = np.array([(r["north"],r["east"]) for r in rows])
        cache = ROOT/f"{name}_{digest(OUT/'locked.json')[:12]}.npz"
        if not cache.exists():
            u,v = extract(rows,i,enc,head)
            np.savez(cache,u=u.numpy(),v=v.numpy(),timestamps=stamps)
        with np.load(cache) as bank:
            np.testing.assert_array_equal(bank["timestamps"],stamps)
            u,v = torch.from_numpy(bank["u"]),torch.from_numpy(bank["v"])
        if i==0:
            ref,x,y = coords,u,v
            continue
        first,f = rr.d.lookup(u,x,torch.arange(len(x)))
        full = (v@y.T).argmax(1)
        dist = np.linalg.norm(coords[:,None]-ref,axis=2)
        nearest = dist.argmin(1)
        assert dist.min(1).max()<=10
        ix = np.arange(len(rows))
        a,b = dist[ix,first.numpy()],dist[ix,full.numpy()]
        np.savez(OUT/f"{name}.npz",first=a,full=b,ids=stamps,nearest=nearest,
                 **rr.scores(f,lock["trained"]))
        for j,r in enumerate(rows):
            details.append(dict(scene=name,timestamp=r["timestamp"],nearest=nearest[j],
                                nearest_m=dist[j,nearest[j]],gem=int(first[j]),salad=int(full[j]),
                                gem_m=a[j],salad_m=b[j]))
    rr.write_table(OUT/"predictions.csv",details)


if __name__=="__main__":
    main()

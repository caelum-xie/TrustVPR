"""Validate EXP-16 inputs, source alignment, all calls and reproduced EXP-15 decisions."""
import csv
import json
from collections import defaultdict
import numpy as np
from .oxford_fetch import ROOT,selection,valid,DAYS
from .oxford_eval import OUT,GATES,SCENES,freeze,rr
from .robust_replay import paired_masks,B,prev
from .benchmark import write_table


def alignment():
    rows = list(selection())
    if not all((ROOT/name).is_file() for name in ("0.csv","1.csv","2.csv","train.csv","test.csv")):
        return
    index = {}
    for name in ("train","test"):
        with (ROOT/(name+".csv")).open() as stream:
            index.update({int(r["pointcloud"]):r for r in csv.DictReader(stream)})
    result = []
    for i,day in enumerate(DAYS):
        part = [r for r in rows if r["run"]==i]
        a = np.loadtxt(ROOT/f"{i}.csv",skiprows=1,delimiter=",")
        if i==0:
            ref = a[:400,1:]
        dist = np.linalg.norm(a[:,None,1:]-ref,axis=2).min(1)
        diff = []
        for r in part:
            meta = index.get(int(a[r["row"],0]))
            if meta is not None:
                assert meta["track"]==day and int(meta["stereo_centre"])==r["timestamp"]
                diff.append(np.hypot(float(meta["northing"])-r["north"],float(meta["easting"])-r["east"]))
        result.append(dict(day=day,selected=len(part),first_row=part[0]["row"],last_row=part[-1]["row"],
                           gps_overlap_all_rows=(dist<=10).sum(),max_dt_us=max(r["dt_us"] for r in part),
                           verified_stamps=len(diff),above_cm=int((np.array(diff)>.01).sum()),max_diff_m=max(diff)))
    write_table(OUT/"alignment.csv",result)


def history(lock):
    checks = 0
    for split,e in (("test","NL1"),("test","NL2"),("external","GP1"),("external","GP2"),
                    ("external","GP3"),("independent","Corridor")):
        z = dict(np.load(rr.OUT/f"{split}_{e}.npz"))
        old = dict(np.load(rr.OUT/f"calls_{split}_{e}.npz"))
        for g in GATES:
            rank = rr.order(z,lock["cuts"],g)[None,:]
            for j,b in enumerate(B):
                for h,m in enumerate(paired_masks(rank,b)):
                    np.testing.assert_array_equal(m[0],old["calls"][rr.GATES.index(g),h,j])
                    checks += m.size
    records = []
    for file in ("summary","paired"):
        with (rr.OUT/(file+".csv")).open() as f:
            for r in csv.DictReader(f):
                if (r["split"]!="validation" and r["gate"] in GATES and
                        r["reference"] in ("absolute","confidence") and r["budget"]=="mean"):
                    records.append(r)
    write_table(OUT/"history.csv",records)
    return checks


def main():
    lock = freeze()
    alignment()
    checked = history(lock)
    assert all(valid(r) for r in selection())
    seqs = defaultdict(list)
    with (OUT/"queries.csv").open() as f:
        for r in csv.DictReader(f):
            seqs[r["scene"],r["gate"],r["policy"],int(r["budget"])].append(r)
    total = 0
    for name in SCENES[1:]:
        z = dict(np.load(OUT/f"{name}.npz"))
        n = len(z["ids"])
        for g in GATES:
            for p in prev.POLICIES:
                for b in B:
                    items = seqs[name,g,p,b]
                    assert len(items)==n
                    cut = np.array(lock["cuts"][g])
                    price,left = 1-b/100,n*b//100 if p=="matched" else None
                    for i,r in enumerate(items):
                        call,price = prev.step(z[g][i],cut,b,price,left,n-i)
                        if left is not None:
                            left -= int(call)
                        assert int(r["timestamp"])==z["ids"][i]
                        assert int(r["full_call"])==call
                        assert float(r["error_m"])==z["full" if call else "first"][i]
                        total += 1
                    assert left in (None,0)
    audit = dict(exp15_reproduced=checked,oxford_verified=total,sha256_images=len(list(selection())))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=="__main__":
    main()

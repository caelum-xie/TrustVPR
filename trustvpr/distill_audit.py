"""Cross-check archived baselines, paired samples and budget coverage for EXP-11."""
import csv
import numpy as np
from .distill_report import ALL, B, OUT, DOMAINS, read_rows, plt
from .exit_features import OUT as PREVIOUS


def audit():
    q = read_rows("queries.csv")
    t = read_rows("timing.csv")
    with (PREVIOUS/"queries.csv").open() as stream:
        ref = {(v["split"],v["scene"],v["method"],int(v["frame"])):int(v["prediction"])
               for v in csv.DictReader(stream) if v["method"] in ("8","10","full")}
    assert len(q)==7*23 and len(t)==5*23
    for (split,e,m,b),items in q.items():
        n = 340 if e.startswith("NL") else 200
        ids = {int(i["frame"]):i for i in items}
        assert len(ids)==len(items)==n
        if m in ("cls8","cls10","full"):
            for frame,v in ids.items():
                assert ref[split,e,m.removeprefix("cls"),frame]==int(v["prediction"])
        if split=="validation":
            continue
        records = t["eval",e,m,b]
        assert len(records)==len({i["frame"] for i in records})==20
        for r in records:
            assert float(r["ms"])>0
            a = ids[int(r["frame"])]
            assert int(r["same_exit"])==int(r["exit"]==a["exit"])
            assert int(r["same_pred"])==int(r["prediction"]==a["prediction"])
    for e in ALL:
        split = "test" if e.startswith("NL") else "external"
        for m in ("cls","kd"):
            codes = {"8":0,"10":1,"full":2}
            exits = np.array([[codes[v["exit"]] for v in q[split,e,m,b]] for b in B])
            assert (np.diff(exits,axis=0)>=0).all()
    print("queries",sum(map(len,q.values())),"timings",sum(map(len,t.values())),
          "different exits",sum(int(i["same_exit"])==0 for rows in t.values() for i in rows),
          "different predictions",sum(int(i["same_pred"])==0 for rows in t.values() for i in rows))


def diagnostic():
    with (OUT/"matched_offline.csv").open() as stream:
        matches = list(csv.DictReader(stream))
    with (OUT/"summary.csv").open() as stream:
        rows = [v for v in csv.DictReader(stream) if v["split"]=="eval"]
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for panels,domain in zip(axes,DOMAINS):
        for mode,color in (("cls","#a64e2f"),("kd","#006a82")):
            selected = [v for v in rows if v["scene"]==domain and v["method"]==mode]
            assert list(map(lambda v:int(v["budget"]),selected))==list(B)
            for panel,k in zip(panels,("full_pct","severe")):
                panel.plot(B,[float(v[k]) for v in selected],".-",color=color,label=mode.upper())
                panel.fill_between(B,*[[float(v[k+s]) for v in selected] for s in ("_lo","_hi")],color=color,alpha=.12)
        panels[0].plot(B,B,"--",color="gray",label="Target")
        panels[0].legend(fontsize=8)
        selected = [v for v in matches if v["scene"]==domain]
        ax = panels[2]
        ax.axhline(0,ls="--",color="gray")
        ax.plot(B,[float(v["kd_minus_cls_r1"]) for v in selected],".-",color="#006a82")
        ax.fill_between(B,*[[float(v["kd_minus_cls_r1"+s]) for v in selected] for s in ("_lo","_hi")],color="#006a82",alpha=.15)
        for panel,title in zip(panels,("Full SALAD (%)","Severe errors (%)","Matched offline R@1 gap (pp)")):
            panel.set(title=domain+" / "+title,xlabel="Target full budget (%)")
            panel.grid(alpha=.2)
    fig.savefig(OUT/"diagnostic.png",dpi=160)


if __name__=="__main__":
    audit()
    diagnostic()

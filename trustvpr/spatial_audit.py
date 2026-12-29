"""EXP-12 checks, layer-only baselines and operating curves."""
import csv
import json
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from .spatial import OUT,d,MODES,PROBES,groups,B,settings,write_table
from .distill_report import ALL,DOMAINS,sample
from .risk import loss


def rows(p):
    with p.open() as f:
        yield from csv.DictReader(f)


def key(r):
    return (r["scene"],int(r["frame"]),r["pool"],r["layout"],r["policy"],int(r["budget"]))


def audit(timing=True):
    old = {(r["split"],r["scene"],r["frame"],r["budget"]):(r["exit"],r["prediction"])
           for r in rows(d.OUT/"queries.csv") if r["method"] in ("kd","full")}
    actual = {}
    counts = defaultdict(int)
    matched = 0
    for r in rows(OUT/"queries.csv"):
        k = key(r)
        expected = (r["exit"],r["prediction"])
        counts[r["split"],r["scene"],k[2:]] += 1
        if r["pool"]=="salad" or k[2:5]==("cls","double","fixed"):
            assert old[r["split"],k[0],r["frame"],r["budget"]]==expected
            matched += 1
        if r["split"]!="validation":
            assert k not in actual
            actual[k] = expected
    assert len(counts)==7*109 and matched==len(old)
    for split,ds,pairs,part in groups():
        for e in pairs:
            for s in settings():
                assert counts[split,e,s]==(340 if e.startswith("NL") else 200)
    results = dict(query_rows=sum(counts.values()),exp11_matches=matched)
    if timing:
        runs = {}
        seen = set()
        budgets = set()
        mismatch = [0,0]
        for r in rows(OUT/"timing.csv"):
            k = key(r)
            assert k not in seen
            seen.add(k)
            y = (r["exit"],r["prediction"])
            for i in range(2):
                mismatch[i] += int(actual[k][i]!=y[i])
            run = r["run_id"]
            task = (k[:5],actual[k],r["ms"],r["measured_budget"])
            assert runs.setdefault(run,task)==task and float(r["ms"])>0
            if r["budget"]==r["measured_budget"]:
                budgets.add(run)
        assert len(seen)==5*109*20 and len(budgets)==len(runs)
        results.update(timing_rows=len(seen),unique_runs=len(runs),different_exit=mismatch[0],
                       different_prediction=mismatch[1])
    print(results)
    (OUT/"audit.json").write_text(json.dumps(results,indent=2))


def static():
    rng = np.random.default_rng(1215)
    weights = {n:rng.multinomial(n,np.full(n,1/n),2000)/n for n in (10,17)}
    data = {}
    for split,ds,pairs,part in list(groups())[1:]:
        for e in pairs:
            z = dict(np.load(OUT/f"{split}_{e}.npz"))
            for m in MODES:
                for k in d.LAYERS:
                    err = abs(z[m+k]-z["ids"])
                    data[e,m,k] = {name:sample(x,weights[len(err)//20]) for name,x in
                                   dict(r1=100*(err<=2),risk=loss(err),severe=100*(err>20)).items()}
    result = []
    for scene,items in {**DOMAINS,"all":ALL,**{e:(e,) for e in ALL}}.items():
        for m in MODES:
            for k in d.LAYERS:
                row = dict(scene=scene,pool=m,layer=k)
                for metric in ("r1","risk","severe"):
                    x,y = [np.mean([data[e,mode,k][metric] for e in items],0) for mode in (m,"cls")]
                    for name,values in ((metric,x),("delta_"+metric,x-y)):
                        row[name] = values[0]
                        row[name+"_lo"],row[name+"_hi"] = np.percentile(values[1:],[2.5,97.5])
                result.append(row)
    write_table(OUT/"layer_only.csv",result)


def plots():
    records = {(r["scene"],r["pool"],r["layout"],r["policy"],r["budget"]):r
               for r in rows(OUT/"summary.csv") if r["split"]=="eval"}
    colors = ("#525c77","#00786e","#bc5221")
    for filename,fields in [("tradeoff",[("r1","Recall@1 (%)"),("risk","Mean risk"),("severe","Severe errors (%)"),("ms","CPU latency (ms)")]),
                            ("budget",[("full_pct","Full SALAD (%)"),("abs_bias_pp","Absolute bias (pp)"),("exit8","Exit at 8 (%)"),("exit10","Exit at 10 (%)")])]:
        fig,axes = plt.subplots(2,4,figsize=(16,7.6))
        for panels,domain in zip(axes,DOMAINS):
            for ax,(metric,label) in zip(panels,fields):
                for m,c in zip(MODES,colors):
                    for layout,style in (("single","-"),("double","--")):
                        seq = [records[domain,m,layout,"online",str(b)] for b in B]
                        ax.plot(B,[float(v[metric]) for v in seq],style,color=c,marker=".",label=m.upper()+(" 10" if layout=="single" else " 8+10"))
                if filename=="tradeoff":
                    ax.axhline(float(records[domain,"salad","none","base","100"][metric]),ls=":",c="black",label="Full SALAD")
                if metric=="full_pct":
                    ax.plot(B,B,":",color="black",label="Target")
                ax.set(title=domain+" / "+label,xlabel="Target full budget (%)",xticks=B)
                ax.grid(alpha=.2)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=7,frameon=False)
        fig.tight_layout(rect=(0,.06,1,1))
        fig.savefig(OUT/(filename+".png"),dpi=155)
        plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    for panels,domain in zip(axes,DOMAINS):
        for m,ax in zip(MODES,panels):
            for policy,color in (("fixed","#ba4d22"),("online","#00786e")):
                for layout,style in (("single","-"),("double","--")):
                    seq = [records[domain,m,layout,policy,str(b)] for b in B]
                    ax.plot(B,[float(v["full_pct"]) for v in seq],style,color=color,label=policy+" "+layout)
            ax.plot(B,B,":",color="black",label="target")
            ax.set(title=domain+" / "+m.upper(),ylim=(-3,103),xlabel="Target (%)",ylabel="Full SALAD (%)")
            ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=5,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(OUT/"transfer.png",dpi=155)


if __name__=="__main__":
    audit()
    static()
    plots()

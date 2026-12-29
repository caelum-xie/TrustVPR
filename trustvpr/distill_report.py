"""EXP-11 paired accuracy and latency intervals, macro averages and plots."""
import csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from .distill import B, OUT, write_table
from .risk import loss
from threadpoolctl import threadpool_limits

DOMAINS = {"Nordland":("NL1","NL2"),"Gardens Point":("GP1","GP2","GP3")}
ALL = sum(DOMAINS.values(),())
N = 2000


def read_rows(name):
    d = defaultdict(list)
    with (OUT/name).open() as f:
        for r in csv.DictReader(f):
            d[r.get("split","eval"),r["scene"],r["method"],int(r["budget"])].append(r)
    for v in d.values():
        v.sort(key=lambda r:int(r["frame"]))
    return d


def accuracy(rows):
    err = np.array([int(v["error"]) for v in rows])
    depth = np.array([v["exit"] for v in rows])
    return dict(r1=100*(err<=2),risk=loss(err),severe=100*(err>20),
                exit8=100*(depth=="8"),exit10=100*(depth=="10"),
                full_pct=100*(depth=="full"),early_pct=100*(depth!="full"),
                blocks=np.where(depth=="8",8,np.where(depth=="10",10,12)))


def sample(x,w):
    return np.r_[x.mean(),w@x.reshape(w.shape[1],-1).mean(1)]


def summarize(timing=True):
    queries = read_rows("queries.csv")
    times = read_rows("timing.csv") if timing else {}
    rng = np.random.default_rng(1113)
    # Align overlapping routes within each dataset when bootstrapping accuracy.
    def weights(n):
        return rng.multinomial(n,np.full(n,1/n),N)/n
    block = {n:weights(n) for n in (10,17)}
    tw = {e:weights(20) for e in ALL}
    cache = {}
    for (split,e,m,b),v in queries.items():
        scope = "validation" if split=="validation" else "eval"
        z = {k:sample(x,block[len(x)//20]) for k,x in accuracy(v).items()}
        if timing and scope=="eval":
            t = times["eval",e,m,b]
            assert len(t)==20 and [i["frame"] for i in t]==[i["frame"] for i in times["eval",e,"full",100]]
            x = np.array([float(i["ms"]) for i in t])
            z["ms"] = sample(x,tw[e])
            z["timed_full_pct"] = sample(100*np.array([i["exit"]=="full" for i in t]),tw[e])
        cache[scope,e,m,b] = z
    summary,paired = [],[]
    for scope in ("validation","eval"):
        domains = {"Nordland":DOMAINS["Nordland"]} if scope=="validation" else {**DOMAINS,"all":ALL}
        scenes = sum([v for k,v in domains.items() if k!="all"],())
        for group,items in {**domains,**{e:(e,) for e in scenes}}.items():
            for m,b in dict.fromkeys((m,b) for s,e,m,b in cache if s==scope):
                def aggregate(method,budget):
                    group_rows = [cache[scope,e,method,budget] for e in items]
                    return {k:np.mean([v[k] for v in group_rows],0) for k in group_rows[0]}
                z = aggregate(m,b)
                def emit(target,values,comparison):
                    row = dict(split=scope,scene=group,method=m,budget=b,comparison=comparison)
                    for k,a in values.items():
                        row[k] = a[0]
                        row[k+"_lo"],row[k+"_hi"] = np.percentile(a[1:],[2.5,97.5])
                    target.append(row)
                emit(summary,z,"absolute")
                refs = [] if m=="full" else [("full",100)]
                if m.startswith("kd"):
                    refs.append((m.replace("kd","cls"),b))
                for other,ob in refs:
                    base = aggregate(other,ob)
                    emit(paired,{k:z[k]-base[k] for k in z},other)
    for name,rows in (("summary",summary),("paired",paired)):
        rows.sort(key=lambda r:r["split"])
        write_table(OUT/(name+".csv"),rows)
    return summary


def plot(rows):
    fig,axes = plt.subplots(2,4,figsize=(15,7),layout="constrained")
    for panels,domain in zip(axes,DOMAINS):
        records = [v for v in rows if v["scene"]==domain and v["split"]=="eval"]
        for ax,k,title in zip(panels,("r1","risk","early_pct","ms"),
                              ("Recall@1 (%)","Mean risk","Early exits (%)","Mean CPU time (ms)")):
            for m,color in (("cls","#a64e2f"),("kd","#006a82"),("full","#374151")):
                seq = sorted([v for v in records if v["method"]==m],key=lambda v:v["budget"])
                if m=="full":
                    seq = seq*len(B)
                ax.plot(B,[v[k] for v in seq],"--" if m=="full" else ".-",color=color,label=m.upper())
                ax.fill_between(B,[v[k+"_lo"] for v in seq],[v[k+"_hi"] for v in seq],alpha=.12,color=color)
            ax.grid(alpha=.2)
            ax.set(title=domain+" / "+title,xlabel="Validation full budget (%)")
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"curves.png",dpi=160)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        plot(summarize())

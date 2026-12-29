"""Paired, fixed-policy block intervals and observed Pareto sets."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .exp38 import KEY,OUT,SCENES
from .exp36_report import row


def stats(z,ix):
    def col(key):
        return z[key].to_numpy()[ix]
    x = {key:col(key).mean(1) for key in ("risk","pairs","gate_ms","extract_ms","match_ms",
         "verify_ms","decision_ms","global_ms","local_ms","total_ms")}
    x.update({key:col(key).sum(1) for key in ("corrected","harmed","net","call")})
    x.update(r1=100*col("hit").mean(1),gain_pp=100*col("net").mean(1),
             call_pct=100*col("call").mean(1),risk_change=x["risk"]-col("base_risk").mean(1))
    x["total_p50"],x["total_p95"] = np.percentile(col("total_ms"),[50,95],axis=1)
    for k in (3,5,10):
        x[f"at{k}"] = (col("pairs")==k).sum(1)
    return x


def pareto(g,metric):
    x = g.total_ms.to_numpy()
    y = g[metric].to_numpy()*(1 if metric=="risk" else -1)
    return np.array([not np.any((x<=a)&(y<=b)&((x<a)|(y<b))) for a,b in zip(x,y)])


def summarize(q):
    raw = {}
    for scene in SCENES:
        ix = np.load(f"data/features/exp28/control_{scene}.npz")["ix"].astype(int)
        raw[scene] = {}
        for key,g in q[q.scene==scene].groupby(KEY):
            np.testing.assert_array_equal(g.i,ix[0])
            raw[scene][key] = stats(g,ix)
    rows,diffs = [],[]
    full = ("all",100,"K10")
    for scope in (*SCENES,"macro"):
        scenes = SCENES if scope=="macro" else (scope,)
        data = {}
        for key in raw[scenes[0]]:
            samples = [raw[s][key] for s in scenes]
            x = {}
            for m in samples[0]:
                reduce = np.sum if m in ("corrected","harmed","net","call","at3","at5","at10") else np.mean
                x[m] = reduce([v[m] for v in samples],axis=0)
            data[key] = x
        for key,x in data.items():
            gate,b,policy = key
            base = data[full]
            denom = base["gain_pp"]
            x["retained_pct"] = np.divide(100*x["gain_pp"],denom,out=np.full_like(denom,np.nan),where=denom>0)
            x["saved_pct"] = 100*(1-x["total_ms"]/base["total_ms"])
            x["local_saved_pct"] = 100*(1-(x["local_ms"]+x["gate_ms"])/base["local_ms"])
            x["budget_error_pp"] = x["call_pct"]-b
            x["delta_full_pp"] = x["r1"]-base["r1"]
            x["risk_vs_full"] = x["risk"]-base["risk"]
            meta = dict(scope=scope,**dict(zip(KEY,key)))
            rows.append(row(meta,x)|dict(retained_valid=int((denom[1:]>0).sum())))
            refs = dict(full=full)
            if b:refs["same_gate_K10"] = (gate,b,"K10")
            if 0<b<100:refs["margin"] = ("margin",b,policy)
            for control,ref in refs.items():
                if ref==key:continue
                diffs.append(row(dict(meta,control=control),{m:x[m]-data[ref][m] for m in
                    ("r1","risk","corrected","harmed","pairs","total_ms","total_p95")}))
    df = pd.DataFrame(rows)
    for m in ("r1","risk"):
        df["front_"+m] = np.concatenate([pareto(g,m) for _,g in df.groupby("scope",sort=False)])
    df.to_csv(OUT/"summary.csv",index=False)
    df[df.front_r1|df.front_risk].to_csv(OUT/"pareto.csv",index=False)
    pd.DataFrame(diffs).to_csv(OUT/"contrasts.csv",index=False)
    df[["scope"]+KEY+" call_pct pairs r1 gain_pp risk corrected harmed retained_pct total_ms saved_pct delta_full_pp delta_full_pp_lo delta_full_pp_hi front_r1 front_risk".split()].to_csv(OUT/"main.csv",index=False)
    return df


def plot(df):
    colors = dict(SALAD="#212832",all="#8454af",margin="#2973b2",gain="#05876c",risk="#d4512b")
    fig,axes = plt.subplots(2,4,figsize=(16,8),layout="constrained")
    for j,scene in enumerate(("macro",*SCENES)):
        g = df[df.scope==scene]
        for i,m in enumerate(("r1","risk")):
            ax = axes[i,j]
            f = g[g["front_"+m]].sort_values("total_ms")
            ax.step(f.total_ms,f[m],where="post",color="#303947",lw=1.3)
            for gate,h in g.groupby("gate"):
                ax.scatter(h.total_ms,h[m],s=34 if gate in ("SALAD","all") else 17,
                           color=colors[gate],alpha=.78,label=gate,zorder=3)
            ax.scatter(f.total_ms,f[m],s=60,facecolors="none",edgecolors="#303947",lw=.9,zorder=4)
            ax.grid(alpha=.15)
            if not i:ax.set_title("Scene mean" if j==0 else scene,weight="bold")
            if i:ax.set_xlabel("Mean latency (ms)")
            if not j:ax.set_ylabel("Mean risk (lower is better)" if i else "Recall@1 (%)")
    axes[0,0].legend(fontsize=8,loc="lower right")
    fig.suptitle("EXP-38   |   Observed Pareto frontiers   •   CPU stage replay, 640 / 512 F + global",size=16)
    fig.savefig(OUT/"pareto.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    df = summarize(pd.read_csv(OUT/"queries.csv"))
    plot(df)

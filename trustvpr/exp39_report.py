"""Paired prefix ablations against the identical EXP-38 allocation."""
import numpy as np
import pandas as pd
from .exp39 import SCENES,OUT,KEY
from .exp38_report import stats,pareto,row,plt

COUNTS = ("call","net","corrected","harmed","saved_harm","lost_fix","veto","comparisons")
PARENT = dict(balanced5_guard="balanced5",balanced_guard="balanced",balanced_soft="balanced",dynamic_guard="dynamic",dynamic_strict="dynamic",
              sequential_guard="sequential",sequential_vote="sequential",stop5_guard="stop5")


def summarize(q):
    raw = {}
    for s in SCENES:
        ix = np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        raw[s] = {}
        for key,g in q[q.scene==s].groupby(KEY):
            np.testing.assert_array_equal(g.i,ix[0])
            x = stats(g,ix)
            for k in ("at3","at5","at10"):del x[k]
            for k in ("saved_harm","lost_fix","veto"):
                x[k] = g[k].to_numpy()[ix].sum(1)
            x["comparisons"] = g.pairs.to_numpy()[ix].sum(1)
            raw[s][key] = x
    rows,deltas = [],[]
    for scope in (*SCENES,"macro"):
        group = SCENES if scope=="macro" else (scope,)
        data = {}
        for key in raw[group[0]]:
            a = [raw[s][key] for s in group]
            x = {m:(np.sum if m in COUNTS else np.mean)([v[m] for v in a],axis=0) for m in a[0]}
            x["pairs_called"] = np.divide(x["comparisons"],x["call"],out=np.full_like(x["pairs"],np.nan),where=x["call"]>0)
            data[key] = x
        for key,x in data.items():
            gate,b,p = key
            meta = dict(scope=scope,**dict(zip(KEY,key)))
            full = data["all",100,"K10"]
            x["saved_full_pct"] = 100*(1-x["total_ms"]/full["total_ms"])
            if b:
                controls = {"stop5","stop3",PARENT.get(p,"stop5")}
                base = data[gate,b,"stop5"]
                x["saved_stop5_pct"] = 100*(1-x["total_ms"]/base["total_ms"])
                x["delta_stop5_pp"] = x["r1"]-base["r1"]
                for control in sorted(controls-{p}):
                    ref = data[gate,b,control]
                    d = {m:x[m]-ref[m] for m in ("r1","risk","corrected","harmed","pairs","pairs_called","total_ms","total_p95")}
                    deltas.append(row(dict(meta,control=control),d))
                if p in PARENT:
                    ref = data[gate,b,PARENT[p]]
                    np.testing.assert_array_equal(ref["harmed"]-x["harmed"],x["saved_harm"])
                    np.testing.assert_array_equal(ref["corrected"]-x["corrected"],x["lost_fix"])
                    np.testing.assert_array_equal(ref["comparisons"],x["comparisons"])
            rows.append(row(meta,x))
    df = pd.DataFrame(rows)
    for metric in ("r1","risk"):
        df["front_"+metric] = np.concatenate([pareto(g,metric) for _,g in df.groupby("scope",sort=False)])
    df.to_csv(OUT/"summary.csv",index=False)
    df[df.front_r1|df.front_risk].to_csv(OUT/"pareto.csv",index=False)
    df["scope budget policy call_pct pairs pairs_called r1 risk corrected harmed saved_harm lost_fix total_ms total_p95 saved_stop5_pct delta_stop5_pp delta_stop5_pp_lo delta_stop5_pp_hi front_r1 front_risk".split()].to_csv(OUT/"main.csv",index=False)
    pd.DataFrame(deltas).to_csv(OUT/"contrasts.csv",index=False)
    q.groupby(["scene","budget","policy","pairs","reason"]).size().rename("count").reset_index().to_csv(OUT/"depth.csv",index=False)
    return df


def plot(df):
    fig,axes = plt.subplots(2,4,figsize=(16,8),layout="constrained")
    colors = dict(stop5="#5c4ea3",stop3="#487da2",balanced5="#008361",balanced="#bc5414",balanced5_guard="#be4682",other="#a3a9b5")
    for j,s in enumerate(("macro",*SCENES)):
        g = df[df.scope==s]
        for i,m in enumerate(("r1","risk")):
            ax = axes[i,j]
            front = g[g["front_"+m]].sort_values("total_ms")
            ax.step(front.total_ms,front[m],where="post",color="#303947",lw=1)
            for label,color in reversed(list(colors.items())):
                z = g[~g.policy.isin(colors)] if label=="other" else g[g.policy==label]
                ax.scatter(z.total_ms,z[m],color=color,s=16 if label=="other" else 26,label=label,alpha=.85)
            if not i:ax.set_title("Scene mean" if j==0 else s,weight="bold")
            if i:ax.set_xlabel("Mean latency (ms)")
            if not j:ax.set_ylabel("Mean risk" if i else "Recall@1 (%)")
            ax.grid(alpha=.15)
    axes[0,0].legend(fontsize=8,loc="lower right")
    fig.suptitle("EXP-39   |   Observed Pareto frontiers   •   CPU stage replay, identical margin routing")
    fig.savefig(OUT/"pareto.png",dpi=155)
    plt.close(fig)


if __name__=="__main__":
    plot(summarize(pd.read_csv(OUT/"queries.csv")))

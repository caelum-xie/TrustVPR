"""EXP-25 validation and point-estimate deployment frontiers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

OUT = Path("results/exp25")
COLORS = dict(confidence="#5e6472",guard="#2766b1",joint="#cd5724",protected="#00826f",local_oracle="#73478b")
LABELS = dict(confidence="Confidence",guard="Guard",joint="Joint",protected="Protected",local_oracle="Local Oracle")


def efficient(x):
    dominates = (x[:,None,:]<=x[None,:,:]).all(2)&(x[:,None,:]<x[None,:,:]).any(2)
    return ~dominates.any(0)


def fronts(d):
    out = []
    for (scope,interval),g in d[(d.budget>0)&(d.method!="local_oracle")].groupby(["scope","interval"]):
        g = g.copy()
        for time in ("mean_ms","p95_ms"):
            x = g[[time,"r1","risk"]].values.copy()
            x[:,1] *= -1
            for suffix,cols in (("r1",[0,1]),("risk",[0,2]),("joint",[0,1,2])):
                g[time+"_"+suffix] = efficient(x[:,cols])
        out.append(g)
    return pd.concat(out)


def plot(front,main):
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for j,period in enumerate((20,40)):
        part = front[(front.scope=="all")&(front.interval==period)]
        for i,metric in enumerate(("r1","risk")):
            ax = axes[i,j]
            for key in ("confidence","guard","joint","protected"):
                group = part[part.method==key]
                ax.scatter(group.mean_ms,group[metric],s=19,color=COLORS[key],alpha=.58,label=LABELS[key])
            curve = part[part["mean_ms_"+metric]].sort_values("mean_ms")
            ax.plot(curve.mean_ms,curve[metric],color="#15243b",lw=1.4,zorder=0)
            ax.scatter(curve.mean_ms,curve[metric],facecolors="none",edgecolors="#15243b",s=60)
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.set_xticks([20,50,100,200,500,1000,2000])
            ax.grid(alpha=.15)
            ax.spines[["top","right"]].set_visible(False)
            if i==0:
                ax.set_title(f"Arrival interval   {period} ms",loc="left",weight="bold")
            else:
                ax.set_xlabel("Estimated mean response (ms, log scale)")
            if j==0:
                ax.set_ylabel("Recall@1 (%)   ↑" if i==0 else "Mean risk   ↓")
    axes[0,1].legend(ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.19),fontsize=8)
    fig.suptitle("EXP-25    /    Deployable policies across budgets    •    Outlined points are Pareto efficient")
    fig.savefig(OUT/"pareto.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for i,metric in enumerate(("local_gap","harm_rate")):
        ax = axes[i]
        for key in ("joint","protected"):
            g = main[main.method==key].sort_values("window")
            ax.plot(g.window,g[metric],color=COLORS[key],marker="o",label=LABELS[key])
            ax.fill_between(g.window.values,g[metric+"_lo"].values,g[metric+"_hi"].values,color=COLORS[key],alpha=.12)
        if i==0:
            ax.plot(g.window,g.range_gap,color="#454a62",label="Global minus local Oracle",ls="--",marker="s")
        ax.set_xscale("log",base=2)
        ax.set_xticks(g.window,labels=g.window.astype(str))
        ax.set_xlabel("Window length (queries)")
        ax.set_ylabel("Recall@1 gap (pp)" if i==0 else "Harm among revoked calls (%)")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.legend(fontsize=8,frameon=False)
    fig.suptitle("Layer 10    /    Equal-weight budgets and scenes    •    Shading shows 95% replay intervals")
    fig.savefig(OUT/"gaps.png",dpi=170)
    plt.close(fig)


def main():
    s,m = (pd.read_csv(OUT/name) for name in ("summary.csv","macro.csv"))
    assert len(s)==3600 and len(m)==800
    assert not s.duplicated(["scene","window","method","interval","budget"]).any()
    assert s.vs_base.min()>=-2-1e-10 and s.mean_ms.min()>0 and (s.p95_ms>=s.p50_ms).all()
    d = s[(s.interval==20)&(s.window>1)]
    np.testing.assert_allclose(d.global_gap,d.local_gap+d.range_gap,atol=1e-10)
    assert d.range_gap.min()>=-1e-9
    last = pd.read_csv("results/exp24/windows.csv")
    same = d[d.method=="joint"].merge(last,on=["scene","budget","window"],validate="one_to_one")
    assert len(same)==540
    for c in ("r1","risk","swaps"):
        np.testing.assert_allclose(same[c+"_x"],same[c+"_y"])
    diag = pd.read_csv(OUT/"diagnostic.csv")
    check = d.merge(diag[diag.score=="learned"],on=["scene","budget","window","method"],validate="one_to_one")
    assert len(check)==1080
    np.testing.assert_allclose(check.r1_x,check.r1_y)
    front = fronts(m)
    front.to_csv(OUT/"pareto.csv",index=False)
    table = m[(m.scope=="all")&(m.budget==0)]
    table.to_csv(OUT/"main.csv",index=False)
    plot(front,table[table.interval==20])
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(s),unique_masks=len(np.load(OUT/"calls.npz").files),
        traced=8,proxy=["KITTI","Tokyo"],reps=1000,matched_exp24=len(same),
        worst_pp=s.vs_base.min(),diagnostic_check=len(check)),indent=2))


if __name__=="__main__":
    main()

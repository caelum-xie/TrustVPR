"""Summaries and empirical Pareto sets for a complete EXP-17 run."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .deploy_gpu import B
from .spatial_gain_report import decisions

OUT = Path("results/deploy17")
RAW = OUT/"run17"
N = dict(NL1=340,NL2=340,GP1=200,GP2=200,GP3=200,Corridor=111,
         Oxford_Night=397,Oxford_Day=293)
LABEL = dict(confidence="Confidence",within_gain="Net gain",within_multi="Multi-objective",SALAD="SALAD")
STAGES = ["decode","preprocess","h2d","blocks1_10","gem","early_search","gate","blocks11_12",
          "aggregation","full_search","ms"]
COLORS = ["#315998","#bb551b","#008076","#171717"]
KEY = ["scene","gate_name","budget"]


def pareto(cost):
    x = np.asarray(cost)
    return np.array([not ((x<=r).all(1)&(x<r).any(1)).any() for r in x])


def front(df):
    df = df.copy()
    x = np.stack([df.mean_ms,-df.r1,df.risk],1)
    for col,j in (("acc_front",[0,1]),("risk_front",[0,2]),("joint_front",[0,1,2])):
        df[col] = pareto(x[:,j])
    return df


def load():
    cuts = json.loads((RAW/"cuts.json").read_text())
    meta = json.loads((RAW/"hardware.json").read_text())
    assert meta["side"]==322 and "T4" in meta["gpu"]
    frames = []
    for scene,n in N.items():
        df = pd.read_csv(RAW/f"{scene}.csv",float_precision="round_trip")
        assert len(df)==n*28 and df.scene.eq(scene).all() and df.notna().all().all()
        assert df.groupby("i").position.nunique().eq(28).all()
        assert df.groupby("i").frame.nunique().eq(1).all()
        assert df[df.call==1].groupby("i").pred.nunique().eq(1).all()
        assert df[df.call==0].groupby("i").pred.nunique().eq(1).all()
        assert (df.ms>0).all() and (df[STAGES]>=0).all().all()
        assert (df.aggregation.gt(0)==df.call.eq(1)).all()
        assert (df.gem.gt(0)==df.gate_name.ne("SALAD")).all()
        a,b,c = (25,50,200) if scene.startswith("Oxford") else (2,5,20)
        df["hit"] = (df.error<=a)*100.
        df["risk"] = np.select([df.error<=a,df.error<=b,df.error<=c],[0,1,3],default=10)
        df["severe"] = (df.error>c)*100.
        for (g,budget),q in df.groupby(KEY[1:]):
            np.testing.assert_array_equal(q.i,np.arange(n))
            assert q.call.sum()==n*budget//100
            if g!="SALAD":
                rank = np.interp(q.score,cuts[g],np.array(B)/100,left=0,right=1)
                np.testing.assert_array_equal(q.call,decisions(rank[None],budget,True)[0])
        frames.append(df)
    return pd.concat(frames,ignore_index=True)


def bootstrap(d,ix):
    samples = np.einsum("ij,j->i",ix,d)/len(d)
    return np.percentile(samples,[2.5,97.5])


def summarize(data):
    solo = json.loads((RAW/"solo.json").read_text())
    summaries,stages,paired = [],[],[]
    rng = np.random.default_rng(1701)
    for scene,n in N.items():
        sub = data[data.scene==scene]
        groups = dict(list(sub.groupby(KEY[1:])))
        assert set(groups)=={(g,b) for g in list(LABEL)[:3] for b in B}|{("SALAD",100)}
        start = rng.integers(n,size=(2000,(n+19)//20,1))
        ix = ((start+np.arange(20))%n).reshape(2000,-1)[:,:n]
        ix = np.stack([np.bincount(row,minlength=n) for row in ix])
        for (g,b),q in groups.items():
            key = dict(scene=scene,gate_name=g,budget=b)
            summaries.append(dict(**key,r1=q.hit.mean(),risk=q.risk.mean(),severe_pct=q.severe.mean(),
                calls=q.call.sum(),queries=n,rate_pct=q.call.mean()*100,bias_pp=q.call.mean()*100-b,
                mean_ms=q.ms.mean(),p50=q.ms.median(),p95=q.ms.quantile(.95),
                peak_mib=solo[scene] if g=="SALAD" else q.peak_mib.max(),
                shared_peak_mib=q.peak_mib.max(),reserved_mib=q.reserved_mib.max()))
            for branch,z in [("all",q),("exit",q[q.call==0]),("full",q[q.call==1])]:
                if not len(z):
                    continue
                for col in STAGES:
                    stages.append(dict(**key,path=branch,stage=col,n=len(z),mean_ms=z[col].mean(),
                                       p50=z[col].median(),p95=z[col].quantile(.95)))
            if g=="SALAD":
                continue
            for ref in (["SALAD"] if g=="confidence" else ["SALAD","confidence"]):
                base = groups[ref,100 if ref=="SALAD" else b]
                row = dict(**key,reference=ref)
                for col in ("hit","risk","severe","ms"):
                    diff = q[col].values-base[col].values
                    row[col] = diff.mean()
                    row[col+"_lo"],row[col+"_hi"] = bootstrap(diff,ix)
                row["p95_delta"] = q.ms.quantile(.95)-base.ms.quantile(.95)
                paired.append(row)
    summary = pd.DataFrame(summaries)
    summary = pd.concat([front(q) for _,q in summary.groupby("scene")])
    summary.to_csv(OUT/"summary.csv",index=False)
    pd.DataFrame(stages).to_csv(OUT/"stages.csv",index=False)
    pd.DataFrame(paired).to_csv(OUT/"paired.csv",index=False)
    macro = front(summary.groupby(KEY[1:],as_index=False)[["r1","risk","severe_pct","rate_pct",
                    "bias_pp","mean_ms","p50","p95","peak_mib"]].mean())
    macro.to_csv(OUT/"macro.csv",index=False)
    return summary,macro


def plot(summary,macro,col,flag,ylabel):
    fig,axes = plt.subplots(3,3,figsize=(14,11),layout="constrained")
    for ax,(name,q) in zip(axes.flat,[("Eight-scene mean",macro)]+[(s,summary[summary.scene==s]) for s in N]):
        f = q[q[flag]].sort_values("mean_ms")
        ax.step(f.mean_ms,f[col],where="post",color="#636363",ls="--",lw=1)
        for (g,label),color,marker in zip(LABEL.items(),COLORS,"os^*"):
            v = q[q.gate_name==g]
            ax.scatter(v.mean_ms,v[col],color=color,marker=marker,label=label,
                       s=115 if g=="SALAD" else 30,alpha=.92)
        ax.scatter(f.mean_ms,f[col],facecolors="none",edgecolors="black",s=110,lw=.8)
        ax.set_title(name.replace("_"," "),loc="left",fontweight="bold")
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        ax.margins(.1)
    fig.supxlabel("Mean end-to-end latency (ms)    /    Rings mark empirical Pareto points")
    fig.supylabel(ylabel)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=4,frameon=False)
    fig.savefig(OUT/f"{col}.png",dpi=175)
    plt.close(fig)


def main():
    data = load()
    summary,macro = summarize(data)
    plot(summary,macro,"r1","acc_front","Recall@1 (%)   /   higher is better")
    plot(summary,macro,"risk","risk_front","Mean localization risk   /   lower is better")
    print(len(data),len(summary))
    print(macro.round(3).to_string(index=False))


if __name__=="__main__":
    main()

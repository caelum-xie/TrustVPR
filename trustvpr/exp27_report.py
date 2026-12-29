"""EXP-27 validation, directional rates and joint recovery checks."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/exp27")
W = (4,8,16)
N = ("guard","cost","positive","asymmetric","multi","adaptive","local_oracle")
LABELS = ("Guard","EXP-26","Hard positives","Asymmetric","Multi-objective","Adaptive","Local Oracle")
COLORS = ("#708198","#343853","#bb5126","#137c9c","#7e4f99","#018169","#36373a")


def stability(main):
    arrays = [np.load(OUT/f"paired_{w}.npz") for w in W]
    x = np.stack([v["pooled"] for v in arrays])[:,2:6]
    cells = np.stack([v["cells"] for v in arrays])
    rows = []
    for metric,index,sign in (("r1_pp",9,1),("corrected",13,1),("add_rate_pp",17,1),
                              ("harm_reduction_pp",18,-1),("risk_reduction",12,-1),
                              ("r1_vs_guard",10,1)):
        z = sign*x[:,:,index]
        assert np.isfinite(z).all()
        critical = np.quantile((z[:,:,1:]-z[:,:,:1]).max((0,1)),.95)
        for j,w in enumerate(W):
            for i,method in enumerate(N[2:6]):
                vals = z[j,i]
                lo,hi = np.percentile(vals[1:],[2.5,97.5])
                rows.append(dict(window=w,method=method,metric=metric,estimate=vals[0],
                                 lo=lo,hi=hi,sim_lower=vals[0]-critical))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"intervals.csv",index=False)
    summary = []
    for j,w in enumerate(W):
        for i,name in enumerate(N[2:6]):
            t = frame[(frame.window==w)&(frame.method==name)].set_index("metric")
            a = main[(main.window==w)&(main.method==name)].iloc[0]
            np.testing.assert_allclose(t.estimate,[a.vs_cost,a.extra_correct,a.add_vs_cost,
                -a.harm_vs_cost,-a.risk_vs_cost,a.vs_guard],atol=1e-9)
            d = cells[j,:,:,i+2,0,0]-cells[j,:,:,1,0,0]
            sx = d.mean(1)
            summary.append(dict(window=w,method=name,point_joint=bool((t.estimate.iloc[:4]>0).all()),
                stable_joint=bool((t.sim_lower.iloc[:4]>0).all()),scenes_up=sum(sx>1e-9),
                scenes_down=sum(sx< -1e-9),budgets_up=sum(d.mean(0)>1e-9),
                leave_one_min=((sx.sum()-sx)/9).min(),worst_scene=sx.min()))
    pd.DataFrame(summary).to_csv(OUT/"stability.csv",index=False)


def audit(s):
    z = pd.read_csv("results/exp22/queries.csv.gz")
    base = np.load("results/exp24/calls.npz")
    masks = {w:np.load(OUT/f"calls_{w}.npz") for w in W}
    rows = []
    for scene,df in z[z.depth==10].groupby("scene"):
        g = (df.full.to_numpy()==0).astype(int)-(df.early.to_numpy()==0)
        for row in s[(s.scene==scene)&(s.interval==20)].itertuples():
            w,b,k = row.window,row.budget,row.method
            take = masks[w][f"{scene}_{b}_{k}"]
            ref = base[f"10_{scene}_{b}_2_confidence"]
            cost = masks[w][f"{scene}_{b}_cost"]
            assert take.sum()==ref.sum()==row.n*b//100
            adds = ~ref&take
            drops = ref&~take
            assert adds.sum()==drops.sum()==row.swaps<=row.cap
            assert (adds&(g==1)).sum()==row.corrections and (drops&(g==1)).sum()==row.harms
            new = (adds&~cost&(g==1)).sum()
            lost = (~ref&cost&~take&(g==1)).sum()
            assert new-lost==row.extra_correct
            rows.append(dict(scene=scene,budget=b,window=w,method=k,new_correct=new,lost_correct=lost,
                             retained=(adds&cost&(g==1)).sum()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"overlap.csv",index=False)
    df.groupby(["window","method"])[["new_correct","lost_correct","retained"]].sum().to_csv(OUT/"recovery.csv")


def plot(m):
    fig,axs = plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    for ax,col,title in zip(axs,["add_vs_cost","harm_vs_cost","vs_cost"],
                            ["Addition correction rate","Revocation harm rate","Recall@1"]):
        for i in range(2,6):
            part = m[m.method==N[i]].sort_values("window")
            pos = np.arange(3)+(i-3.5)*.17
            ax.hlines(pos,part[col+"_lo"],part[col+"_hi"],color=COLORS[i],lw=1.7)
            ax.scatter(part[col],pos,s=30,color=COLORS[i],label=LABELS[i])
        ax.set_yticks(range(3),["4","8","16"])
        ax.invert_yaxis()
        ax.axvline(0,color="#374350",lw=.8,ls="--")
        ax.set_title(title,loc="left",fontsize=11)
        ax.set_xlabel("Change (pp)   "+("← lower is better" if col=="harm_vs_cost" else "higher is better →"))
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",alpha=.15)
    axs[0].set_ylabel("Window length (queries)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("EXP-27    /    Paired changes from EXP-26 cost-sensitive learning    •    95% intervals")
    fig.savefig(OUT/"tradeoffs.png",dpi=170)
    plt.close(fig)


def main():
    s,m = (pd.concat([pd.read_csv(OUT/f"{prefix}_{w}.csv") for w in W],ignore_index=True)
           for prefix in ("cells","macro"))
    assert len(s)==3780 and len(m)==840
    assert not s.duplicated(["scene","budget","window","interval","method"]).any()
    assert s.vs_base.min()>=-2-1e-9 and (s.p95_ms>=s.p50_ms).all()
    ref = pd.read_csv("results/exp26/summary.csv")
    z = s[s.method.isin(["cost","local_oracle","guard"])]
    both = z.merge(ref,on=["method","window","interval","scene","budget"],validate="one_to_one")
    assert len(both)==1620
    for key in ("r1","risk","swaps","harm_rate","local_gap","mean_ms","p95_ms"):
        for suff in ("","_lo","_hi"):
            col = key+suff
            np.testing.assert_allclose(both[col+"_x"],both[col+"_y"],atol=1e-8,equal_nan=True)
    audit(s)
    s.to_csv(OUT/"summary.csv",index=False)
    m.to_csv(OUT/"macro.csv",index=False)
    sel = m[(m.scope=="all")&(m.budget==0)]
    sel.to_csv(OUT/"main.csv",index=False)
    top = sel[sel.interval==20]
    stability(top)
    plot(top)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(s),matched_rows=len(both),
        replicates=1000,worst_delta=s.groupby("method").vs_base.min().to_dict()),indent=2))


if __name__=="__main__":
    main()

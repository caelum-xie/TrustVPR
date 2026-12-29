"""Paired EXP-26 contrasts, stability across windows, consistency checks."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/exp26")
W = [4,8,16]
NAMES = ["guard","joint","direct","hard","cost","reject","local_oracle"]
LABELS = ["Guard","Joint","Direct","Hard","Cost","Reject","Oracle"]
COLORS = ["#566676","#6875b9","#00798b","#cc5c25","#8e3b70","#308044","#272e3e"]


def stability():
    # [window,scene,budget,method,replicate]. Common draws across all windows.
    x = np.stack([np.load(OUT/f"r1_{w}.npy") for w in W])
    assert x.shape==(3,10,9,7,1001)
    rows = []
    for comp in [0,1]:
        d = x[:,:,:,2:6]-x[:,:,:,comp:comp+1]
        z = d.mean((1,2))
        critical = np.quantile((z[:,:,1:]-z[:,:,:1]).max((0,1)),.95)
        for wi,w in enumerate(W):
            for mi,name in enumerate(NAMES[2:6]):
                v = z[wi,mi]
                obs = d[wi,:,:,mi,0]
                scene,bud = obs.mean(1),obs.mean(0)
                lo,hi = np.percentile(v[1:],[2.5,97.5])
                rows.append(dict(reference=NAMES[comp],method=name,window=w,delta_pp=v[0],
                    lo=lo,hi=hi,simultaneous_lower=v[0]-critical,
                    scenes_won=(scene>1e-9).sum(),scenes_lost=(scene< -1e-9).sum(),
                    budgets_won=(bud>1e-9).sum(),budgets_lost=(bud< -1e-9).sum(),
                    leave_one_scene_min=((scene.sum()-scene)/9).min(),worst_scene=scene.min(),
                    cells_won=(obs>1e-9).sum(),cells_lost=(obs< -1e-9).sum()))
    return pd.DataFrame(rows)


def plots(m,st):
    fig,ax = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for j,key in enumerate(("joint","guard")):
        sub = st[st.reference==key]
        for k,name in enumerate(NAMES[2:6]):
            g = sub[sub.method==name].sort_values("window")
            pos = np.arange(3)+(k-1.5)*.16
            ax[j].hlines(pos,g.lo,g.hi,color=COLORS[k+2],lw=1.7)
            ax[j].scatter(g.delta_pp,pos,c=COLORS[k+2],s=30,label=LABELS[k+2])
        ax[j].axvline(0,color="#222832",ls="--",lw=.9)
        ax[j].set_yticks(range(3),["4 queries","8 queries","16 queries"])
        ax[j].invert_yaxis()
        ax[j].set_title("Relative to "+("EXP-25 Joint" if not j else "immediate Guard"),loc="left")
        ax[j].set_xlabel("Recall@1 change (pp)")
        ax[j].grid(axis="x",alpha=.2)
        ax[j].spines[["top","right"]].set_visible(False)
    bounds = [a.get_xlim() for a in ax]
    for a in ax:
        a.set_xlim(min(v[0] for v in bounds),max(v[1] for v in bounds))
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("EXP-26    /    Paired 95% replay intervals    •    Positive values favor the new policy")
    fig.savefig(OUT/"contrasts.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    for j,w in enumerate(W):
        sub = m[(m.scope=="all")&(m.interval==20)&(m.budget>0)&(m.window==w)]
        for i,name in enumerate(NAMES[:-1]):
            g = sub[sub.method==name].sort_values("budget")
            axes[j].plot(g.budget,g.local_gap,color=COLORS[i],label=LABELS[i],
                         lw=1.6,marker="o",ms=3,ls="--" if i<2 else "-")
        axes[j].set_title(f"{w} queries",loc="left")
        axes[j].set_xticks(range(10,100,10))
        axes[j].set_xlabel("Full SALAD budget (%)")
        axes[j].spines[["top","right"]].set_visible(False)
        axes[j].grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Local Oracle gap (pp)")
    top = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(0,top)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=6,frameon=False)
    fig.suptitle("Local Oracle gap by budget    /    Layer 10    •    Ten scenes")
    fig.savefig(OUT/"budget.png",dpi=170)
    plt.close(fig)


def actions(table):
    z = pd.read_csv("results/exp22/queries.csv.gz")
    old = np.load("results/exp24/calls.npz")
    masks = {w:np.load(OUT/f"calls_{w}.npz") for w in W}
    rows = []
    for scene,df in z[z.depth==10].groupby("scene"):
        g = (df.full.to_numpy()==0).astype(int)-(df.early.to_numpy()==0)
        for row in table[(table.scene==scene)&(table.interval==20)].itertuples():
            w,b,k = row.window,row.budget,row.method
            take = masks[w][f"{scene}_{b}_{k}"]
            base = old[f"10_{scene}_{b}_2_confidence"]
            assert take.sum()==base.sum()==row.n*b//100
            add,drop = g[take&~base],g[base&~take]
            assert len(add)==len(drop)==row.swaps and (drop==1).sum()==row.harms
            assert np.isclose(row.vs_base,100*(add.sum()-drop.sum())/row.n)
            rows.append(dict(scene=scene,window=w,budget=b,method=k,swaps=len(add),
                add_correct=(add==1).sum(),add_harm=(add==-1).sum(),
                drop_correct=(drop==-1).sum(),drop_harm=(drop==1).sum()))
    data = pd.DataFrame(rows)
    data.to_csv(OUT/"edits.csv",index=False)
    pooled = data.groupby(["window","method"]).sum(numeric_only=True).drop(columns="budget")
    pooled["add_rate"] = 100*pooled.add_correct/pooled.swaps
    pooled["harm_rate"] = 100*pooled.drop_harm/pooled.swaps
    pooled.to_csv(OUT/"actions.csv")


def main():
    s,m = (pd.concat([pd.read_csv(OUT/f"{prefix}_{w}.csv") for w in W],ignore_index=True)
           for prefix in ("cells","macro"))
    assert len(s)==3780 and len(m)==840
    assert not s.duplicated(["scene","budget","window","interval","method"]).any()
    assert (s.swaps<=s.cap).all() and s.vs_base.min()>=-2-1e-9
    assert (s.p95_ms>=s.p50_ms).all() and (s.mean_ms>0).all()
    ref = pd.read_csv("results/exp25/summary.csv")
    z = s[s.method.isin(["joint","local_oracle","guard"])].copy()
    z.loc[z.method=="guard","window"] = 1
    both = z.merge(ref,on=["method","window","interval","scene","budget"],validate="many_to_one")
    assert len(both)==1620
    for key in ("r1","risk","swaps","harm_rate","mean_ms","p95_ms"):
        for suff in ("","_lo","_hi"):
            col = key+suff
            np.testing.assert_allclose(both[col+"_x"],both[col+"_y"],atol=1e-8,equal_nan=True)
    s.to_csv(OUT/"summary.csv",index=False)
    m.to_csv(OUT/"macro.csv",index=False)
    sel = m[(m.scope=="all")&(m.budget==0)]
    sel.to_csv(OUT/"main.csv",index=False)
    st = stability()
    for name in ("guard","joint"):
        check = st[st.reference==name].merge(sel[sel.interval==20],on=["method","window"])
        np.testing.assert_allclose(check.delta_pp,check["vs_"+name],atol=1e-9)
    st.to_csv(OUT/"stability.csv",index=False)
    actions(s)
    plots(m,st)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(s),matched_rows=len(both),
        replicates=1000,worst_delta=s.groupby("method").vs_base.min().to_dict()),indent=2))


if __name__=="__main__":
    main()

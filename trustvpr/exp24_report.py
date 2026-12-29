"""EXP-24 output checks and exploratory window-length sensitivity."""
from .exp24 import (OUT, old, np, pd, json, prev, e, values, route, measure,
                    threadpool_limits, hashlib)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sensitivity():
    cfg = json.loads((OUT/"frozen.json").read_text())
    calls = np.load(OUT/"calls.npz")
    block = e.data()[322,10]
    block["KITTI"] = prev.prior.kitti()[0][10]
    block["Tokyo"] = prev.tokyo.load()[0][10]
    rows = []
    for scene in prev.SCENES:
        model = cfg["models"]["10_"+e.FAMILY.get(scene,"KITTI")]
        x,a,f = block[scene]
        n = len(a)
        g = (f==0).astype(int)-(a==0)
        r = a-f
        for b in e.B:
            prefix = f"10_{scene}_{b}_2_"
            base = calls[prefix+"confidence"]
            loss = np.where(base,f,a)
            val = values(x,model,b)
            for w in [4,8,16,32,64,96,n]:
                result = route(np.arange(n)[None],base[None],val,w)
                take = result["joint" if w<n else "offline_joint"]
                if w in [32,n]:
                    tag = "joint" if w==32 else "offline_joint"
                    np.testing.assert_array_equal(take[0],calls[prefix+tag])
                z = measure(take,base[None],g[None],r[None],loss[None],n//100)[:,0]
                row = dict(scene=scene,budget=b,window=w if w<n else 0,
                           r1=z[0],risk=z[1],swaps=z[2],correct=z[3],harm=z[4])
                for name in ["guard","safe_oracle"]:
                    ref = calls[prefix+name]
                    row["vs_"+name] = (take[0].astype(int)-ref)@g*100/n
                rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/"windows.csv",index=False)
    table = d.groupby("window").agg(dict(r1="mean",risk="mean",swaps="sum",correct="sum",
                                         harm="sum",vs_guard="mean",vs_safe_oracle="mean"))
    table["add_rate"] = 100*table.correct/table.swaps
    table["harm_rate"] = 100*table.harm/table.swaps
    table.to_csv(OUT/"window_means.csv")
    print(table.round(4).to_string())


def verify():
    s = pd.read_csv(OUT/"summary.csv")
    m = pd.read_csv(OUT/"macro.csv")
    assert len(s)==1890 and len(m)==210
    idx = ["depth","scene","budget","method"]
    assert not s.duplicated(idx).any() and s.groupby(idx[:-1]).size().eq(7).all()
    assert (s.gain_pp.abs()<=200*s.swaps/s.n+1e-10).all() and (s.swaps<=s.cap).all()
    p = pd.read_csv(old.OUT/"summary.csv")
    ref = p[(p.margin==2)&p.method.isin(["confidence","guard","safe_oracle"])]
    both = ref.merge(s,on=idx,validate="one_to_one")
    assert len(both)==810
    for name in ["r1","risk","gain_pp","swaps"]:
        for suffix in ["","_lo","_hi"]:
            col = name+suffix
            np.testing.assert_allclose(both[col+"_x"],both[col+"_y"],atol=1e-9)
    data = m[(m.depth==10)&(m.budget>0)]
    m[(m.depth==10)&(m.budget==0)].to_csv(OUT/"l10.csv",index=False)
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained",sharex=True)
    for ax,(col,title) in zip(axes.flat,[("gap_pp","Safe Oracle gap (pp)  ↓"),
                                         ("risk","Mean localization risk  ↓"),
                                         ("add_rate","Additional calls correcting errors (%)  ↑"),
                                         ("harm_rate","Revoked calls losing corrections (%)  ↓")]):
        for key,name,color,marker in [("guard","Guard","#475873","o"),
                                       ("joint","Joint / 32","#bf4e16","s"),
                                       ("offline_joint","Joint / full stream","#007669","^")]:
            d = data[data.method==key].sort_values("budget")
            ax.plot(d.budget,d[col],color=color,marker=marker,label=name,lw=1.7,ms=4)
            ax.fill_between(d.budget.to_numpy(),d[col+"_lo"].to_numpy(),d[col+"_hi"].to_numpy(),
                            color=color,alpha=.09)
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_xticks(e.B)
    for ax in axes[1]:
        ax.set_xlabel("Full SALAD budget (%)")
    axes[0,0].legend(fontsize=8,frameon=False,ncol=3,loc="lower left")
    axes[0,0].set_ylim(bottom=0)
    fig.suptitle("EXP-24    /    Layer 10     •     Ten scenes     •     95% paired replay intervals",fontsize=14)
    fig.savefig(OUT/"budget.png",dpi=160)
    plt.close(fig)
    (OUT/"audit.json").write_text(json.dumps(dict(cells=len(s),matched_exp23=len(both),
        max_worst_bound_pp=float((200*s.swaps/s.n).max()),replays=e.REPS,
        frozen=hashlib.sha256((OUT/"frozen.json").read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        sensitivity()
        verify()

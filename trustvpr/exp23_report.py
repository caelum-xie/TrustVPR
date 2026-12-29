"""Build the EXP-23 budget figure, swap diagnostics and interval table."""
from .exp23 import OUT, SOURCE, np, pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    m = pd.read_csv(OUT/"macro.csv")
    s = pd.read_csv(OUT/"summary.csv")
    masks = np.load(OUT/"calls.npz")
    z = pd.read_csv(SOURCE/"queries.csv.gz")
    assert len(s)==len(masks.files)==5670
    assert not s.duplicated(["depth","scene","budget","margin","method"]).any()
    checks = []
    for (depth, scene), group in z.groupby(["depth","scene"]):
        g = (group.full.to_numpy()==0).astype(int)-(group.early.to_numpy()==0)
        for row in s[(s.depth==depth)&(s.scene==scene)].itertuples():
            key = f"{depth}_{scene}_{row.budget}_{format(row.margin,'g')}_"
            base = masks[key+"confidence"]
            call = masks[key+row.method]
            a = g[call & ~base]
            d = -g[base & ~call]
            assert len(a)==len(d)==row.swaps
            assert np.isclose((a.sum()+d.sum())*100/len(g),row.gain_pp)
            info = dict(depth=depth,scene=scene,budget=row.budget,margin=row.margin,method=row.method)
            for name,x in (("add",a),("drop",d)):
                for effect,v in (("helps",1),("neutral",0),("hurts",-1)):
                    info[name+"_"+effect] = int((x==v).sum())
            checks.append(info)
    pd.DataFrame(checks).to_csv(OUT/"edits.csv",index=False)
    t = m[(m.depth==10)&(m.scope=="scenes")]
    top = t[t.budget==0].copy()
    for col in ("swaps","swaps_lo","swaps_hi"):
        top[col] = (top[col]*90).round(3)
    top.rename(columns={c:c.replace("swaps","total_swaps") for c in top if c.startswith("swaps")}).to_csv(OUT/"l10.csv",index=False)
    fig, axes = plt.subplots(2,2,figsize=(11,6.7),sharex=True,layout="constrained")
    for j, margin in enumerate([1,2]):
        for method, name, color, marker in [
                ("safe_oracle","Safe Oracle","#007967","o"),
                ("guard","Online Guard","#214c9f","s"),
                ("joint_guard","Joint Guard","#8257a4","^"),
                ("offline_pair","Offline Pair","#cc5918","D")]:
            part = t[(t.margin==margin)&(t.budget>0)&(t.method==method)].sort_values("budget")
            for i, col in enumerate(["gain_pp","risk_change"]):
                ax = axes[i,j]
                ax.plot(part.budget,part[col],color=color,lw=1.6,ms=4,marker=marker,label=name)
                ax.fill_between(part.budget.to_numpy(),part[col+"_lo"].to_numpy(),
                                part[col+"_hi"].to_numpy(),color=color,alpha=.10)
        axes[0,j].set_title(f"Maximum recall loss  {margin} pp",loc="left",weight="bold")
        axes[1,j].set_xlabel("Full SALAD budget (%)")
        for ax in axes[:,j]:
            ax.axhline(0,color="#555555",lw=.8,ls="--")
            ax.set_xticks(range(10,100,10))
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.15)
    for pair in axes:
        lim = [ax.get_ylim() for ax in pair]
        for ax in pair:
            ax.set_ylim(min(v[0] for v in lim),max(v[1] for v in lim))
    axes[0,0].set_ylabel("Recall@1 change (pp)  ↑")
    axes[1,0].set_ylabel("Mean risk change  ↓")
    fig.suptitle("EXP-23   /   Layer 10     •     Change vs. confidence     •     95% paired intervals",fontsize=14)
    axes[0,0].legend(frameon=False,fontsize=9,ncol=2,loc="upper left")
    fig.savefig(OUT/"budget.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()

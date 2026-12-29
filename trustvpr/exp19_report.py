"""Paired contrasts for the crossed design and matched training comparisons."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp19 import *


def contrasts(m):
    samples = np.load(OUT/"paired_samples.npz")
    def compare(a,b,info):
        row = dict(info)
        for j,col in enumerate(MET[:3]):
            ci(row,col,a[j]-b[j])
        rows.append(row)

    rows = []
    for g in GATES:
        f = m[(m.study=="factor")&(m.gate==g)]
        for axis in ("input","head_training","gate_training"):
            other = [a for a in ("input","head_training","gate_training") if a!=axis]
            diffs = []
            for key,z in f.groupby(other):
                a,b = [samples[str(z.index[z[axis]==r][0])] for r in (322,140)]
                compare(a,b,dict(gate=g,factor=axis,**dict(zip(other,key))))
                diffs.append(a-b)
            compare(np.mean(diffs,0),np.zeros_like(a),dict(gate=g,factor=axis,average=True))
    pd.DataFrame(rows).to_csv(OUT/"effects.csv",index=False)
    rows = []
    for (k,g),f in m[m.study=="train"].groupby(["depth","gate"]):
        orig = samples[str(f.index[(f.supervision=="original")&~f.fallback][0])]
        for i,z in f.iterrows():
            info = dict(depth=k,gate=g,supervision=z.supervision,fallback=z.fallback)
            compare(samples[str(i)],orig,dict(**info,reference="original"))
            if z.fallback:
                before = samples[str(f.index[(f.supervision==z.supervision)&~f.fallback][0])]
                compare(samples[str(i)],before,dict(**info,reference="no_fallback"))
    pd.DataFrame(rows).to_csv(OUT/"improvements.csv",index=False)


def check(d):
    models = json.loads((OUT/"models.json").read_text())
    for key,m in models.items():
        if "_multi_" in key:
            fam = key.split("_")[-1]
            assert set(m["external"])=={s for s in N if FAMILY[s] not in ("NL",fam)}
    assert len(d)==6048 and d.groupby(["scene","budget"]).rate.nunique().max()==1
    assert d.valid_boot.min()==REPS
    calls = np.load(OUT/"calls.npz")
    for j,f in d.groupby("run"):
        assert np.array_equal(calls[str(j)].sum(1),N[f.scene.iloc[0]]*np.array(B)//100)
    a = d[(d.study=="factor")&(d.input==322)&(d.head_training==322)&(d.gate_training==322)]
    b = d[(d.study=="train")&(d.depth==10)&(d.supervision=="original")&~d.fallback]
    np.testing.assert_allclose(a[list(MET)],b[list(MET)])
    r = pd.read_csv(OUT/"reproduction.csv")
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(d),streams=len(calls.files),quota_verified=True,
        external_holdout_verified=True,bootstrap_reps=REPS,matched_paths=int(r.n.sum()),
        changed_calls=int(r.changed_calls.sum()),changed_predictions=int(r.changed_predictions.sum()),
        same_branch_differences=int(r.path_prediction_errors.sum())),indent=2))


def plots(m,d):
    names = ["Confidence","Net gain","Multi-objective"]
    colors = ["#384660","#bd5325","#00796c"]
    fig,ax = plt.subplots(1,2,figsize=(13,4.8),layout="constrained")
    f = m[m.study=="factor"]
    for g,c,label in zip(GATES,colors,names):
        t = f[f.gate==g]
        for i,z in enumerate([t.iloc[0],t.iloc[4],t.iloc[6],t.iloc[7]]):
            ax[0].errorbar(i,z.r1,yerr=[[z.r1-z.r1_lo],[z.r1_hi-z.r1]],color=c,capsize=3)
        ax[0].plot(range(4),t.iloc[[0,4,6,7]].r1,marker="o",label=label,color=c)
    ax[0].set_xticks(range(4),["140 baseline","322 input","+ 322 head","+ 322 gate"])
    ax[0].set_ylabel("Recall@1 (%)")
    ax[0].legend(frameon=False,fontsize=9,ncol=3)
    ax[0].set_title("A    L10 controlled swaps",loc="left",weight="bold")
    z = m[(m.study=="train")&(m.depth==10)&(m.gate!="confidence")]
    for j,(_,q) in enumerate(z.groupby(["gate","fallback"],sort=False)):
        y = np.arange(4)+.16*(j-1.5)
        c = colors[1+j//2]
        ax[1].errorbar(q.vs_conf_r1,y,xerr=[q.vs_conf_r1-q.vs_conf_r1_lo,q.vs_conf_r1_hi-q.vs_conf_r1],
                       fmt="o" if j%2==0 else "s",color=c,mfc=c if j%2==0 else "white",capsize=2)
    ax[1].axvline(0,color="gray",ls=":")
    ax[1].set_yticks(range(4),["Original","Stop downweight","Segment balance","Multi-domain"])
    ax[1].invert_yaxis()
    ax[1].set_xlabel("Recall@1 difference vs matched confidence (pp)")
    ax[1].set_title("B    L10 ranking   /   open squares use fallback",loc="left",weight="bold")
    for a in ax:
        a.grid(alpha=.15)
    fig.savefig(OUT/"diagnosis.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(14,4.7),layout="constrained")
    z = d[(d.study=="train")&(d.depth==10)&(d.budget!=0)]
    for mode,g,fb,c,label in [("original","confidence",False,colors[0],"Original confidence"),
                             ("original","within_gain",False,colors[1],"Original gain"),
                             ("multi","within_gain",False,"#486ab0","Multi-domain gain"),
                             ("multi","within_multi",False,colors[2],"Multi-domain multi-objective"),
                             ("multi","within_multi",True,"#8e508c","Multi-domain + fallback")]:
        q = z[(z.supervision==mode)&(z.gate==g)&(z.fallback==fb)]
        for a,col,title in zip(axes,["r1","risk","miss_rate"],["Recall@1 (%)","Mean localization risk","Missed corrections (%)"]):
            a.plot(q.budget,q[col],color=c,marker=".",ls="--" if fb else "-",label=label)
            a.set_title(title,loc="left",weight="bold")
            a.set_xticks(B)
            a.grid(alpha=.15)
    fig.supxlabel("Full SALAD budget (%)    /    L10, eight scenes")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncol=5,frameon=False,fontsize=9)
    fig.savefig(OUT/"budgets.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    d = pd.read_csv(OUT/"summary.csv")
    check(d)
    t = pd.read_csv(OUT/"macro.csv")
    m = t[t.budget==0].reset_index(drop=True)
    contrasts(m)
    plots(m,t)

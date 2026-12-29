"""Validate every route and plot budget and reliability summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp20_eval import *
from .exp20_model import e

NAMES = ["Confidence","Raw gain","Balanced","Hard resampling","Calibrated","Learned fallback"]
COLORS = ["#192937","#176fc1","#a86b09","#c24749","#8352ac","#00836c"]


def audit():
    q = pd.read_csv(OUT/"queries.csv.gz",float_precision="round_trip")
    summary = pd.read_csv(OUT/"summary.csv")
    frozen = json.loads((OUT/"frozen.json").read_text())
    for file,h in frozen["sources_sha256"].items():
        source = OUT/"initial_fetch.py.txt" if file=="exp20_fetch.py" else e.Path(__file__).parent/file
        assert digest(source)==h
    for key,model in frozen["models"].items():
        target = key.split("_")[1]
        assert set(model["sources"])=={"NL_train"}|{s for s in e.N if e.FAMILY[s] not in ("NL",target)}
    calls = np.load(OUT/"calls.npz")
    assert len(q)==3*(2081+335)
    assert len(summary)==1620
    assert len(calls.files)==162
    for (scene,k),df in q.groupby(["scene","depth"]):
        np.testing.assert_array_equal(df.i,np.arange(len(df)))
        assert not (df.correction&df.harm).any()
        assert np.allclose(df.learned_rank,np.where(df.fallback,df.confidence_rank,df.calibrated_rank))
        for method in METHODS:
            actual = calls[f"{scene}_{k}_{method}"]
            np.testing.assert_array_equal(actual,e.route(df[method+"_rank"].values))
            view = summary[(summary.depth==k)&(summary.scene==scene)&(summary.method==method)&(summary.budget>0)]
            err = np.where(actual,df.full_risk.values,df.early_risk.values)
            np.testing.assert_allclose(view.r1,100*(err==0).mean(1))
            np.testing.assert_allclose(view.risk,err.mean(1))
            np.testing.assert_allclose(view.miss_pp,100*((~actual)&df.correction.values.astype(bool)).mean(1))
    report = dict(sha256=LOCK,scenes=9,queries=2416,settings=int((summary.budget>0).sum()),
                  decisions=int(summary[summary.budget>0].n.sum()),quota_verified=True,source_holdout=True,
                  fallback_verified=True,metrics_replayed=True)
    (OUT/"audit.json").write_text(json.dumps(report,indent=2))
    print(report)


def plots():
    m = pd.read_csv(OUT/"macro.csv")
    c = pd.read_csv(OUT/"calibration_macro.csv")
    fig,axs = plt.subplots(2,3,figsize=(13,7.3),layout="constrained")
    for i,scope in enumerate(("eight","independent")):
        for method,label,color in zip(METHODS,NAMES,COLORS):
            d = m[(m.depth==10)&(m.scope==scope)&(m.method==method)&(m.budget>0)]
            for ax,col,title in zip(axs[i],["r1","risk","miss_rate"],["Recall@1 (%)","Mean risk","Missed corrections (%)"]):
                ax.plot(d.budget,d[col],color=color,label=label,marker=".",ls="--" if method=="learned" else "-")
                ax.set_xticks(e.B)
                ax.grid(alpha=.16)
                if i==0:
                    ax.set_title(title,weight="bold",loc="left")
        axs[i,0].set_ylabel(["Eight scenes","KITTI 00"][i],weight="bold")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=6,frameon=False)
    fig.supxlabel("Full SALAD budget (%)   /   GeM layer 10")
    fig.savefig(OUT/"budgets.png",dpi=165)
    plt.close(fig)
    fig,axs = plt.subplots(1,3,figsize=(13,4.8),layout="constrained")
    for i,scope in enumerate(SCOPE):
        d = m[(m.depth==10)&(m.budget==0)&(m.scope==scope)].set_index("method").loc[list(METHODS[1:])]
        ax = axs[i]
        for j,(_,r) in enumerate(d.iterrows()):
            ax.plot([r.delta_r1_lo,r.delta_r1_hi],[j,j],color=COLORS[j+1],lw=2)
            ax.scatter(r.delta_r1,j,color=COLORS[j+1])
        ax.axvline(0,color="#53606b",ls=":")
        ax.set_yticks(range(5),NAMES[1:] if i==0 else [""]*5)
        ax.invert_yaxis()
        ax.set_title(["Eight scenes","Six external scenes","KITTI 00"][i],weight="bold",loc="left")
        ax.grid(alpha=.13)
    fig.supxlabel("Recall@1 difference vs confidence (pp)   /   Nine-budget mean and paired 95% intervals")
    fig.savefig(OUT/"paired.png",dpi=170)
    plt.close(fig)
    fig,axs = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for ax,event in zip(axs,EVENT):
        for j,scope in enumerate(["eight","independent"]):
            d = c[(c.depth==10)&(c.scope==scope)&(c.event==event)].set_index("method").loc[list(METHODS[1:5])]
            ax.bar(np.arange(4)+.36*(j-.5),d.ece,.35,label=["Eight scenes","KITTI 00"][j],
                   color=["#38659c","#06826c"][j])
            ax.vlines(np.arange(4)+.36*(j-.5),d.ece_lo,d.ece_hi,color="black",lw=1)
        ax.set_xticks(range(4),["Raw","Balanced","Hard","Calibrated"])
        ax.set_title("Correction" if event=="correct" else "Harm",loc="left",weight="bold")
        ax.grid(axis="y",alpha=.15)
    axs[0].set_ylabel("Expected calibration error (10 bins)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
    fig.savefig(OUT/"calibration.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    audit()
    plots()

"""Independent replay audit, ordering check, stream sensitivity and figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp21_eval import *
from .exp21_model import priority
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

LABELS=["Confidence","Raw gain","Temperature","Positive Platt","Isotonic","Pairwise","Budget","Hard","Budget + hard"]
COLORS=["#212e41","#427eb1","#9259ab","#007c68","#c77a25","#226baf","#148778","#9259ab","#be4e36"]


def audit():
    df=pd.read_csv(OUT/"summary.csv")
    q=pd.read_csv(OUT/"queries.csv.gz",float_precision="round_trip")
    prev=pd.read_csv(m.OUT/"summary.csv")
    routes=np.load(OUT/"calls.npz")
    old=np.load(m.OUT/"calls.npz")
    scores=np.load(OUT/"scores.npz")
    assert len(df)==2700 and len(routes.files)==270
    rank_rows=[]
    for (k,s),z in q.groupby(["depth","scene"]):
        a,b=z["first"].values,z.full.values
        gain=z.correct.values-z.harm.values
        for method in METHODS:
            key=f"{k}_{s}_{method}"
            mask=routes[key]
            score=scores[key]
            tab=df[(df.depth==k)&(df.scene==s)&(df.method==method)&(df.budget>0)]
            if method=="confidence" and s!="Tokyo":
                np.testing.assert_array_equal(mask,old[f"{s}_{k}_confidence"])
            np.testing.assert_array_equal(mask.sum(1),np.array(e.B)*len(z)//100)
            err=np.where(mask,b,a)
            np.testing.assert_allclose(100*(err==0).mean(1),tab.r1)
            np.testing.assert_allclose(err.mean(1),tab.risk)
            np.testing.assert_allclose(100*(z.correct.values*(~mask)).mean(1),tab.miss_pp)
            if method in CAL:
                for col in ("correct","harm"):
                    idx=np.argsort(z[f"raw_{col}"].values)
                    assert np.all(np.diff(z[f"{method}_{col}"].values[idx])>=-1e-12)
            for j,budget in enumerate(e.B):
                val=ndcg_score((gain+1)[None,:],score[j][None,:],k=len(z)*budget//100)
                np.testing.assert_allclose(val,tab.ndcg.iloc[j],atol=1e-9)
                rank_rows.append(dict(depth=k,scene=s,method=method,budget=budget,
                           unique=len(np.unique(score[j])),
                           rho=spearmanr(gain,score[j]).statistic if np.ptp(score[j]) and np.ptp(gain) else np.nan))
    pd.DataFrame(rank_rows).to_csv(OUT/"rank.csv",index=False)
    stat=dict(scenes=q.scene.nunique(),queries=len(q)//3,settings=int((df.budget>0).sum()),
              decisions=int(df[df.budget>0].n.sum()),frozen=tokyo.LOCK,original_confidence_replayed=True,
              checks=["source exclusion","quota","marginal monotonicity","paired predictions","NDCG vs sklearn"],
              min_valid_miss_reps=int(df.valid_miss_reps.min()))
    (OUT/"audit.json").write_text(json.dumps(stat,indent=2))
    print(stat)


def sensitivity():
    # Score every method on identical permutations. The primary replay stays unchanged.
    data,_=tokyo.load()
    bank=e.data()
    models=json.loads((OUT/"frozen.json").read_text())["models"]
    old=json.loads((m.OUT/"frozen.json").read_text())["models"]
    rows=[]
    for k in m.DEPTHS:
        x,a,b=data[k]
        v=np.vstack([bank[322,k][s][0] for s in e.VAL])
        key=f"{k}_KITTI"
        rng=np.random.default_rng(2142)
        ix=np.stack([rng.permutation(len(a)) for _ in range(200)])
        for method,series,_ in predict(x,v,old[key],models[key]):
            results=[]
            for budget,(_,r) in zip(e.B,series):
                mask=e.decisions(r[ix],budget,True)
                assert np.all(mask.sum(1)==len(a)*budget//100)
                err=np.where(mask,b[ix],a[ix])
                results.append(100*(err==0).mean(1))
            avg=np.mean(results,axis=0)
            if method=="confidence":
                base=avg
            delta=avg-base
            rows.append(dict(depth=k,method=method,avg=avg.mean(),delta=delta.mean(),
                             p025=np.percentile(delta,2.5),p975=np.percentile(delta,97.5),
                             wins=int((delta>1e-9).sum()),ties=int((abs(delta)<=1e-9).sum())))
    pd.DataFrame(rows).to_csv(OUT/"order.csv",index=False)


def plots():
    macro=pd.read_csv(OUT/"macro.csv")
    cal=pd.read_csv(OUT/"calibration_macro.csv")
    fig,axs=plt.subplots(2,3,figsize=(14,7.8),layout="constrained")
    for i,scope in enumerate(["nine","Tokyo"]):
        for j in (0,1,3,5,6,8):
            z=macro[(macro.scope==scope)&(macro.method==METHODS[j])&(macro.depth==10)&(macro.budget>0)]
            for ax,col,title in zip(axs[i],["r1","risk","miss_rate"],["Recall@1 (%)","Mean localization risk","Missed corrections (%)"]):
                ax.plot(z.budget,z[col],color=COLORS[j],label=LABELS[j],ls="--" if j in (1,6) else "-",marker=".",lw=1.6)
                ax.set_xticks(e.B)
                ax.grid(alpha=.14)
                if i==0:
                    ax.set_title(title,loc="left",weight="bold")
        axs[i,0].set_ylabel(["Nine scenes","Tokyo cross-view"][i],weight="bold")
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="outside upper center",ncol=6,frameon=False)
    fig.supxlabel("Full SALAD budget (%)    /    GeM layer 10")
    fig.savefig(OUT/"budget.png",dpi=160)
    plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for i,scope in enumerate(["nine","Tokyo"]):
        for j,metric in enumerate(["delta_r1","delta_ndcg"]):
            ax=axs[i,j]
            for t,method in enumerate(METHODS[1:]):
                r=macro[(macro.scope==scope)&(macro.depth==10)&(macro.budget==0)&(macro.method==method)].iloc[0]
                ax.plot([r[metric+"_lo"],r[metric+"_hi"]],[t,t],lw=1.9,color=COLORS[t+1])
                ax.scatter(r[metric],t,s=35,color=COLORS[t+1])
            ax.set_yticks(range(8),LABELS[1:] if j==0 else [""]*8)
            ax.invert_yaxis()
            ax.axvline(0,ls=":",color="#515151")
            ax.grid(alpha=.15)
            ax.margins(y=.1)
            if i==0:
                ax.set_title(["Recall@1 difference (pp)","NDCG difference"][j],loc="left",weight="bold")
        axs[i,0].set_ylabel(["Nine scenes","Tokyo cross-view"][i],weight="bold")
    fig.supxlabel("Change vs confidence    /    L10, nine-budget mean and paired 95% intervals")
    fig.savefig(OUT/"paired.png",dpi=165)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for j,event in enumerate(prior.EVENT):
        ax=axs[j]
        for i,scope in enumerate(["nine","Tokyo"]):
            z=cal[(cal.depth==10)&(cal.scope==scope)&(cal.event==event)].set_index("method").loc[list(CAL)]
            x=np.arange(4)+.36*(i-.5)
            ax.bar(x,z.ece,.34,label=["Nine scenes","Tokyo cross-view"][i],color=["#335b91","#078776"][i])
            ax.vlines(x,z.ece_lo,z.ece_hi,lw=1,color="black")
        ax.set_xticks(np.arange(4),LABELS[1:5])
        ax.set_title(["Correction probability","Harm probability"][j],loc="left",weight="bold")
        ax.grid(axis="y",alpha=.13)
    axs[0].set_ylabel("ECE (10 bins)")
    fig.legend(*axs[0].get_legend_handles_labels(),loc="outside upper center",ncol=2,frameon=False)
    fig.savefig(OUT/"calibration.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        audit()
        sensitivity()
        plots()

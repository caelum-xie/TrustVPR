"""Unblinded diagnostics on already logged decisions, never used by the controller."""
from .exp33 import OUT,pd,np,prev
from .exp29_report import plt


def main():
    s=pd.read_csv(OUT/"proposals.csv")
    keys=["scope","ranker","window","budget","add","drop"]
    grouped={k:q.set_index(keys).sort_index() for k,q in s.groupby("policy")}
    raw,base=grouped["original"],grouped["fallback"]
    for v in grouped.values():assert raw.index.equals(v.index) and v.index.is_unique
    raw=raw.copy()
    raw["alarm"]=np.maximum(raw.feature_drift,raw.probability_drift)>1
    y=np.eye(3)[np.sign(raw.gain).astype(int)+1]
    loss=lambda v:((v[["neg","zero","pos"]].values-y)**2).sum(1)
    raw["brier_delta"]=loss(base)-loss(raw)
    raw["trusted"]=~base.fallback
    for policy,q in grouped.items():
        raw[policy+"_changed"]=q["take"]!=base["take"]
    records=[]
    for rank,x in raw.reset_index().groupby("ranker"):
        for scope,g in [("all",x),*x.groupby("scope")]:
            for (trusted,alarm),t in g.groupby(["trusted","alarm"]):
                records.append(dict(scope=scope,ranker=rank,trusted=trusted,alarm=alarm,n=len(t),
                    positive=(t.gain>0).mean(),negative=(t.gain<0).mean(),mean_gain=t.gain.mean(),
                    fixed_minus_raw_brier=t.brier_delta.mean(),dynamic_changed=t.dynamic_changed.sum(),
                    fusion_changed=t.fusion_changed.sum()))
    pd.DataFrame(records).to_csv(OUT/"drift_diagnostics.csv",index=False)
    m=pd.read_csv(OUT/"metrics.csv")
    d=pd.read_csv(OUT/"contrasts.csv")
    scenes=list(prev.SCENES)
    fig,axes=plt.subplots(1,3,figsize=(13,5.7),layout="constrained")
    y=np.arange(len(scenes))
    for j,ax in enumerate(axes):
        if j==0:
            q=m[(m.window==0)&(m.budget==0)&(m.ranker=="tree")&(m.policy=="original")].set_index("scope").loc[scenes]
            for i,(k,l) in enumerate([("feature","Features"),("probability","Probabilities")]):
                ax.barh(y+.33*(i-.5),q[k+"_alarm_pct"],height=.3,color=["#386479","#70b1b0"][i],label=l)
            ax.set_title("Tree proposal alerts (%)",loc="left")
            ax.set_yticks(y,scenes)
            ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.07),ncol=2,fontsize=9)
        else:
            a=d[(d.reference=="original")&(d.window==0)&(d.budget==0)&(d.ranker==["tree","rank"][j-1])]
            ax.axvline(0,color="#74818b",ls="--",lw=1)
            for i,(k,l) in enumerate([("fallback","Fixed"),("dynamic","Dynamic"),("fusion","Fusion")]):
                q=a[a.policy==k].set_index("scope").loc[scenes]
                pos=y+.24*(i-1)
                color=["#737483","#177769","#c35824"][i]
                ax.hlines(pos,q.r1_lo,q.r1_hi,color=color,lw=1.6)
                ax.scatter(q.r1,pos,color=color,s=18,label=l)
            ax.set_yticks(y,[])
            ax.set_title(["Tree","Learned ranking"][j-1]+"  /  Δ R@1 (pp)",loc="left")
            ax.set_xlim(-.55,.55)
            ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.07),ncol=3,fontsize=9)
        ax.set_ylim(len(y)-.45,-.55)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"drift.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":main()

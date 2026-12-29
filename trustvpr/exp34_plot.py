"""Changes in executed exchanges relative to the two EXP-33 baselines."""
from .exp34 import OUT,pd,np,POL
from .exp29_report import plt


def main():
    s=pd.read_csv(OUT/"proposals.csv")
    keys=["scope","ranker","window","budget","add","drop"]
    groups={k:q.set_index(keys).sort_index() for k,q in s.groupby("policy")}
    log=[]
    for ref in ("dynamic","fusion","original"):
        a=groups[ref]
        for name,q in groups.items():
            assert a.index.equals(q.index) and a.index.is_unique
            v=q.reset_index()
            v["toggle"]=q["take"].astype(int).values-a["take"].astype(int).values
            v["flip"]=(v.score>0)!=(v.raw_score>0)
            for rank,h in v.groupby("ranker"):
                for scope,z in [("all",h),*h.groupby("scope")]:
                    log.append(dict(reference=ref,policy=name,scope=scope,ranker=rank,
                        total=len(z),nonzero_weight=(z.alpha>0).sum(),decisions_changed=z.flip.sum(),
                        added=(z.toggle==1).sum(),skipped=(z.toggle==-1).sum(),
                        wins_delta=z.toggle@(z.gain>0).astype(int),harms_delta=z.toggle@(z.gain<0).astype(int),
                        net_hits=z.toggle@z.gain,risk_saved=z.toggle@z.saved))
    pd.DataFrame(log).to_csv(OUT/"execution_changes.csv",index=False)
    d=pd.read_csv(OUT/"contrasts.csv")
    d=d[(d.reference=="dynamic")&(d.window==0)&(d.budget==0)]
    labels=["Tokyo","KITTI","legacy","all"]
    fig,axes=plt.subplots(2,2,figsize=(11.5,6.8),layout="constrained")
    for i,rank in enumerate(["tree","rank"]):
        for j,key in enumerate(["r1","harms"]):
            ax=axes[i,j]
            ax.axvline(0,ls="--",lw=1,color="#728293")
            for h,(name,title,color) in enumerate([("loss","Brier loss","#B86A25"),
                      ("gain","Swap utility","#116F7B"),("lcb","Lower bound","#6E599C")]):
                z=d[(d.ranker==rank)&(d.policy==name)].set_index("scope").loc[labels]
                y=np.arange(4)+(h-1)*.22
                ax.hlines(y,z[key+"_lo"],z[key+"_hi"],color=color,lw=1.8)
                ax.scatter(z[key],y,s=20,color=color,label=title)
            ax.set_yticks(range(4),["Tokyo","KITTI","Other eight","All scenes"])
            ax.invert_yaxis()
            ax.grid(axis="x",alpha=.15)
            if i==0:ax.set_title(["Recall@1 change (pp)","Change in harmful swaps"][j],loc="left")
            if j==0:ax.set_ylabel(["Tree","Learned ranking"][i],weight="bold")
            ax.spines[["right","top"]].set_visible(False)
    fig.suptitle("Paired changes vs dynamic fallback  /  95% intervals",weight="bold")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":main()

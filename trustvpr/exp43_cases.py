"""Explain veto outcomes and disagreement on matched search prefixes."""
import pandas as pd
import numpy as np
from .exp43 import OUT
from .exp43_report import plt


def main():
    q=pd.read_csv(OUT/"queries.csv")
    keys=["scene","i","budget"]
    g=q[(q.method=="guard")&q.changed].copy()
    for m in ("fixed8","spatial"):
        v=q[q.method==m][keys+["chosen_rank","risk"]].rename(columns={"chosen_rank":m+"_rank","risk":m+"_risk"})
        g=g.merge(v,on=keys,validate="1:1")
    assert (g.chosen_rank==1).all()
    g["outcome"]=np.select([g.saved_harm,g.lost_fix&(g.spatial_risk==0),g.lost_fix,
                            g.hit&(g.spatial_risk>0),~g.hit&(g.spatial_risk==0)],
                           ["prevented_harm","two_valid_winners","blocked_fix","protected_vs_spatial","missed_spatial_fix"],
                            default="unchanged_hit")
    evidence=pd.read_csv(OUT/"spatial.csv")
    for prefix,key in [("first","chosen_rank"),("proposed","fixed8_rank")]:
        cols=["coverage","entropy","p90_px","repeat","matches","F"]
        data=evidence[["scene","i","rank"]+cols].rename(columns={**{k:prefix+"_"+k for k in cols},"rank":key})
        g=g.merge(data,on=["scene","i",key],validate="m:1",how="left")
        assert g[prefix+"_F"].notna().all()
    g.to_csv(OUT/"vetoes.csv",index=False)
    cases=g[(g.budget==70)&(g.saved_harm|g.lost_fix)].sort_values(["outcome","scene","i"])
    print(cases[["scene","i","outcome","base_risk","fixed8_rank","spatial_rank","spatial_risk"]].to_string(index=False))
    labels=[f"{s}  {i}" for s,i in zip(cases.scene,cases.i)]
    y=np.arange(len(labels))
    fig,axes=plt.subplots(1,4,figsize=(13.5,5.5),layout="constrained",sharey=True)
    for ax,k,title in zip(axes,["coverage","entropy","p90_px","repeat"],["Hull fraction","Normalized entropy","P90 Sampson distance (px)","Repeated patch fraction"]):
        a=cases["first_"+k].to_numpy()
        b=cases["proposed_"+k].to_numpy()
        ax.hlines(y,a,b,color="#939fad",lw=1.4)
        ax.scatter(a,y,marker="o",color="#566178",label="SALAD top 1")
        ax.scatter(b,y,marker="D",color="#007c74",label="Fixed 8 proposal")
        ax.set_title(title,size=11,weight="bold")
        ax.grid(axis="x",alpha=.15)
        ax.set_yticks(y,labels)
        ax.spines[["right","top"]].set_visible(False)
    for label,saved in zip(axes[0].get_yticklabels(),cases.saved_harm):
        label.set_color("#00726d" if saved else "#a34f2e")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2)
    fig.suptitle("70% budget   |   Vetoes that changed correctness    •    Rust: blocked fix    /    Teal: prevented harm")
    fig.savefig(OUT/"vetoes.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    main()

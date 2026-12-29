"""Paired change by domain and score band."""
from .exp31_report import plt,OUT,pd,np,prev
def plot():
    z=pd.read_csv(OUT/"calibration_delta.csv")
    d=pd.read_csv(OUT/"contrasts.csv")
    b=pd.read_csv(OUT/"boundary.csv")
    fig,axes=plt.subplots(1,3,figsize=(13,5.6),layout="constrained")
    labels=list(prev.SCENES)+["independent","all"]
    for j,(t,col,title) in enumerate([(z,"macro_ece","Calibration error change"),
                        (d[d.reference.eq("original")&d.policy.eq("joint")],"r1","Joint vs original R@1 (pp)"),
                        (b[b.scope.eq("all")],"gain","Mean hit change per proposal")]):
        ax=axes[j]
        ax.axvline(0,color="#86959f",lw=1,ls="--")
        for i,(rank,color) in enumerate([("tree","#166585"),("rank","#b9532d")]):
            u=t[t.ranker.eq(rank)&t.window.eq(0)&t.budget.eq(0)]
            if j<2:
                u=u.set_index("scope").loc[labels]
                names=labels
            else:
                u=u.set_index("band").loc[["below","near_left","near_right","above"]]
                names=["< -0.05","[-0.05, 0]","(0, 0.05]","> 0.05"]
            y=np.arange(len(u))+(i-.5)*.28
            ax.hlines(y,u[col+"_lo"],u[col+"_hi"],color=color,lw=2)
            ax.scatter(u[col],y,s=23,color=color,label=["Tree","Learned ranking"][i])
        ax.set_yticks(range(len(u)),names)
        ax.invert_yaxis()
        ax.set_title(title,loc="left",fontsize=11)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"diagnosis.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":plot()

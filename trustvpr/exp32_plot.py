"""Paired differences versus uncalibrated decisions."""
from .exp32 import OUT,POL,pd,np
from .exp29_report import plt


def plot():
    d=pd.read_csv(OUT/"contrasts.csv")
    d=d[(d.window==0)&(d.budget==0)&(d.reference=="original")]
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    names=["All pairs","Screened pairs","Top-1","Full pipeline","Restricted","Fallback"]
    for i,scope in enumerate(["all","independent"]):
        for j,key in enumerate(["macro_ece","r1"]):
            ax=axes[i,j]
            ax.axvline(0,lw=1,color="#667680",ls="--")
            for h,rank in enumerate(["tree","rank"]):
                q=d[(d.scope==scope)&(d.ranker==rank)].set_index("policy").loc[POL[1:]]
                y=np.arange(len(q))+.27*(h-.5)
                c=["#136489","#bb552a"][h]
                ax.hlines(y,q[key+"_lo"],q[key+"_hi"],lw=2,color=c)
                ax.scatter(q[key],y,color=c,label=["Tree","Learned ranking"][h],s=24)
            ax.set_yticks(range(len(q)),names if j==0 else [])
            ax.invert_yaxis()
            if j==0:ax.set_ylabel(["All scenes","KITTI + Tokyo"][i],weight="bold")
            if i==0:ax.set_title(["Change in macro ECE (lower is better)","Change in Recall@1 (pp, higher is better)"][j],loc="left",fontsize=11)
            ax.grid(axis="x",alpha=.2)
            ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"comparison.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":plot()

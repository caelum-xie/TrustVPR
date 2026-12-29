"""Paired accuracy intervals and measured extra cost by method."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .exp36_report import OUT,pd,np

LABELS={"SIFT_RANSAC":"SIFT + RANSAC","SP_LG":"SuperPoint + LightGlue","SP_LG_RANSAC":"SuperPoint + LightGlue + RANSAC"}
COL=["#156888","#b05020"]


def main():
    df=pd.read_csv(OUT/"summary.csv")
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for ax,scope in zip(axes.ravel(),["macro","Tokyo","KITTI","GP3"]):
        ax.axvline(0,color="#94a2ac",ls="--",lw=1)
        for h,k in enumerate([5,10]):
            t=df[(df.scope==scope)&(df.k==k)].set_index("method").loc[list(LABELS)]
            y=np.arange(3)+.23*(h-.5)
            ax.hlines(y,t.gain_pp_lo,t.gain_pp_hi,color=COL[h],lw=2)
            ax.scatter(t.gain_pp,y,color=COL[h],label=f"Top-{k}",s=30)
        ax.set_yticks(range(3),list(LABELS.values()) if ax in axes[:,0] else [])
        ax.set_title("Ten scenes · equal weight" if scope=="macro" else scope,loc="left",weight="bold")
        ax.set_xlabel("Recall@1 change vs SALAD (pp)")
        ax.set_ylim(2.55,-.55)
        ax.grid(axis="x",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"paired.png",dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    for h,k in enumerate([5,10]):
        a=axes[h]
        m=df[(df.scope=="micro")&(df.k==k)].set_index("method").loc[list(LABELS)]
        x=np.arange(3)
        a.bar(x-.18,m.corrected,width=.36,color="#166f68",label="Corrected")
        a.bar(x+.18,m.harmed,width=.36,color="#b44c21",label="Broken")
        for bars in a.containers:a.bar_label(bars)
        a.set_title(f"Top-{k}  /  2,556 queries",loc="left")
        a.set_xticks(x,["SIFT + RANSAC","SP + LG","SP + LG + RANSAC"],fontsize=9)
        a.set_ylim(0,max(1,max(m.corrected.max(),m.harmed.max()))*1.17)
        a.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"flips.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":main()

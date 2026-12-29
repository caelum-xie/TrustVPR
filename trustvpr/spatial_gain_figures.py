"""EXP-13 budget curves and paired equal-call comparisons."""
import matplotlib.pyplot as plt
from .spatial_gain_report import OUT,read,B,GATES,POLICIES

COLORS = ("#395881","#b4561a","#00796d")
NAMES = ("Correctness","Net gain","Risk gain")


def main():
    rows = list(read("summary.csv"))
    pairs = list(read("paired.csv"))
    fig,axes = plt.subplots(2,4,figsize=(15,7.4))
    for panels,policy in zip(axes,POLICIES):
        for ax,key,title in zip(panels,("gap_pp","risk","severe","ms"),
                                ("Recall@1 gap (pp)","Mean risk","Severe errors (%)","CPU latency (ms)")):
            baseline = next(float(x[key]) for x in rows if x["gate"]=="salad" and x["scene"]=="all")
            ax.axhline(baseline,ls=":",color="black",label="Full SALAD")
            for g,c,name in zip(GATES,COLORS,NAMES):
                items = [v for v in rows if v["scene"]=="all" and v["policy"]==policy
                         and v["gate"]==g and v["budget"]!="mean"]
                assert [int(v["budget"]) for v in items]==list(B)
                ax.plot(B,[float(v[key]) for v in items],".-",label=name,color=c)
            ax.set(title=policy.title()+" / "+title,xlabel="Full budget (%)",xticks=B)
            ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(OUT/"budget.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(13,7.1))
    for panels,g,c,name in zip(axes,GATES[1:],COLORS[1:],NAMES[1:]):
        for ax,key,title in zip(panels,("r1","risk","severe"),("Recall@1 (pp)","Mean risk","Severe errors (pp)")):
            items = [x for x in pairs if x["scene"]=="all" and x["policy"]=="matched"
                     and x["gate"]==g and x["reference"]=="confidence" and x["budget"]!="mean"]
            ax.axhline(0,ls="--",color="#484848",lw=1)
            ax.plot(B,[float(x[key]) for x in items],".-",color=c)
            ax.fill_between(B,*[[float(x[key+s]) for x in items] for s in ("_lo","_hi")],alpha=.17,color=c)
            ax.set(title=name+" / "+title,xlabel="Exact full calls (%)",xticks=B)
            ax.grid(alpha=.2)
    fig.suptitle("Equal call counts  |  Difference from correctness gate with paired 95% intervals")
    fig.tight_layout()
    fig.savefig(OUT/"matched.png",dpi=155)


if __name__=="__main__":
    main()

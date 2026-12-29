"""EXP-08 plots. State boundaries are evaluation overlays only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/mixed")
POOLS = ("Nordland test","Gardens Point external")
COLORS = {"ABC":"#616b82","history":"#008379","three":"#c15217"}
LABELS = {"ABC":"Fixed ABC","history":"History vote","three":"Three-way"}
STATES = ["normal","variable","stop","jump","shuffle","resume","reverse"]


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf8") as f:
        return [v for v in csv.DictReader(f) if v["architecture"]=="shared" and v["model"]=="boosting"
                and v["target"]=="gain" and v["experiment"] in POOLS]


def budget():
    data = read("summary")
    fig,axs = plt.subplots(2,4,figsize=(16,7))
    for i,e in enumerate(POOLS):
        for j,(k,title) in enumerate(zip(["r1_pct","mean_risk","severe_pct","lock_delay"],
                    ["Recall@1 (%)","Mean frame-error loss","Severe errors (%)","Reacquisition lag (frames)"])):
            ax = axs[i,j]
            for p,col in COLORS.items():
                rows = [v for v in data if v["experiment"]==e and v["state"]==("resume" if j==3 else "all")
                        and v["policy"]==p]
                x = [int(v["budget_pct"]) for v in rows]
                y,l,h = [[float(v[k+s]) for v in rows] for s in ("","_lo95","_hi95")]
                ax.plot(x,y,{"ABC":"s--","history":"o-","three":"^-"}[p],lw=1.6,ms=4,label=LABELS[p],color=col)
                ax.fill_between(x,l,h,color=col,alpha=.10)
            ax.set_xticks(range(10,100,20))
            ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            if not j:
                ax.set_ylabel(e,weight="bold")
            if not i:
                ax.set_title(title,weight="bold")
    fig.suptitle("Mixed query streams   /   Shared backbone, gain target, gradient boosting",weight="bold",size=17)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.93),ncol=3,frameon=False)
    fig.text(.5,.015,"Aggregation budget (%)   •   95% paired replay intervals. Lag is measured after continuous motion resumes.",ha="center")
    fig.tight_layout(rect=(0,.04,1,.87))
    fig.savefig(OUT/"budget.png",dpi=150)
    plt.close(fig)


def timeline():
    fig,axs = plt.subplots(3,2,figsize=(15,9),sharex=True)
    curves = []
    for i,names in enumerate([["NL1","NL2"],["GP1","GP2","GP3"]]):
        packs = [dict(np.load(OUT/(e+"_shared.npz"))) for e in names]
        x = np.arange(210)
        mix = np.vstack([pack["three"] for pack in packs])
        shares = [(mix==v).mean(0)*100 for v in [2,1,0]]
        axs[0,i].stackplot(x,*shares,colors=["#2a927e","#ebad56","#6b65a9"],labels=["ABC","AB","F0"])
        axs[0,i].set_title(POOLS[i],weight="bold")
        for p,col in COLORS.items():
            masks = [np.unpackbits(pack["gain_boosting_"+p],axis=2,count=210) for pack in packs]
            call = np.vstack(masks).mean((0,1))*100
            hit = []
            for pack,mask in zip(packs,masks):
                idx = pack["idx"]
                err = abs(np.where(mask,pack["full"][idx][:,None,:],pack["first"][idx][:,None,:])-pack["ids"][idx][:,None,:])
                hit.append(err<=2)
            rate = np.vstack(hit).mean((0,1))*100
            axs[1,i].plot(x,call,color=col,label=LABELS[p],lw=1.4)
            axs[2,i].plot(x,rate,color=col,lw=1.4)
            for k in x:
                curves.append(dict(experiment=POOLS[i],position=k+1,state=STATES[k//30],policy=p,
                                   call_pct=call[k],r1_pct=rate[k],three_ABC=shares[0][k],
                                   three_AB=shares[1][k],three_F0=shares[2][k]))
        for ax in axs[:,i]:
            ax.set_xlim(0,209)
            for b in range(30,210,30):
                ax.axvline(b-.5,color="#343b44",lw=.8,alpha=.5,ls=":")
            ax.spines[["right","top"]].set_visible(False)
            ax.set_xticks(np.arange(15,210,30),["Normal","Variable","Stop","Jump","Shuffle","Resume","Reverse"])
            ax.grid(axis="y",alpha=.15)
    with (OUT/"timeline.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=curves[0])
        w.writeheader()
        w.writerows(curves)
    for ax,y in zip(axs[:,0],["Three-way branch (%)","SALAD calls (%)","Recall@1 (%)"]):
        ax.set_ylabel(y,weight="bold")
    fig.suptitle("When the query order breaks and recovers",weight="bold",fontsize=18)
    for i in range(2):
        fig.legend(*axs[i,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.25+.5*i,.95),
                   ncol=3,frameon=False)
    fig.text(.5,.012,"Shared backbone / gain / gradient boosting. 48 runs, nine budgets, 30 arrivals per phase. Boundaries are hidden from the routing policy.",ha="center")
    fig.tight_layout(rect=(0,.04,1,.905))
    fig.savefig(OUT/"timeline.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    budget()
    timeline()

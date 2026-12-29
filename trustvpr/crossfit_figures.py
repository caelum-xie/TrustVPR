"""EXP-14. Simultaneous paired contrasts and plots."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from .crossfit_report import OUT,ALL,METHODS,B,average,write_table

NAMES = ["Correctness","Net gain","Balanced","Hard mining","Pairwise","Risk gain","Multi-objective"]


def family():
    # Six candidates, one endpoint (matched R@1 macro across five scenes and nine budgets).
    x = average(ALL,False)[-1,:,1,-1,0].astype(float)
    delta = x[1:]-x[0]
    sd = delta[:,1:].std(1,ddof=1)
    max_t = np.max(abs(delta[:,1:]-delta[:,0,None])/sd[:,None],0)
    radius = np.percentile(max_t,95)*sd
    rows = []
    for g,a,w in zip(METHODS[1:],delta,radius):
        lo,hi = np.percentile(a[1:],[2.5,97.5])
        rows.append(dict(gate=g,delta_pp=a[0],lo=lo,hi=hi,sim_lo=a[0]-w,sim_hi=a[0]+w))
    write_table(OUT/"simultaneous.csv",rows)
    return rows


def load(name,ref):
    with (OUT/name).open() as f:
        return {(r["scene"],r["training"],r["gate"],r["budget"]):r for r in csv.DictReader(f)
                if r["split"]=="eval" and r["policy"]=="matched" and r["reference"]==ref}


def main():
    rows = family()
    table = load("summary.csv","absolute")
    diff = load("paired.csv","same_size_confidence")
    fig,ax = plt.subplots(1,2,figsize=(12.8,4.9),layout="constrained")
    for i,(g,color) in enumerate(zip(METHODS,["#465780","#bb643e","#8a8548","#874c79","#007769","#6996a9","#75542c"])):
        y = [float(table["all",s,g,"mean"]["r1"]) for s in ("avg680","avg1360","F012")]
        ax[0].plot([680,1360,2040],y,"o-",label=NAMES[i],color=color,lw=2.7 if i==4 else 1.3)
    ax[0].set(title="Matched calls  /  Mean across budgets",xlabel="Training queries",ylabel="Recall@1 (%)",xticks=[680,1360,2040])
    ax[0].legend(fontsize=8,ncol=2,loc="lower left")
    for i,r in enumerate(rows):
        for j,(lo,hi,c) in enumerate([("sim_lo","sim_hi","#a5acbc"),("lo","hi","#007769")]):
            ax[1].plot([r[lo],r[hi]],[i,i],color=c,lw=2+2*j,label=("Simultaneous 95%","Individual 95%")[j] if i==0 else None)
        ax[1].plot(r["delta_pp"],i,"o",color="#153344")
    ax[1].set(yticks=range(6),yticklabels=NAMES[1:],xlabel="Recall@1 difference (pp)",title="2,040 queries  /  Difference from correctness")
    ax[1].axvline(0,ls="--",color="gray")
    ax[1].set_ylim(6,-.6)
    ax[1].legend(loc="lower center",ncol=2,fontsize=8)
    for a in ax:
        a.grid(alpha=.2)
    fig.savefig(OUT/"scale.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for panels,domain in zip(axes,("Nordland","Gardens Point")):
        for a,key,label in zip(panels,("r1","risk","severe"),("Recall@1 (pp)","Mean risk","Severe errors (pp)")):
            v = [diff[domain,"F012","pairwise",str(b)] for b in B]
            a.axhline(0,color="gray",ls="--")
            a.plot(B,[float(r[key]) for r in v],".-",color="#007769")
            a.fill_between(B,*[[float(r[key+s]) for r in v] for s in ("_lo","_hi")],color="#007769",alpha=.16)
            a.set(xticks=B,xlabel="Exact full calls (%)",title=domain+" / "+label)
            a.grid(alpha=.2)
    fig.suptitle("Pairwise minus correctness  |  Paired 95% intervals")
    fig.savefig(OUT/"domains.png",dpi=155)


if __name__=="__main__":
    main()

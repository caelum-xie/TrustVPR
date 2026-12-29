"""EXP-15 summaries, multiplicity checks and graphics."""
import json
import numpy as np
import matplotlib.pyplot as plt
from .robust_replay import CACHE,ROUTES,OUT,GATES,B,METRICS,prev,PRIMARY
from .robust_rank import write_table
from .distill_report import DOMAINS,ALL


def emit(rows,a,split,scene,block,ref):
    a = np.concatenate((a,a.mean(2,keepdims=True)),axis=2)
    bounds = np.percentile(a[...,1:],[2.5,97.5],axis=-1)
    for i,g in enumerate((*GATES,"salad")):
        if g==ref or (g=="salad" and ref!="absolute"):
            continue
        for h,p in enumerate(prev.POLICIES):
            for j,b in enumerate((*B,"mean")):
                if g=="salad" and (j or h):
                    continue
                row = dict(split=split,scene=scene,block=block,policy=p if g!="salad" else "base",
                           gate=g,budget=b if g!="salad" else 100,reference=ref)
                for k,name in enumerate(METRICS):
                    row[name],row[name+"_lo"],row[name+"_hi"] = (round(float(v),6) for v in
                        (a[i,h,j,k,0],bounds[0,i,h,j,k],bounds[1,i,h,j,k]))
                rows.append(row)


def main():
    scenes = {(s,e):np.load(CACHE/f"{s}_{e}.npy") for s,e in ROUTES}
    for name,items in {**DOMAINS,"original5":ALL}.items():
        scenes["eval",name] = np.mean([scenes["test" if e.startswith("NL") else "external",e] for e in items],0)
    absolute,paired,sensitivity = [],[],[]
    for (s,e),a in scenes.items():
        emit(absolute,a,s,e,20,"absolute")
        for g in ("confidence",PRIMARY,"salad"):
            emit(paired,a-a[(*GATES,"salad").index(g)],s,e,20,g)
    for k in (5,10,20):
        a = scenes["independent","Corridor"] if k==20 else np.load(CACHE/f"independent_Corridor_{k}.npy")
        emit(sensitivity,a-a[0],"independent","Corridor",k,"confidence")
    for name,v in (("summary",absolute),("paired",paired),("sensitivity",sensitivity)):
        write_table(OUT/(name+".csv"),v)
    a = scenes["independent","Corridor"][:,1,:,0].mean(1)
    delta = (a[1:-1]-a[0]).astype(float)
    sd = delta[:,1:].std(1,ddof=1)
    multiplier = np.percentile(np.max(abs(delta[:,1:]-delta[:,0,None])/sd[:,None],0),95)
    write_table(OUT/"family.csv",[dict(gate=g,delta=x[0],lo=x[0]-multiplier*w,hi=x[0]+multiplier*w)
                                  for g,x,w in zip(GATES[1:],delta,sd)])
    frozen = json.loads((OUT/"frozen.json").read_text())
    pick = frozen["validation_pick"]
    fig,axes = plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
    a = scenes["independent","Corridor"]
    for i,g in enumerate(("confidence",PRIMARY,pick,"within_multi")):
        idx = GATES.index(g)
        for ax,k,title in zip(axes,(0,1,2),("Recall@1 (%)","Mean risk","Severe errors (%)")):
            ax.plot(B,a[idx,1,:,k,0],".-",label=g.replace("_"," "),color=("#56677a","#008474","#c35927","#875591")[i])
            ax.set(title=title,xlabel="Target full calls (%)",xticks=B)
    for ax,k in zip(axes,(0,1,2)):
        ax.axhline(a[-1,1,0,k,0],color="black",ls=":",label="Full SALAD")
        ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.suptitle("Corridor  |  Matched call counts")
    fig.savefig(OUT/"corridor.png",dpi=150)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13,6),sharey=True,layout="constrained")
    for ax,key in zip(axes,[("eval","Nordland"),("eval","Gardens Point"),("independent","Corridor")]):
        v = scenes[key][:,1,:,0].mean(1)
        x = v[1:-1]-v[0]
        low,high = np.percentile(x[:,1:],[2.5,97.5],axis=1)
        for i,(p,l,h) in enumerate(zip(x[:,0],low,high)):
            c = "#008474" if GATES[i+1]==PRIMARY else "#c35927" if GATES[i+1]==pick else "#536581"
            ax.plot([l,h],[i,i],lw=2,color=c)
            ax.plot(p,i,"o",color=c)
        ax.axvline(0,ls="--",color="black",lw=.9)
        ax.set(title=key[1],xlabel="Recall@1 difference (pp)",yticks=range(12),
               yticklabels=[g.replace("_"," ") for g in GATES[1:]],ylim=(11.6,-.6))
        ax.grid(axis="x",alpha=.2)
    fig.suptitle("Matched calls  |  Difference from correctness with paired 95% intervals")
    fig.savefig(OUT/"domains.png",dpi=150)


if __name__=="__main__":
    main()

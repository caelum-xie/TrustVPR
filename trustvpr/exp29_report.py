"""Pool counts for rates and average per-stream R@1 and risk; paired block intervals."""
from .exp29 import OUT,CACHE,INPUT,pd,np,W,prev,e,METHODS,FIELDS,REPS
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS=("r1","risk","swaps","precision","capture","false_pass","executed_capture","high_exec_rate",
      "wins","high_exec","passed","good_pass","high_pass","worse_pass_rate",
      "base_r1","local_r1","candidate_r1","filter_r1","rank_r1",
      "generation_gap","screen_gap","ranking_gap","execution_gap","gap","vs_base")
STAGES=KEYS[19:23]
NORM=[13,14,15,16,17,18,19,20]


def ratio(x,y):
    return np.divide(x*100,y,out=np.full_like(x,np.nan),where=y>0)


def metrics(raw,count):
    # Hit and risk fields have already been divided by each stream's query count.
    vals=raw.copy()
    vals[:,NORM]/=count
    (total,good,high,worse,passed,good_pass,high_pass,worse_pass,proposed,swaps,wins,
     safe_wins,high_exec,delta,saved,cg,filtered,ranked,h,r,upper)=vals.transpose(1,0,2)
    return np.stack([(h+delta)*100,r-saved,swaps,ratio(wins,swaps),ratio(good_pass,good),
        ratio(high_pass,high),ratio(safe_wins,good),ratio(high_exec,swaps),wins,high_exec,
        passed,good_pass,high_pass,ratio(worse_pass,worse),100*h,100*(h+upper),
        100*(h+cg),100*(h+filtered),100*(h+ranked),100*(upper-cg),100*(cg-filtered),
        100*(filtered-ranked),100*(ranked-delta),100*(upper-delta),100*delta],axis=1)


def interval(info,values,keys):
    x=values.reshape(-1,REPS+1)
    ok=np.isfinite(x[:,1:])
    nv=ok.sum(1)
    full=nv==REPS
    lo,hi=np.full((2,len(x)),np.nan)
    if full.any():
        lo[full],hi[full]=np.percentile(x[full,1:],[2.5,97.5],axis=1)
    for i in np.flatnonzero((nv>0)&~full&np.isfinite(x[:,0])):
        lo[i],hi[i]=np.percentile(x[i,1:][ok[i]],[2.5,97.5])
    for j,name in enumerate(METHODS):
        row=dict(**info,method=name)
        for k,key in enumerate(keys):
            ix=j*len(keys)+k
            row[key]=x[ix,0]
            row[key+"_lo"]=lo[ix]
            row[key+"_hi"]=hi[ix]
            if key in ("precision","capture","false_pass"):
                row[key+"_valid"]=nv[ix]
        yield row


def plot(main):
    labels=["None","Fixed","Calibrated","Soft","Adaptive"]
    colors=["#3665a1","#bd6035","#168071","#725581"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained",sharex=True)
    for j,ax in enumerate(axes):
        d=main.iloc[j*5:(j+1)*5]
        offset=np.zeros(5)
        for key,color in zip(STAGES,colors):
            ax.barh(labels,d[key],left=offset,color=color,height=.62)
            offset+=d[key].to_numpy()
        ax.set_xlabel("Recall@1 gap (percentage points)")
        ax.invert_yaxis()
        ax.set_title(["Seven-feature tree","Tree + learned ranking"][j],loc="left",weight="bold")
        ax.spines[["top","right"]].set_visible(False)
    fig.legend(axes[0].containers,["Candidates","Risk screen","Ranking","Execution"],
               ncol=4,frameon=False,loc="outside lower center")
    fig.savefig(OUT/"stages.png",dpi=170)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.7),layout="constrained")
    for ax,key,title in zip(axes,["precision","capture","false_pass"],
                             ["Precision@Swap (%)","Useful pairs retained (%)","High-risk pairs admitted (%)"]):
        for i,color in enumerate(("#276792","#be5125")):
            d=main.iloc[i*5:i*5+5]
            y=np.arange(5)+.16*(i*2-1)
            ax.hlines(y,d[key+"_lo"],d[key+"_hi"],color=color,lw=2)
            ax.scatter(d[key],y,color=color,label=["Tree","Tree + ranking"][i])
        ax.set_yticks(range(5),labels if ax==axes[0] else [])
        ax.invert_yaxis()
        ax.spines[["right","top"]].set_visible(False)
        ax.set_title(title,fontsize=11,loc="left")
        ax.grid(axis="x",alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=2,frameon=False)
    fig.savefig(OUT/"quality.png",dpi=170)
    plt.close(fig)


def main():
    results,aggregate,actions,totals,counts=[],[],[],{},{}
    for scene in prev.SCENES:
        z=np.load(CACHE/f"{scene}_replay.npz")
        n=int(z["n"])
        t=z["data"]
        actions.append(pd.read_csv(CACHE/f"{scene}_actions.csv"))
        for wi,w in enumerate(W):
            for j,b in enumerate(e.B):
                v=t[wi,j]
                v[:,NORM]/=n
                raw=metrics(v,1)
                results.extend(interval(dict(scene=scene,window=w,budget=b,n=n),raw,KEYS))
                for scope in ("all",scene,"independent" if scene in ("Tokyo","KITTI") else "legacy"):
                    for window,budget in ((0,0),(w,0),(w,b)):
                        if scope==scene and budget:
                            continue
                        key=scope,window,budget
                        totals[key]=totals.get(key,0)+v
                        counts[key]=counts.get(key,0)+1
    contrasts=[]
    for key,raw in totals.items():
        s,w,b=key
        info=dict(scope=s,window=w,budget=b)
        z=metrics(raw,counts[key])
        aggregate.extend(interval(info,z,KEYS))
        if not b or s=="all":
            for comp,ref in (("fixed",z[1]),("matched_tree",z[np.arange(10)%5])):
                contrasts.extend(interval(dict(**info,reference=comp),z-ref,KEYS))
    s=pd.DataFrame(results)
    m=pd.DataFrame(aggregate)
    a=pd.concat(actions,ignore_index=True)
    d=pd.DataFrame(contrasts)
    assert len(s)==2700 and s.vs_base.min()>=-2-1e-8
    for frame in (s,m):
        np.testing.assert_allclose(frame[list(STAGES)].sum(axis=1),frame.gap,atol=1e-8)
        assert frame[list(STAGES[:3])].min().min()>-1e-8
    assert len(a)==s.swaps.sum()
    x=m[(m.scope=="all")&(m.budget==0)&(m.window==0)]
    prev_main=pd.read_csv("results/exp28/main.csv")
    old=prev_main[(prev_main.method=="tree_F0")&(prev_main.window==0)].iloc[0]
    base=x[x.method=="tree_fixed"].iloc[0]
    for f1,f2 in (("r1","r1"),("risk","risk"),("gap","gap_pp"),("swaps","swaps")):
        for suff in ("","_lo","_hi"):
            np.testing.assert_allclose(base[f1+suff],old[f2+suff],atol=1.e-9)
    screen=pd.read_csv("results/exp28/screen.csv")
    assert base.good_pass==screen.nonworsening_positive.sum()-screen.blocked_nonworsening.sum()
    for frame,file in ((s,"summary"),(m,"macro"),(d,"contrasts"),(a,"executed"),(x,"main")):
        frame.to_csv(OUT/(file+".csv"),index=False)
    cols=["scope","window","budget","method"]
    for k in (*KEYS[14:24],):
        cols.extend([k,k+"_lo",k+"_hi"])
    m[cols].to_csv(OUT/"stages.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(s),actions=len(a),replays=REPS,
        worst=float(s.vs_base.min()),negative_execution=int((s.execution_gap< -1e-8).sum()),
        parity_streams=270*(REPS+1),additive=True),indent=2))
    plot(x)


if __name__=="__main__":
    main()

"""Paired EXP-30 intervals. Pool event counts and macro-average per-query metrics."""
from .exp30 import CACHE,OUT,METHODS,REPS,prev,W,e,np,pd
from .exp29_report import ratio,plt
import json

KEYS="""r1 risk precision swaps wins quota utilization unused exhausted_pct exhaustion_position_pct
proposals positive blocked deferred oracle_r1 execution_gap positive_gap floor_gap vs_base""".split()


def metrics(raw,count):
    v=raw.copy()
    v[:,[1,2,9,10,11,12]]/=count
    used,h,s,w,p,pos,end,blocked,deferred,oracle,plus,hits,risk,cap,done,when=v.transpose(1,0,2)
    return np.stack([100*(hits+h),risk-s,ratio(w,used),used,w,cap,ratio(used,cap),cap-used,
                     100*done/count,ratio(when,done),p,pos,blocked,deferred,100*(hits+oracle),
                     100*(oracle-h),100*(plus-h),100*(oracle-plus),100*h],axis=1)


def intervals(info,z):
    x=z.reshape(-1,REPS+1)
    good=np.isfinite(x[:,1:])
    n=good.sum(1)
    full=n==REPS
    lo,hi=np.full((2,len(x)),np.nan)
    if full.any():
        lo[full],hi[full]=np.percentile(x[full,1:],[2.5,97.5],axis=1)
    for i in np.flatnonzero((n>0)&~full&np.isfinite(x[:,0])):
        lo[i],hi[i]=np.percentile(x[i,1:][good[i]],[2.5,97.5])
    for j,name in enumerate(METHODS):
        row=dict(**info,method=name)
        for k,key in enumerate(KEYS):
            i=j*len(KEYS)+k
            row[key],row[key+"_lo"],row[key+"_hi"]=x[i,0],lo[i],hi[i]
            if key in ("precision","exhaustion_position_pct"):
                row[key+"_valid"]=n[i]
        yield row


def plot(m,d):
    fig,axes=plt.subplots(2,3,figsize=(12,6),layout="constrained")
    for i,name in enumerate(["Tree","Learned ranking"]):
        for ax,key,title in zip(axes[i],["r1","utilization","execution_gap"],
                ["Recall@1 vs immediate (pp)","Quota used (%)","Execution gap (pp)"]):
            df=d[d.reference=="immediate"] if key=="r1" else m
            df=df[(df.scope=="all")&(df.budget==0)&(df.window!=0)]
            for method,label,color in zip(METHODS[i*4:i*4+4],["Immediate","Dynamic","Cost","Stopping"],
                                            ["#646d81","#be6122","#1c8574","#3759b0"]):
                sub=df[df.method==method].sort_values("window")
                ax.plot(range(3),sub[key],marker="o",label=label,color=color)
                if key=="r1":
                    ax.fill_between(range(3),sub[key+"_lo"],sub[key+"_hi"],alpha=.09,color=color)
            ax.set_xticks(range(3),W)
            ax.set_title(title,loc="left",fontsize=11)
            if ax==axes[i,0]:ax.set_ylabel(name,weight="bold")
            if i:ax.set_xlabel("Window length")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="outside lower center",ncol=4,frameon=False)
    fig.savefig(OUT/"stopping.png",dpi=170)
    plt.close(fig)


def main():
    rows,logs,agg,diffs=[],[],[],[]
    sums,counts={},{}
    for scene in prev.SCENES:
        z=np.load(CACHE/f"{scene}.npz")
        n=int(z["n"])
        t=z["data"]
        logs.append(pd.read_csv(CACHE/f"{scene}.csv"))
        for wi,w in enumerate(W):
            for bi,b in enumerate(e.B):
                v=t[wi,bi]
                v[:,[1,2,9,10,11,12]]/=n
                rows.extend(intervals(dict(scene=scene,window=w,budget=b,n=n),metrics(v,1)))
                for scope in ("all",scene,"independent" if scene in ("Tokyo","KITTI") else "legacy"):
                    for win,bud in ((0,0),(w,0),(0,b),(w,b)):
                        if scope==scene and bud:continue
                        key=scope,win,bud
                        sums[key]=sums.get(key,0)+v
                        counts[key]=counts.get(key,0)+1
    for key,total in sums.items():
        scope,w,b=key
        z=metrics(total,counts[key])
        info=dict(scope=scope,window=w,budget=b)
        agg.extend(intervals(info,z))
        for ref,idx in (("immediate",np.arange(8)//4*4),("tree",np.arange(8)%4),("tree_now",0)):
            diffs.extend(intervals(dict(**info,reference=ref),z-z[idx]))
    s,m,d,a=map(pd.DataFrame,[rows,agg,diffs,pd.concat(logs,ignore_index=True)])
    x=m[(m.scope=="all")&(m.window==0)&(m.budget==0)]
    assert len(s)==2160 and s.vs_base.min()>=-2-1e-8
    assert s.swaps.sum()==a["take"].sum() and len(a)==s.proposals.sum()
    assert s.unused.min()>=0 and (s.floor_gap>=0).all()
    np.testing.assert_allclose(s.execution_gap,s.floor_gap+s.positive_gap,atol=1e-9)
    for frame,file in ((s,"summary"),(m,"macro"),(x,"main"),(d,"contrasts"),(a,"decisions")):
        frame.to_csv(OUT/(file+".csv"),index=False)
    (OUT/"audit.json").write_text(json.dumps(dict(rows=len(s),streams=270*(REPS+1),
        swaps=int(s.swaps.sum()),worst=float(s.vs_base.min()),negative_gap=int((s.execution_gap<0).sum()),
        same_proposal_counts=True,reps=REPS),indent=2))
    plot(m,d)


if __name__=="__main__":
    main()

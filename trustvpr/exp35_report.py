"""Paired block inference for SALAD candidate ceilings; no reranker labels in retrieval."""
import numpy as np
import pandas as pd
import json
from .exp35 import OUT,SCENES,CHECKPOINT_SHA256
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def random_tail(n,positive,k):
    # Chance of reaching a positive with k-1 uniform draws after a known miss.
    p=np.ones(len(positive))
    for j in range(k-1):
        p*=np.maximum(0,1-positive/(n-1-j))
    return 1-p


def interval(x):
    valid=x[1:][np.isfinite(x[1:])]
    low,high=np.percentile(valid,[2.5,97.5]) if len(valid) else (np.nan,np.nan)
    return x[0],low,high,len(valid)


def frac(x,y):
    return np.divide(x*100,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)


def summarize(name,counts,weight,random):
    # Rows = original and paired bootstrap draws; columns = cumulative hits at k=1..10.
    pct=frac(counts,weight[:,None])
    gains=pct-pct[:,0:1]
    capture=frac(counts-counts[:,0:1],weight[:,None]-counts[:,0:1])
    r=dict(scope=name)
    for key,values in [("r1",pct[:,0]),("r5",pct[:,4]),("r10",pct[:,9]),
            ("oracle5",pct[:,4]),("oracle10",pct[:,9]),("gain5_pp",gains[:,4]),
            ("gain10_pp",gains[:,9]),("extra_6_10_pp",pct[:,9]-pct[:,4]),
            ("capture5",capture[:,4]),("capture10",capture[:,9]),
            ("random_capture5",frac(random[:,0],weight-counts[:,0])),
            ("random_capture10",frac(random[:,1],weight-counts[:,0]))]:
        for suffix,val in zip(("","_lo","_hi","_valid"),interval(values)):r[key+suffix]=val
    curve=[]
    for k in range(10):
        v=dict(scope=name,k=k+1)
        for key,values in [("recall",pct[:,k]),("gain_pp",gains[:,k]),("capture",capture[:,k])]:
            for suffix,val in zip(("","_lo","_hi","_valid"),interval(values)):v[key+suffix]=val
        curve.append(v)
    return r,curve


def plot(curve):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    for s,color in zip(["Tokyo","KITTI","GP3"],["#b74b25","#185a82","#008372"]):
        t=curve[curve.scope==s]
        for ax,key in zip(axes,["recall","capture"]):
            ax.fill_between(t.k,t[key+"_lo"],t[key+"_hi"],color=color,alpha=.10)
            ax.plot(t.k,t[key],marker="o",ms=4,color=color,label=s)
    for ax,title in zip(axes,["Perfect reranking ceiling (%)","Top-1 errors recoverable (%)"]):
        ax.set_xticks(range(1,11))
        ax.set_xlabel("Candidate count K")
        ax.set_title(title,loc="left",fontsize=12)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(OUT/"headroom.png",dpi=180)
    plt.close(fig)


def main():
    q=pd.read_csv(OUT/"queries.csv")
    sums=[];curves=[];diagnostics=[];pool=[]
    for s in SCENES:
        z=q[q.scene==s].reset_index(drop=True)
        idx=np.load(f"data/features/exp28/control_{s}.npz")["ix"].astype(int)
        assert idx.shape==(1001,len(z))
        np.testing.assert_array_equal(idx[0],z.i)
        n=int(z.gallery.iloc[0])
        rank=z.first_valid_rank.to_numpy()
        assert np.all((rank>=1)&(rank<=n))
        for label,mask in [("all",np.ones(len(z),bool))]+(
              [(v,z.time.to_numpy()==k) for k,v in [("N","night"),("S","sunset")]]+
              [(v,z.view.to_numpy()==v) for v in ["L","R"]] if s=="Tokyo" else []):
            weight=mask[idx].sum(1)
            counts=np.column_stack([((rank<=k)&mask)[idx].sum(1) for k in range(1,11)])
            random=np.column_stack([(random_tail(n,z.positive_refs.to_numpy(),k)*mask*(rank>1))[idx].sum(1)
                                    for k in [5,10]])
            if label=="all":pool.append((counts,weight,random))
            name=s if label=="all" else s+"_"+label
            r,c=summarize(name,counts,weight,random)
            r.update(gallery=n,n=weight[0],errors=weight[0]-counts[0,0],hits=counts[0,0],
                     recoverable5=counts[0,4]-counts[0,0],recoverable10=counts[0,9]-counts[0,0],
                     extra_6_10=counts[0,9]-counts[0,4],unreachable=weight[0]-counts[0,9])
            sums.append(r);curves.extend(c)
        for k in [5,10]:
            for label,mask in [("all",rank>1),("severe",z.risk.to_numpy()==10)]:
                num=mask[idx].sum(1)
                recovered=(mask&(rank<=k))[idx].sum(1)
                r=dict(scene=s,k=k,subset=label,errors=num[0],reachable=recovered[0],outside=num[0]-recovered[0])
                for su,val in zip(("","_lo","_hi","_valid"),interval(frac(recovered,num))):
                    r["capture"+su]=val
                diagnostics.append(r)
    for mode in ("macro","micro"):
        scale=[1/t[1][0] if mode=="macro" else 1 for t in pool]
        totals=[sum(v[j]*a for v,a in zip(pool,scale)) for j in range(3)]
        r,c=summarize(mode,*totals)
        if mode=="micro":
            r.update(n=len(q),hits=q.hit1.sum(),errors=(~q.hit1).sum(),recoverable5=q.recoverable5.sum(),
                     recoverable10=q.recoverable10.sum(),extra_6_10=(q.bucket=="6-10").sum(),unreachable=(~q.hit10).sum())
        sums.append(r);curves.extend(c)
    summary=pd.DataFrame(sums)
    assert (summary.r1<=summary.r5).all() and (summary.r5<=summary.r10).all()
    summary.to_csv(OUT/"summary.csv",index=False)
    curve=pd.DataFrame(curves)
    curve.to_csv(OUT/"curve.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/"severity.csv",index=False)
    plot(curve)
    (OUT/"audit.json").write_text(json.dumps(dict(queries=len(q),candidates=len(q)*10,
        checkpoint=CHECKPOINT_SHA256,dimension=8448,size=322,reps=1000,top1_changed=int((~q.same_id).sum()),
        hit_changed=int((~q.same_hit).sum()),max_changed_gap=float(q.old_score_gap.max())),indent=2))


if __name__=="__main__":main()

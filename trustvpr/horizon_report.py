"""EXP-09 paired replay summaries. Recovery is measured per violating episode."""
import numpy as np
import matplotlib.pyplot as plt
from .horizon import W, OUT, B, og, r
from .benchmark import write_table
from threadpoolctl import threadpool_limits

METHODS = ("known","fixed","quantile","bucket","dual","strict")


def metrics(mask,first,full):
    b = np.array(B)[None,:,None]/100
    d = np.where(mask,full[:,None],first[:,None])
    count = mask.cumsum(-1)
    drift = count - b*np.arange(1,mask.shape[-1]+1)
    over = np.diff(np.pad(count,((0,0),(0,0),(1,0))),axis=-1) # calls
    windows = count[...,W-1:]-np.pad(count[...,:-W],((0,0),(0,0),(1,0)))
    bad = windows>np.rint(W*b)
    starts = bad[...,0].astype(int)+(bad[...,1:] & ~bad[...,:-1]).sum(-1)
    t = np.arange(1,mask.shape[-1]+1)
    streak = t-np.maximum.accumulate(np.where(over,0,t),axis=-1)
    return dict(r1_pct=100*(d<=2).mean(-1),mean_risk=r.loss(d).mean(-1),
                severe_pct=100*(d>20).mean(-1),call_pct=100*mask.mean(-1),
                bias_pp=100*(mask.mean(-1)-b[...,0]),abs_bias_pp=100*abs(mask.mean(-1)-b[...,0]),
                violation_pct=100*bad.mean(-1),peak_excess=np.maximum(0,drift.max(-1)),
                max_abs_drift=abs(drift).max(-1),end_drift=drift[...,-1],streak=streak.max(-1),
                bad_windows=bad.sum(-1),episodes=starts,censored=bad[...,-1].astype(float))


def main():
    data = {}
    for e in og.SIZES:
        z = dict(np.load(OUT/(e+".npz")))
        first,full = [abs(z[k]-z["ids"])[z["idx"]] for k in ("first","full")]
        for m in METHODS:
            v = metrics(z[m],first,full)
            if m=="strict":
                assert not v["violation_pct"].any()
            data[e,m] = v
    n = len(first)
    w = np.random.default_rng(909).multinomial(n,np.full(n,1/n),2000)/n
    rows = []
    for group,scenes in og.GROUPS.items():
        for m in METHODS:
            a = {k:np.mean([data[e,m][k] for e in scenes],axis=0) for k in v}
            for k in ("r1_pct","mean_risk","severe_pct","call_pct","violation_pct"):
                a["delta_"+k] = a[k]-np.mean([data[e,"known"][k] for e in scenes],axis=0)
            for j,b in enumerate((*B,"mean")):
                row = dict(scene=group,method=m,budget=b)
                def add(k,x,den=None):
                    y = x.mean(1) if b=="mean" else x[:,j]
                    point,dist = y.mean(),w@y
                    if den is not None:
                        f = den.mean(1) if b=="mean" else den[:,j]
                        if not f.sum():
                            row[k]=row[k+"_lo"]=row[k+"_hi"]=None
                            return
                        point /= f.mean()
                        keep = (w@f)>0
                        dist = dist[keep]/(w@f)[keep]
                    row[k] = point
                    row[k+"_lo"],row[k+"_hi"] = np.percentile(dist,[2.5,97.5])
                for k,x in a.items():
                    add(k,x)
                add("recovery_frames",a["bad_windows"],a["episodes"])
                add("censor_fraction",a["censored"],a["episodes"])
                rows.append(row)
    write_table(OUT/"summary.csv",rows)
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,group in zip(axes,og.SCOPES):
        for m in METHODS:
            items = [v for v in rows if v["scene"]==group and v["method"]==m and v["budget"]!="mean"]
            for panel,k,title in zip(ax,("r1_pct","bias_pp","violation_pct"),("Recall@1 (%)","Budget bias (pp)","Over-budget windows (%)")):
                panel.plot(B,[i[k] for i in items],".-",label=m)
                panel.set(title=group+" / "+title,xlabel="Requested calls (%)")
                panel.grid(alpha=.2)
    axes[0,0].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/"budget.png",dpi=160)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

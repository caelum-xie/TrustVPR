"""EXP-10. Frozen CLS probing and validation-calibrated multi-exit inference."""
import json
import time
import numpy as np
import torch
from zipfile import ZipFile
import matplotlib.pyplot as plt
from .exit_features import groups, path, OUT, load, DEPTHS, stages, read_image
from .benchmark import write_table
from .risk import loss
from threadpoolctl import threadpool_limits

KEYS = tuple(map(str,DEPTHS))+("full",)


def retrieve(split,pair):
    a,q = [dict(np.load(path(split,k))) for k in pair]
    pred,margins = [],[]
    for k in KEYS:
        s = q[k]@a[k].T
        top = np.partition(s,-2,axis=1)[:,-2:]
        pred.append(a["ids"][s.argmax(1)])
        margins.append(top[:,1]-top[:,0])
    return q["ids"],np.stack(pred,1),np.stack(margins,1)


def calibrate(val):
    # At each depth the largest normalized margin observed so far can trigger exit.
    sorted_val = np.sort(val[:,:5],axis=0)
    rank = np.stack([np.searchsorted(v,x,side="right") for v,x in zip(sorted_val.T,val.T)],1)
    return {str(b):sorted_val[int(np.percentile(rank.max(1),b,method="higher"))-1].tolist()
            for b in range(10,100,10)}


def choose(margins,thresholds):
    return np.column_stack((margins[:,:5]>thresholds,np.ones(len(margins),bool))).argmax(1)


def evaluate():
    OUT.mkdir(exist_ok=True,parents=True)
    rows,trace = [],[]
    rng = np.random.default_rng(1010)
    for split,ds,pairs,part in groups():
        records = {e:retrieve(split,p) for e,p in pairs.items()}
        if split=="validation":
            cfg = calibrate(np.vstack([z[2] for z in records.values()]))
            (OUT/"thresholds.json").write_text(json.dumps(cfg,indent=2))
        for e,(ids,pred,margin) in records.items():
            n = len(ids)
            blocks = n//20
            w = rng.multinomial(blocks,np.full(blocks,1/blocks),2000)/blocks
            routes = {k:np.full(n,j) for j,k in enumerate(KEYS)}
            routes.update({"early_"+b:choose(margin,t) for b,t in cfg.items()})
            ref = abs(pred[:,-1]-ids)<=2
            for name,exit_id in routes.items():
                selected = pred[np.arange(n),exit_id]
                err = abs(selected-ids)
                row = dict(split=split,scene=e,method=name,n=n)
                for k,x in dict(r1_pct=100*(err<=2),mean_risk=loss(err),severe_pct=100*(err>20),
                                full_pct=100*(exit_id==5),blocks=np.array((*DEPTHS,12))[exit_id],
                                delta_pp=100*((err<=2).astype(int)-ref)).items():
                    row[k] = x.mean()
                    row[k+"_lo"],row[k+"_hi"] = np.percentile(w@x.reshape(blocks,20).mean(1),[2.5,97.5])
                rows.append(row)
                for i,j in enumerate(exit_id):
                    trace.append(dict(split=split,scene=e,frame=ids[i],method=name,exit=KEYS[j],
                                      prediction=selected[i],margin=margin[i,j],error=err[i]))
    write_table(OUT/"summary.csv",rows)
    write_table(OUT/"queries.csv",trace)
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for e in ("NL1","NL2","GP1","GP2","GP3"):
        v = [z for z in rows if z["scene"]==e and z["split"]!="validation"]
        axes[0].plot(KEYS,[z["r1_pct"] for z in v[:6]],".-",label=e)
        axes[1].plot([z["blocks"] for z in v[6:]],[z["delta_pp"] for z in v[6:]],".-",label=e)
    axes[0].set(xlabel="Frozen block / SALAD",ylabel="Recall@1 (%)")
    axes[1].set(xlabel="Mean transformer blocks",ylabel="Early minus full Recall@1 (pp)")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(OUT/"depth.png",dpi=160)
    return cfg


@torch.inference_mode()
def benchmark(cfg):
    enc = load()
    rows = []
    rng = np.random.default_rng(1020)
    methods = ("full","early_50","early_90")
    for split,ds,pairs,part in list(groups())[1:]:
        with ZipFile(ds.DEFAULT_ARCHIVE) as archive:
            for e,(a,q) in pairs.items():
                gallery = dict(np.load(path(split,a)))
                bank = {k:torch.from_numpy(gallery[k]) for k in KEYS}
                frames = ds.read_sequences(archive,e)[1][part]
                ids,pred,margin = retrieve(split,(a,q))
                def run(i,m):
                    start = time.perf_counter_ns()
                    x = enc.transform(read_image(archive,frames[i])).unsqueeze(0)
                    probes = () if m=="full" else DEPTHS
                    for k,z in stages(enc.model,x,probes):
                        v,j = (bank[k]@z[0]).topk(2)
                        if k=="full" or (v[0]-v[1]).item()>cfg[m.split("_")[1]][KEYS.index(k)]:
                            result = gallery["ids"][j[0].item()]
                            return (time.perf_counter_ns()-start)/1e6,k,result
                for m in methods:
                    run(0,m)
                for rep in range(2):
                    for i in rng.permutation(np.linspace(0,len(ids)-1,16,dtype=int)):
                        for m in rng.permutation(methods):
                            ms,k,y = run(i,m)
                            j = 5 if m=="full" else choose(margin[i:i+1],cfg[m.split("_")[1]])[0]
                            rows.append(dict(scene=e,frame=ids[i],repeat=rep,method=m,ms=ms,exit=k,prediction=y,
                                             same_exit=int(KEYS[j]==k),same_prediction=int(pred[i,j]==y)))
                write_table(OUT/"timing.csv",rows)
                print(e,flush=True)
    stats = []
    for e in ("NL1","NL2","GP1","GP2","GP3","all"):
        for m in methods:
            z = [r for r in rows if r["method"]==m and e in ("all",r["scene"])]
            x = [r["ms"] for r in z]
            stats.append(dict(scene=e,method=m,n=len(x),mean_ms=np.mean(x),p50=np.median(x),p95=np.percentile(x,95),
                              full_pct=100*np.mean([r["exit"]=="full" for r in z])))
    write_table(OUT/"latency.csv",stats)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        cfg = evaluate()
    benchmark(cfg)

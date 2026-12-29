"""EXP-18 fixed-stream audit, paired uncertainty and empirical frontiers."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .deploy_report import B,N,LABEL,front,decisions,plt

OUT = Path("results/exit18")
RAW = OUT/"run18"
K = ["depth","gate_name","budget"]
BASE = (0,"SALAD",100)
DEPTHS = (6,8,10)
STAGES = ["decode","preprocess","h2d","prefix_ms","gem","early_search","gate","suffix_ms",
          "aggregation","full_search","ms"]
METRICS = ["rate","r1","risk","severe","mean_ms","p50","p95"]


def verify(name,scene,cuts):
    df = pd.read_csv(RAW/f"{name}.csv.gz",float_precision="round_trip")
    n = N[name]
    assert len(df)==82*n and df.scene.eq(name).all() and df.notna().all().all()
    assert df.groupby("i").position.nunique().eq(82).all()
    assert df.groupby("i").frame.nunique().eq(1).all()
    assert df[df.call==1].groupby("i").pred.nunique().eq(1).all()
    assert df[df.call==0].groupby(["depth","i"]).pred.nunique().eq(1).all()
    assert df.groupby(["depth","gate_name","i"]).score.nunique().eq(1).all()
    assert (df.ms>0).all() and (df[STAGES]>=0).all().all()
    assert (df.aggregation.gt(0)==df.call.eq(1)).all()
    assert (df.suffix_ms.gt(0)==df.call.eq(1)).all()
    assert (df.gem.gt(0)==df.depth.ne(0)).all()
    ref,q = scene
    assert len(q)==n
    np.testing.assert_array_equal(np.array([r[1] for r in q])[df.i],df.frame)
    a = np.array([r[2] for r in ref])[df.pred]
    b = np.array([r[2] for r in q])[df.i]
    np.testing.assert_allclose(np.linalg.norm(a-b,axis=1),df.error)
    limits = [25,50,200] if name.startswith("Oxford") else [2,5,20]
    df["risk"] = np.array([0,1,3,10])[np.searchsorted(limits,df.error)]
    df["r1"] = df.risk.eq(0)*100.
    df["severe"] = df.risk.eq(10)*100.
    groups = dict(list(df.groupby(K)))
    assert set(groups)=={BASE}|{(k,g,b) for k in DEPTHS for g in list(LABEL)[:3] for b in B}
    for (k,g,b),z in groups.items():
        np.testing.assert_array_equal(z.i,np.arange(n))
        assert z.call.sum()==n*b//100
        if k:
            rank = np.interp(z.score,cuts[str(k)][g],np.array(B)/100,left=0,right=1)
            np.testing.assert_array_equal(z.call,decisions(rank[None],b,True)[0])
    return groups


def assess(df,samples):
    df = front(df)
    base = df[df.depth==0].iloc[0]
    df["loss_pp"] = base.r1-df.r1
    df["saving_pct"] = 100*(1-df.mean_ms/base.mean_ms)
    df["delta_p95"] = df.p95-base.p95
    df["passes"] = (df.loss_pp<=2+1e-10)&(df.saving_pct>=15-1e-10)
    for idx,row in df.iterrows():
        s = samples[tuple(row[c] for c in K)]
        a = samples[BASE]
        for label,diff in [("loss_pp",a[:,0]-s[:,0]),("saving_pct",100*(1-s[:,1]/a[:,1])),
                           ("delta_risk",s[:,2]-a[:,2])]:
            df.loc[idx,[label+"_lo",label+"_hi"]] = np.percentile(diff,[2.5,97.5])
    return df


def summarize():
    for f,h in json.loads((RAW/"checksums.json").read_text()).items():
        assert hashlib.sha256((RAW/f).read_bytes()).hexdigest()==h
    meta = json.loads((RAW/"hardware.json").read_text())
    assert meta["side"]==322 and "T4" in meta["gpu"]
    pack = Path("data/deploy17/frames.zip")
    assert hashlib.file_digest(pack.open("rb"),"sha256").hexdigest()==meta["inputs"]["frames"][1]
    with ZipFile(pack) as z:
        scenes = json.loads(z.read("config.json"))["scenes"]
    rng = np.random.default_rng(1818)
    all_rows,paths,total = [],[],{}
    for name,n in N.items():
        groups = verify(name,scenes[name],json.loads((RAW/"gates.json").read_text())["cuts"])
        start = rng.integers(n,size=(2000,(n+19)//20,1))
        ix = ((start+np.arange(20))%n).reshape(2000,-1)[:,:n]
        weights = np.stack([np.bincount(r,minlength=n) for r in ix])/n
        rows,samples = [],{}
        for key,z in groups.items():
            info = dict(scene=name,**dict(zip(K,key)))
            samples[key] = np.einsum("ij,jk->ik",weights,z[["r1","ms","risk"]].to_numpy())
            total[key] = total.get(key,0)+samples[key]/len(N)
            rows.append(dict(**info,queries=n,calls=z.call.sum(),rate=z.call.mean()*100,
                             r1=z.r1.mean(),risk=z.risk.mean(),severe=z.severe.mean(),
                             mean_ms=z.ms.mean(),p50=z.ms.median(),p95=z.ms.quantile(.95)))
            for call,branch in z.groupby("call"):
                paths.append(dict(**info,call=call,count=len(branch),**branch[STAGES].mean().to_dict()))
        all_rows.append(assess(pd.DataFrame(rows),samples))
    summary = pd.concat(all_rows,ignore_index=True)
    macro = assess(summary.groupby(K,as_index=False)[METRICS].mean(),total)
    macro["scene_passes"] = summary.groupby(K).passes.sum().reindex(pd.MultiIndex.from_frame(macro[K])).values
    pd.DataFrame(paths).to_csv(OUT/"paths.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    macro.to_csv(OUT/"macro.csv",index=False)
    combined = pd.concat([macro.assign(scene="Macro"),summary])
    combined[combined.joint_front].to_csv(OUT/"pareto.csv",index=False)
    combined[combined.passes].to_csv(OUT/"passes.csv",index=False)
    report = dict(executions=int(summary.queries.sum()),streams=len(summary),frames=sum(N.values()),
                  scene_passes=int(summary.passes.sum()),macro_passes=int(macro.passes.sum()),
                  verified=["sha256","coordinates","calls","predictions","stages","online decisions"])
    (OUT/"audit.json").write_text(json.dumps(report,indent=2))
    print(report)
    return summary,macro


def plot(summary,macro,col,label):
    fig,axes = plt.subplots(3,3,figsize=(15,12),layout="constrained")
    for ax,(scene,z) in zip(axes.flat,[("Eight-scene mean",macro)]+[(n,summary[summary.scene==n]) for n in N]):
        ref = z[z.depth==0].iloc[0]
        f = z[z["acc_front" if col=="r1" else "risk_front"]].sort_values("mean_ms")
        ax.step(f.mean_ms,f[col],where="post",color="#464646",ls="--",lw=1)
        ax.axvline(.85*ref.mean_ms,ls=":",color="#08775d")
        if col=="r1":
            ax.axhline(ref.r1-2,ls=":",color="#08775d")
        for k,c in zip(DEPTHS,["#2863a4","#df7623","#008066"]):
            for g,m in zip(LABEL,"os^"):
                v = z[(z.depth==k)&(z.gate_name==g)]
                ax.scatter(v.mean_ms,v[col],marker=m,c=c,s=23,alpha=.8,label=f"L{k} {LABEL[g]}")
        ax.scatter(ref.mean_ms,ref[col],marker="*",s=125,c="black",label="SALAD")
        ax.scatter(f.mean_ms,f[col],s=78,facecolors="none",edgecolors="black",lw=.75)
        ax.grid(alpha=.13)
        ax.set_axisbelow(True)
        ax.set_title(scene.replace("_"," "),loc="left",weight="bold")
        ax.margins(.07)
    fig.supxlabel("Mean wall time (ms)    /    Rings mark Pareto points    /    Dotted lines mark targets")
    fig.supylabel(label)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="outside upper center",ncol=5,frameon=False)
    fig.savefig(OUT/f"{col}.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    s,m = summarize()
    plot(s,m,"r1","Recall@1 (%)   /   Higher is better")
    plot(s,m,"risk","Mean localization risk   /   Lower is better")

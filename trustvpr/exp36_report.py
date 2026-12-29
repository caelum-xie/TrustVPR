"""Paired block evaluation of full reranking against the frozen EXP-35 retrieval."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .exp35 import SCENES
from .exp35_report import interval,frac

OUT=Path("results/exp36")
SOURCE=OUT.parent/"exp35"
CACHE=Path("data/features/exp36")
METHODS={"SALAD":None,"SIFT_RANSAC":"sift_inliers","SP_LG":"matches","SP_LG_RANSAC":"inliers"}


def routes(scene,candidates,local,live):
    z=candidates[candidates.scene==scene].sort_values(["i","rank"])
    assert len(z)==len(local)==10*len(live)
    paired=z.merge(local,on=["scene","i","rank"],how="left",validate="1:1")
    assert not paired.isna().any().any()
    n=len(live)
    idx=np.arange(n)
    block=lambda name:paired[name].to_numpy().reshape(n,10)
    np.testing.assert_array_equal(block("i"),np.repeat(idx[:,None],10,axis=1))
    np.testing.assert_array_equal(block("rank"),np.tile(np.arange(1,11),(n,1)))
    np.testing.assert_array_equal(live.i,idx)
    np.testing.assert_array_equal(live.query_file,block("query_file")[:,0])
    risk=block("risk")
    assert np.array_equal(block("positive"),risk==0)
    assert (block("inliers")<=block("matches")).all()
    assert (block("sift_inliers")<=block("sift_matches")).all()
    assert (block("glue_ms")>=0).all()
    base=risk[:,0]
    log=[]
    for k in (5,10):
        possible=(risk[:,:k]==0).any(1)
        for method,key in METHODS.items():
            chosen=np.zeros(n,int)
            extract=match=geometry=select_ms=np.zeros(n)
            if key:
                chosen=block(key+"_chosen")[:,k-1].astype(int)
                evidence=block(key)[:,:k]
                peak=evidence.max(1)
                expected=np.where((peak>=8)&(peak>=evidence[:,0]+3),evidence.argmax(1),0)
                np.testing.assert_array_equal(chosen,expected)
                select_ms=block(key+"_select_ms")[:,k-1]
                sift=key=="sift_inliers"
                extract=block("sf_ms" if sift else "sp_ms")[:,0]
                match=block("sift_ms" if sift else "glue_ms")[:,:k].sum(1)
                if key=="inliers":geometry=block("geometry_ms")[:,:k].sum(1)
            cost=extract+match+geometry+select_ms
            pred=risk[idx,chosen]
            move=(base>0).astype(int)-(pred>0)
            assert ((pred>0)|possible).all()
            log.append(live.assign(k=k,method=method,chosen_rank=chosen+1,chosen_file=block("ref_file")[idx,chosen],
                base_file=block("ref_file")[:,0],base_risk=base,risk=pred,hit=pred==0,corrected=move==1,
                harmed=move==-1,changed=chosen!=0,reachable=possible&(base>0),net=move,
                query_local_ms=extract,match_ms=match,extra_geometry_ms=geometry,select_ms=select_ms,
                local_ms=cost,total_ms=live.global_ms.to_numpy()+cost,
                live_same_top1=live.live_top1.to_numpy()==block("ref_index")[:,0]))
    return pd.concat(log,ignore_index=True),paired


def measures(z,draw):
    def col(c):return z[c].to_numpy()[draw]
    def mean(c):return col(c).mean(1)
    def count(c):return col(c).sum(1)
    val=dict(r1=mean("hit")*100,risk=mean("risk"),corrected=count("corrected"),harmed=count("harmed"),
             net=count("net"),gain_pp=100*mean("net"),risk_change=mean("risk")-mean("base_risk"),
             changed=count("changed"),reachable=count("reachable"),severe_pct=(col("risk")==10).mean(1)*100)
    val["oracle_pp"]=100*mean("reachable")
    val["oracle_r1"]=val["r1"]-val["gain_pp"]+val["oracle_pp"]
    for name in ("decode_ms","encode_ms","search_ms","global_ms","query_local_ms","match_ms",
                 "extra_geometry_ms","select_ms","local_ms","total_ms"):
        val[name]=mean(name)
    for key in ("local","total"):
        val[key+"_p50"],val[key+"_p95"]=np.percentile(col(key+"_ms"),[50,95],axis=1)
    return val


def pool(samples,weights):
    out={}
    for key in samples[0]:
        v=np.stack([s[key] for s in samples])
        if key in ("corrected","harmed","net","changed","reachable"):out[key]=v.sum(0)
        else:out[key]=np.average(v,axis=0,weights=weights)
    out["realized_pct"]=frac(out["gain_pp"],out["oracle_pp"])
    out["gross_capture_pct"]=frac(out["corrected"],out["reachable"])
    return out


def row(meta,stats):
    rec=dict(meta)
    for name,values in stats.items():
        for suffix,x in zip(("","_lo","_hi","_valid"),interval(values)):
            if suffix!="_valid" or name in ("realized_pct","gross_capture_pct"):
                rec[name+suffix]=x
    return rec


def summarize(queries,scenes):
    raw={}
    sizes={}
    for scene in scenes:
        draw=np.load(f"data/features/exp28/control_{scene}.npz")["ix"].astype(int)
        sizes[scene]=draw.shape[1]
        for (k,method),g in queries[queries.scene==scene].groupby(["k","method"]):
            np.testing.assert_array_equal(g.i,draw[0])
            raw[scene,k,method]=measures(g,draw)
    rows=[]; contrasts=[]
    scopes={s:[s] for s in scenes}
    if len(scenes)==10:
        scopes.update(macro=scenes,micro=scenes,other8=[v for v in scenes if v not in ("Tokyo","KITTI")])
    for scope,group in scopes.items():
        weights=[sizes[s] if scope=="micro" else 1 for s in group]
        data={}
        for k in (5,10):
            for method in METHODS:
                x=pool([raw[s,k,method] for s in group],weights)
                data[k,method]=x
                rows.append(row(dict(scope=scope,k=k,method=method,n=sum(sizes[s] for s in group)),x))
        for (k,method),x in data.items():
            refs=[(k,"SALAD")] if method!="SALAD" else []
            if method=="SP_LG_RANSAC":refs.append((k,"SP_LG"))
            if k==10:refs.append((5,method))
            for kr,mr in refs:
                ref=data[kr,mr]
                contrasts.append(row(dict(scope=scope,k=k,method=method,ref_k=kr,ref_method=mr),
                    {name:a-ref[name] for name,a in x.items()}))
    return pd.DataFrame(rows),pd.DataFrame(contrasts)


def main():
    candidates=pd.read_csv(SOURCE/"candidates.csv")
    q=[];p=[]
    for s in SCENES:
        log,pairs=routes(s,candidates,pd.read_csv(CACHE/f"{s}_local.csv"),pd.read_csv(CACHE/f"{s}_global.csv"))
        q.append(log);p.append(pairs)
    q=pd.concat(q,ignore_index=True)
    p=pd.concat(p,ignore_index=True)
    assert len(q)==2556*8 and len(p)==25560
    m,d=summarize(q,SCENES)
    ref=pd.read_csv(SOURCE/"summary.csv").set_index("scope")
    for t in m.itertuples():
        if t.scope=="other8":continue
        prev=ref.loc[t.scope]
        np.testing.assert_allclose(t.r1-t.gain_pp,prev.r1)
        np.testing.assert_allclose(t.oracle_r1,prev[f"r{t.k}"])
        assert t.net==t.corrected-t.harmed and t.corrected<=t.reachable
    live=q[(q.method=="SALAD")&(q.k==5)]
    audit=dict(rows=len(q),pairs=len(p),queries=len(live),live_same=int(live.live_same_top1.sum()),
               frozen_salad_verified=True,bootstrap=1000)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    for name,v in [("queries",q),("pairs",p),("summary",m),("contrasts",d),
        ("main",m[m.scope.isin(["macro","micro"])]),("flips",q[q.net!=0]),
        ("live_differences",live[~live.live_same_top1])]:
        v.to_csv(OUT/(name+".csv"),index=False)
    print(audit)


if __name__=="__main__":main()

"""EXP-37 paired reranking ablations, with no labels in the decision function."""
from time import perf_counter
import numpy as np
import pandas as pd
from .exp36_report import measures, pool, row, CACHE as PREV, SOURCE
from .exp37_local import CACHE, OUT, SCENES, SIZES, CAPS

PRIMARY = (10,640,512,"H","joint")
KEY = ["k","size","cap","geometry","rule"]


def select(support, cosine, joint):
    score = np.log1p(support.astype(float)) + 10*cosine if joint else support
    j = int(score.argmax())
    return j if support[j] >= 8 and support[j] >= support[0]+3 else 0


def load_pairs(scene,size,candidates):
    base = candidates[candidates.scene==scene].sort_values(["i","rank"])
    folder = CACHE/f"{scene}_{size}"
    tables = []
    for b,group in base.groupby(base.i//10):
        z = pd.read_csv(folder/f"{b}.csv")
        with np.load(folder/f"{b}.npz") as data:
            bounds = data["bounds"]
            assert bounds[-1]==len(data["points"]) and bounds[0]==0
            np.testing.assert_array_equal(np.diff(bounds)[z.offset],z.matches)
        assert len(z.drop_duplicates(["offset","nq","nr","rank","i"]))==len(bounds)-1, (folder,b)
        assert len(z)==len(group)*len(CAPS) and (z["size"]==size).all()
        tables.append(z)
    p = pd.concat(tables,ignore_index=True)
    assert (p.scene==scene).all() and set(p.cap)==set(CAPS)
    assert (p[["nq","nr"]].max(axis=1)<=p.cap).all()
    assert (p.matches<=p[["nq","nr"]].min(axis=1)).all()
    assert (p[["H","F"]].max(axis=1)<=p.matches).all()
    assert (p.filter(regex="_ms$")>=0).all().all()
    return p


def routes(g,live,k,geometry,rule):
    n = len(live)
    idx = np.arange(n)
    block = lambda name: g[name].to_numpy().reshape(n,10)[:,:k]
    risk = block("risk")
    base = risk[:,0]
    assert (block("positive")==(risk==0)).all()
    np.testing.assert_array_equal(block("query_file")[:,0],live.query_file)
    chosen = np.zeros(n,int)
    timing = np.zeros(n)
    extract = match = verify = np.zeros(n)
    support = np.zeros((n,k),int)
    if rule!="base":
        support = block(geometry)
        for i,(counts,cosine) in enumerate(zip(support,block("cosine"))):
            t = perf_counter()
            chosen[i] = select(counts,cosine,rule=="joint")
            timing[i] = (perf_counter()-t)*1000
        extract = block("extract_ms")[:,0]
        match = block("match_ms").sum(1)
        if geometry!="matches":
            verify = block(geometry+"_ms").sum(1)
    cost = extract+match+verify+timing
    pred = risk[idx,chosen]
    net = (base>0).astype(int)-(pred>0)
    best = np.where(risk==0,support,-1).max(1)
    return live.assign(k=k,geometry=geometry,rule=rule,chosen_rank=chosen+1,
        chosen_file=block("ref_file")[idx,chosen],base_file=block("ref_file")[:,0],
        base_risk=base,risk=pred,hit=pred==0,corrected=net==1,harmed=net==-1,
        net=net,changed=chosen!=0,reachable=(best>=0)&(base>0),best_positive=best,
        top_support=support[:,0],chosen_support=support[idx,chosen],query_local_ms=extract,
        match_ms=match,extra_geometry_ms=verify,select_ms=timing,local_ms=cost,
        total_ms=live.global_ms.to_numpy()+cost)


def evaluate():
    candidates = pd.read_csv(SOURCE/"candidates.csv")
    logs,checks,pairs = [],[],[]
    for scene in SCENES:
        live = pd.read_csv(PREV/f"{scene}_global.csv").sort_values("i")
        base = candidates[candidates.scene==scene].sort_values(["i","rank"])
        np.testing.assert_array_equal(base.i,np.repeat(live.i,10))
        np.testing.assert_array_equal(base["rank"],np.tile(np.arange(1,11),len(live)))
        for k in (5,10):
            logs.append(routes(base,live,k,"SALAD","base").assign(size=0,cap=0))
        for size in SIZES:
            p = load_pairs(scene,size,candidates)
            pairs.append(p)
            for cap in CAPS:
                g = base.merge(p[p.cap==cap],on=["scene","i","rank"],validate="1:1",how="left")
                assert not g.isna().any().any()
                info = dict(scene=scene,size=size,cap=cap,pairs=len(g),mean_nq=g.nq.mean(),
                            mean_nr=g.nr.mean(),mean_matches=g.matches.mean())
                if size==384 and cap==128:
                    old = pd.read_csv(PREV/f"{scene}_local.csv").sort_values(["i","rank"])
                    np.testing.assert_array_equal(old[["i","rank"]],g[["i","rank"]])
                    info.update(match_diff=int((old.matches.values!=g.matches.values).sum()),
                                H_diff=int((old.inliers.values!=g.H.values).sum()))
                checks.append(info)
                for k in (5,10):
                    for geom in ("matches","H","F"):
                        for rule in ("local","joint"):
                            logs.append(routes(g,live,k,geom,rule).assign(size=size,cap=cap))
    pd.DataFrame(checks).to_csv(OUT/"validation.csv",index=False)
    pd.concat(pairs).to_csv(OUT/"pairs.csv",index=False)
    q = pd.concat(logs,ignore_index=True)
    assert len(q)==675*(2+2*len(SIZES)*3*3*2)
    assert (q.chosen_rank<=q.k).all() and (q.corrected<=q.reachable).all()
    assert not q.duplicated(["scene","i"]+KEY).any()
    q.to_csv(OUT/"queries.csv",index=False)
    return q


def summarize(q):
    raw,diag = {},[]
    for scene in SCENES:
        draw = np.load(f"data/features/exp28/control_{scene}.npz")["ix"].astype(int)
        assert len(draw)==1001
        raw[scene] = {}
        for key,g in q[q.scene==scene].groupby(KEY):
            np.testing.assert_array_equal(g.i,draw[0])
            raw[scene][key] = measures(g,draw)
            if key[-1]=="base":continue
            a = g[g.reachable]
            weak = a.best_positive<8
            close = (~weak)&(a.best_positive<a.top_support+3)
            lost = (~weak)&(~close)&(~a.corrected)
            assert len(a)==weak.sum()+close.sum()+lost.sum()+a.corrected.sum()
            diag.append(dict(scene=scene,**dict(zip(KEY,key)),reachable=len(a),below8=weak.sum(),
                             insufficient_margin=close.sum(),lost_ranking=lost.sum(),
                             corrected=a.corrected.sum(),harmed=g.harmed.sum()))
    pd.DataFrame(diag).to_csv(OUT/"diagnosis.csv",index=False)
    rows,diffs = [],[]
    for scope in (*SCENES,"macro"):
        scenes = SCENES if scope=="macro" else (scope,)
        data = {key:pool([raw[s][key] for s in scenes],[1]*len(scenes)) for key in raw[scenes[0]]}
        for key,x in data.items():
            k,size,cap,geom,rule = key
            meta = dict(scope=scope,**dict(zip(KEY,key)))
            rows.append(row(meta,x))
            if rule=="base":continue
            controls = dict(original_H=(k,384,128,"H","local"),low_resolution=(k,384,cap,geom,rule),
                            few_points=(k,size,128,geom,rule),local=(k,size,cap,geom,"local"),
                            H=(k,size,cap,"H",rule),no_geometry=(k,size,cap,"matches",rule),
                            top5=(5,size,cap,geom,rule))
            for name,ref in controls.items():
                if key==ref:continue
                delta = {m:x[m]-data[ref][m] for m in ("r1","risk","corrected","harmed","realized_pct","local_ms")}
                diffs.append(row(dict(meta,control=name),delta))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/"summary.csv",index=False)
    summary[["scope"]+KEY+["r1","gain_pp","gain_pp_lo","gain_pp_hi","risk","corrected","harmed",
            "reachable","realized_pct","local_ms","total_ms","total_p95"]].to_csv(OUT/"main.csv",index=False)
    pd.DataFrame(diffs).to_csv(OUT/"contrasts.csv",index=False)
    return summary


if __name__=="__main__":
    print(summarize(evaluate()).shape)


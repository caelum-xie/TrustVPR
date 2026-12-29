"""Audit matched routing, fold exclusion, rank disagreements and CPU spot checks."""
from .exp42 import OUT,FOLD,SCENES,METHODS,FAMILIES,json,pd,np
from .exp42_report import row


def audit():
    q=pd.read_csv(OUT/"queries.csv")
    models=json.loads((OUT/"models.json").read_text())
    for name,v in models.items():
        assert set(v["scenes"])==set(SCENES)-set(FAMILIES[name])
    assert np.allclose(q.total_ms,q.global_ms+q.gate_ms+q.local_ms+q.fusion_ms)
    assert (q.pairs.gt(0)==q.call).all()
    assert (q.corrected.astype(int)-q.harmed==q.net).all()
    assert (q.groupby(["scene","i","budget"]).pairs.nunique()==1).all()
    n=q.groupby(["scene","budget","method"]).call.agg(["sum","size"]).reset_index()
    assert (n["sum"]==n["size"]*n.budget//100).all()
    joined=q[q.method=="fixed8"].merge(q[q.method=="dynamic"],on=["scene","budget","i"],suffixes=("_8","_dynamic"))
    joined["different_rank"]=joined.chosen_rank_8!=joined.chosen_rank_dynamic
    joined["different_hit"]=joined.hit_8!=joined.hit_dynamic
    joined["different_risk"]=joined.risk_8!=joined.risk_dynamic
    joined[joined.different_rank].to_csv(OUT/"dynamic_vs_8.csv",index=False)
    print(joined.groupby("budget")[["different_rank","different_hit","different_risk"]].sum())
    t=q[(q.method=="dynamic")&q.call]
    t.groupby(["scene","budget"]).weight.describe().to_csv(OUT/"weights.csv")
    print(q[(q.budget==70)&q.call].groupby("method").fusion_ms.mean())


def wall():
    w=pd.read_csv(OUT/"wall.csv")
    assert len(w)==160 and not w.duplicated(["scene","method","i"]).any()
    assert (w.groupby(["scene","i"]).common_ms.nunique()==1).all()
    rng=np.random.default_rng(42)
    raw={}
    for s in SCENES:
        a=w[w.scene==s]
        draw=np.vstack([np.arange(4),rng.integers(4,size=(1000,4))])
        for method,g in a.groupby("method"):
            assert len(g)==4
            raw[s,method]={v:g[v].to_numpy()[draw].mean(1) for v in
                           ("total_ms","common_ms","fusion_ms","replay_ms","pairs","call")}
    rows=[]
    for scope,scenes in {**{s:[s] for s in SCENES},"macro10":SCENES}.items():
        for method in METHODS:
            a=[raw[s,method] for s in scenes]
            rows.append(row(dict(scope=scope,method=method),{k:np.mean([v[k] for v in a],axis=0) for k in a[0]}))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"wall_summary.csv",index=False)
    print(d[d.scope=="macro10"]["method total_ms total_ms_lo total_ms_hi fusion_ms fusion_ms_lo fusion_ms_hi pairs call".split()].to_string(index=False))
    print(w.groupby("method")[["same_candidates","same_top1","same_path","same_choice"]].sum())


if __name__=="__main__":
    audit()
    wall()

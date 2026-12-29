"""Check fold isolation and bootstrap the separate CPU sample."""
from .exp43 import OUT,pd,np,json,SCENES,FAMILIES
from .exp43_report import row,PRIMARY


def main():
    models=json.loads((OUT/"models.json").read_text())
    for name,held in FAMILIES.items():
        assert set(models[name]["source"])==set(SCENES)-set(held)
    q=pd.read_csv(OUT/"queries.csv")
    assert not q.duplicated(["scene","budget","method","i"]).any()
    assert (q.groupby(["scene","budget","i"]).pairs.nunique()==1).all()
    g=q[(q.method=="spatial")&(q.budget==100)]
    print("active",g.geometry_ms.gt(0).sum())
    w=pd.read_csv(OUT/"wall.csv")
    assert len(w)==160 and not w.duplicated(["scene","method","i"]).any()
    assert (w.groupby(["scene","i"]).common_ms.nunique()==1).all()
    rng=np.random.default_rng(43)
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
        for method in PRIMARY:
            a=[raw[s,method] for s in scenes]
            x={k:np.mean([v[k] for v in a],axis=0) for k in a[0]}
            x["extra_ms"]=x["total_ms"]-np.mean([raw[s,"fixed8"]["total_ms"] for s in scenes],axis=0)
            rows.append(row(dict(scope=scope,method=method),x))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/"wall_summary.csv",index=False)
    print(d[d.scope=="macro10"]["method total_ms extra_ms extra_ms_lo extra_ms_hi pairs call".split()].to_string(index=False))
    print(w.groupby("method")[["same_candidates","same_top1","same_path","same_choice"]].sum())


if __name__=="__main__":
    main()

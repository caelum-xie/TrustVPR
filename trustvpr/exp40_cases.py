"""Separate candidate availability, ranking, routing, and early-stop losses."""
from .exp40 import OUT,SCENES,DEV,NEW,STRICT,pd,np


def main():
    p = pd.read_csv(OUT/"pairs.csv")
    q = pd.read_csv(OUT/"queries.csv")
    ids = ["scene","i"]
    best = p.groupby(ids).risk.min().rename("best_risk")
    full = q[(q.policy=="K10")&(q.budget==100)].set_index(ids)
    g = q[q.policy=="balanced5"].join(best,on=ids).join(full[["corrected","chosen_rank"]].rename(
        columns={"corrected":"full_fix","chosen_rank":"full_rank"}),on=ids)
    g = g[g.base_risk>0].copy()
    g["stage"] = np.select([g.corrected,g.best_risk>0,~g.full_fix,g.uncalled_fix,g.miss_stop5,g.miss_K10],
                           ["corrected","no_positive","ranking","not_called","dynamic_stop","shared_stop"],default="unexplained")
    assert not g.stage.eq("unexplained").any()
    g.to_csv(OUT/"failure_cases.csv",index=False)
    summary = []
    for name,group in {**{s:[s] for s in SCENES},"macro10":SCENES,"new7":NEW,"strict5":STRICT,"dev3":DEV}.items():
        a = g[g.scene.isin(group)]
        for b in range(10,101,10):
            x = a[a.budget==b]
            summary.append(dict(scope=name,budget=b,base_errors=len(x),reachable=sum(x.best_risk==0),
                **{s:int(x.stage.eq(s).sum()) for s in ["no_positive","ranking","not_called","dynamic_stop","shared_stop","corrected"]}))
    d = pd.DataFrame(summary)
    d.to_csv(OUT/"failure_summary.csv",index=False)
    print(d[d.budget==70].to_string(index=False))


if __name__=="__main__":
    main()

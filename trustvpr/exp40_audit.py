"""Attribute missed corrections once per scene/query/budget. Never sum across budgets."""
import pandas as pd
import numpy as np
from .exp40 import OUT,DEV,NEW,STRICT,SCENES,B
from .exp36_report import row


def audit():
    q = pd.read_csv(OUT/"queries.csv")
    assert len(q)==2556*41
    assert len(pd.read_csv(OUT/"pairs.csv"))==25560
    b = q[q.policy=="balanced5"].copy()
    assert not b.duplicated(["scene","budget","i"]).any()
    assert (b.pairs<=b.stop5_pairs).all()
    assert not (b.miss_stop5&~b.miss_K10).any()
    b["shared_miss"] = b.miss_K10 & ~b.miss_stop5
    b["all_missed"] = b.uncalled_fix | b.miss_K10
    b["k10_possible"] = b.uncalled_fix.astype(int)+b.K10_corrected
    assert (b.all_missed.astype(int)==b.uncalled_fix.astype(int)+b.shared_miss.astype(int)+b.miss_stop5.astype(int)).all()
    assert (b.corrected.astype(int)==b.k10_possible-b.all_missed.astype(int)+b.extra_K10.astype(int)).all()
    cols = "k10_possible uncalled_fix shared_miss miss_stop5 all_missed extra_K10 corrected harmed prevent_stop5 new_harm_stop5".split()
    rows = []
    for scope,group in {**{s:[s] for s in SCENES},"new7":NEW,"strict5":STRICT,"macro10":SCENES,"dev3":DEV}.items():
        g = b[b.scene.isin(group)]
        for budget,x in g.groupby("budget"):
            rows.append(dict(scope=scope,budget=budget,**x[cols].sum().to_dict(),
                            different_rank=(x.chosen_rank!=x.stop5_chosen_rank).sum(),
                            different_hit=(x.hit!=x.stop5_hit).sum(),different_risk=(x.risk!=x.stop5_risk).sum()))
    pd.DataFrame(rows).to_csv(OUT/"attribution.csv",index=False)
    t = b[b.budget==100]
    t[t.miss_K10|t.extra_K10|t.new_harm_K10|t.prevent_K10].to_csv(OUT/"unique_cases.csv",index=False)
    summary = pd.read_csv(OUT/"summary.csv")
    assert len(summary)==14*41
    assert (summary.corrected-summary.harmed==summary.net).all()
    assert (summary.call_pct-summary.budget).abs().max()<1
    print(pd.DataFrame(rows).query("budget==70").to_string(index=False))


def wall():
    w = pd.read_csv(OUT/"wall_balanced5.csv")
    assert len(w)==56
    rng = np.random.default_rng(40)
    raw = {}
    for s in NEW:
        g = w[w.scene==s].pivot(index="i",columns="policy",values="total_ms")
        assert g.shape==(4,2) and g.notna().all().all()
        ix = np.vstack([np.arange(4),rng.integers(4,size=(1000,4))])
        raw[s] = {k:g[k].to_numpy()[ix].mean(1) for k in g}
    out = []
    for scope,group in {**{s:[s] for s in NEW},"new7":NEW,"strict5":STRICT}.items():
        x = {k:np.mean([raw[s][k] for s in group],axis=0) for k in ("balanced5","stop5")}
        x["saved_pct"] = 100*(1-x["balanced5"]/x["stop5"])
        out.append(row(dict(scope=scope),x))
    pd.DataFrame(out).to_csv(OUT/"wall_summary.csv",index=False)
    print(w[["same_first","same_candidates","same_path","same_choice"]].sum())


if __name__=="__main__":
    audit()
    if (OUT/"wall_balanced5.csv").exists() and len(pd.read_csv(OUT/"wall_balanced5.csv"))==56:wall()

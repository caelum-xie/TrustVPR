"""full = EXP-38 stop5, adaptive = selected variant, both 70%. Small-sample paired wall-clock check, separate from the main block intervals."""
import numpy as np
import pandas as pd
from .exp39 import SCENES,OUT
from .exp36_report import row


def main(variant="balanced5"):
    q = pd.read_csv(OUT/f"wall_{variant}.csv")
    assert len(q)==36 and not q.duplicated(["scene","i","method"]).any()
    rng = np.random.default_rng(38)
    raw = []
    for s in SCENES:
        z = q[q.scene==s]
        draws = np.vstack([np.arange(6),rng.integers(6,size=(1000,6))])
        stats = {}
        for gate,g in z.groupby("method"):
            g = g.sort_values("i")
            assert len(g)==6
            for col in ("total_ms","replay_ms","pairs","call"):
                stats[gate+"_"+col] = g[col].to_numpy()[draws].mean(1)
        raw.append(stats)
    pooled = {k:np.mean([x[k] for x in raw],axis=0) for k in raw[0]}
    rows = []
    for scope,x in zip((*SCENES,"macro"),raw+[pooled]):
        for m in ("total_ms","replay_ms"):
            x["saved_pct_"+m] = 100*(1-x["adaptive_"+m]/x["full_"+m])
        rows.append(row(dict(scope=scope),x))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/f"wall_summary_{variant}.csv",index=False)
    print(q[["same_candidates","same_path","same_choice"]].sum())
    print(df["scope full_total_ms adaptive_total_ms adaptive_call saved_pct_total_ms saved_pct_total_ms_lo saved_pct_total_ms_hi saved_pct_replay_ms".split()].round(3).to_string(index=False))


if __name__=="__main__":
    main()

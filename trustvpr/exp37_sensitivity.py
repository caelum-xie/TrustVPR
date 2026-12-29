"""Show raw and repeat-adjusted mean latency with identical predictions."""
import numpy as np
import pandas as pd
from .exp37_report import OUT,KEY,SCENES,measures,pool,row


def main():
    runs = pd.read_csv(OUT/"queries.csv")
    repeats = pd.read_csv(OUT/"repeats.csv")
    raw = {}
    for scene in SCENES:
        draw = np.load(f"data/features/exp28/control_{scene}.npz")["ix"].astype(int)
        raw[scene] = {}
        for key,g in runs[runs.scene==scene].groupby(KEY):
            k,size,cap,geom,rule = key
            if size not in repeats["size"].values:continue
            local = g.local_ms.to_numpy(copy=True)
            np.testing.assert_array_equal(g.i,draw[0])
            p = repeats[(repeats.scene==scene)&(repeats["size"]==size)&(repeats.cap==cap)&(repeats["rank"]<=k)]
            for i,z in p.groupby("i"):
                assert len(z)==k
                local[i] = z.extract_ms.iat[0]+z.match_ms.sum()+g.select_ms.iloc[i]
                if geom!="matches":
                    local[i] += z[geom+"_ms"].sum()
            total = local+g.global_ms.to_numpy()
            raw[scene][key] = dict(original_local_ms=g.local_ms.to_numpy()[draw].mean(1),
                                   repeat_local_ms=local[draw].mean(1),repeat_total_ms=total[draw].mean(1),
                                   repeat_total_p95=np.percentile(total[draw],95,axis=1))
    rows = []
    for scope in (*SCENES,"macro"):
        scenes = SCENES if scope=="macro" else (scope,)
        for key in raw[scenes[0]]:
            stats = {m:np.mean([raw[s][key][m] for s in scenes],axis=0) for m in raw[scenes[0]][key]}
            rows.append(row(dict(scope=scope,**dict(zip(KEY,key))),stats))
    pd.DataFrame(rows).to_csv(OUT/"timing_sensitivity.csv",index=False)


if __name__=="__main__":
    main()

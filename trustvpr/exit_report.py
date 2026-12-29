"""Paired CPU latency differences and scene-macro performance for EXP-10."""
import csv
import numpy as np
from .exit_features import OUT
from .benchmark import write_table


def read(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def main():
    rows = read("timing.csv")
    scores = read("summary.csv")
    trace = read("queries.csv")
    # Same kernels for both thresholds at a given exit. Pool measured paired
    # differences by realized exit, then weight by the complete test distribution.
    baseline = {(v["scene"],v["frame"],v["repeat"]):float(v["ms"]) for v in rows if v["method"]=="full"}
    costs = {}
    for v in rows:
        if v["method"]!="full":
            d = float(v["ms"])-baseline[v["scene"],v["frame"],v["repeat"]]
            costs.setdefault(v["exit"],[]).append(d)
    write_table(OUT/"exit_cost.csv",[dict(exit=k,n=len(a),delta_ms=np.mean(a)) for k,a in costs.items()])
    result = []
    rng = np.random.default_rng(1011)
    for domain,scenes in [("Nordland",("NL1","NL2")),("Gardens Point",("GP1","GP2","GP3")),
                          ("all",("NL1","NL2","GP1","GP2","GP3"))]:
        for method in dict.fromkeys(v["method"] for v in scores):
            items = [v for v in scores if v["split"]!="validation" and v["scene"] in scenes and v["method"]==method]
            rec = dict(domain=domain,method=method)
            for k in ("r1_pct","mean_risk","severe_pct","blocks","full_pct","delta_pp"):
                rec[k] = np.mean([float(v[k]) for v in items])
            for k in ("ms","diff_ms","diff_lo","diff_hi"):
                rec[k] = None
            if method in ("full","early_50","early_90"):
                def measure(m):
                    groups = {}
                    for v in rows:
                        if v["scene"] in scenes and v["method"]==m:
                            groups.setdefault((v["scene"],v["frame"]),[]).append(float(v["ms"]))
                    assert len(groups)==16*len(scenes) and all(len(x)==2 for x in groups.values())
                    return np.array([np.mean(groups[k]) for k in sorted(groups)]).reshape(len(scenes),16)
                x = measure(method)
                delta = x-measure("full")
                boot = np.mean([rng.choice(d,(2000,16)).mean(1) for d in delta],0)
                rec.update(ms=x.mean(),diff_ms=delta.mean(),diff_lo=np.percentile(boot,2.5),diff_hi=np.percentile(boot,97.5))
            rec["estimated_diff_ms"] = None
            if method.startswith("early_"):
                rec["estimated_diff_ms"] = np.mean([np.mean([np.mean(costs[v["exit"]]) for v in trace
                    if v["scene"]==e and v["method"]==method and v["split"]!="validation"]) for e in scenes])
            result.append(rec)
    write_table(OUT/"macro.csv",result)


if __name__=="__main__":
    main()

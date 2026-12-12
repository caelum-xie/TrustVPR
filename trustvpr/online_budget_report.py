"""Audit the T4 stream and report fixed versus causal margin allocation."""
from collections import defaultdict
import csv
import hashlib
import json

import numpy as np

from .budget_pareto import SRC, POOLS, dominates, read
from .online_budget import BUDGETS, OUT, MarginBudget, thresholds

SIZES = {"NL1": 340, "NL2": 340, "GP1": 200, "GP2": 200, "GP3": 200}
SCOPES = {POOLS[0]: ("NL1", "NL2"), POOLS[1]: ("GP1", "GP2", "GP3")}
CONFIGS = [("always_dinov2", 0), ("always_salad", 100)] + [
    (p, b) for b in BUDGETS for p in ("fixed", "online")]


def save(name, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit():
    protocol = json.loads((OUT/"protocol.json").read_text())
    assert protocol["threshold_sha256"] == hashlib.sha256((SRC/"thresholds.csv").read_bytes()).hexdigest()
    t = thresholds()
    data = defaultdict(list)
    for r in read(OUT/"per_query.csv"):
        data[r["experiment"], r["policy"], int(r["budget_pct"])].append(r)
    assert len(data) == len(SIZES)*len(CONFIGS)
    for exp, n in SIZES.items():
        first = data[exp, "always_dinov2", 0]
        second = data[exp, "always_salad", 100]
        frames = [int(r["query_frame"]) for r in first]
        assert len(frames) == n and frames == sorted(set(frames))
        if exp.startswith("NL"):
            assert frames == list(range(251, 591))
        margins = [r["margin"] for r in data[exp, "fixed", 10]]
        for p, b in CONFIGS:
            rows = data[exp, p, b]
            assert len(rows) == n
            ctl = MarginBudget(n, b, t) if p == "online" else None
            for i, r in enumerate(rows):
                assert int(r["position"]) == i+1 and int(r["query_frame"]) == frames[i]
                assert np.isfinite(float(r["latency_ms"])) and float(r["latency_ms"]) > 0
                if p in ("fixed", "online"):
                    assert r["margin"] == margins[i] and r["first_frame"] == first[i]["predicted_frame"]
                    score = float(r["margin"])
                    call = ctl.step(score) if ctl else score < t[b]
                    cut = ctl.cut if ctl else t[b]
                    assert (float(r["threshold"]) if r["threshold"] else None) == cut
                    if ctl:
                        assert int(r["quota_left"]) == ctl.quota and r["mode"] == ctl.mode
                else:
                    call = b == 100
                assert int(r["salad_called"]) == call
                assert r["predicted_frame"] == (second if call else first)[i]["predicted_frame"]
                assert int(r["correct"]) == (abs(int(r["predicted_frame"])-frames[i]) <= 2)
            if ctl:
                assert ctl.left == ctl.quota == 0
    return data


def random_adjustment(data, exp, b):
    """Expected hits if the fixed route is uniformly topped up or trimmed to quota."""
    fixed = data[exp, "fixed", b]
    delta = len(fixed)*b//100 - sum(int(r["salad_called"]) for r in fixed)
    hits = sum(int(r["correct"]) for r in fixed)
    if not delta:
        return hits
    other = data[exp, "always_salad", 100] if delta > 0 else data[exp, "always_dinov2", 0]
    changes = [int(a["correct"])-int(f["correct"]) for a, f in zip(other, fixed, strict=True)
               if int(f["salad_called"]) == (delta < 0)]
    return hits + abs(delta)*sum(changes)/len(changes)


def compute(data):
    summaries, comparisons = [], []
    for scope, names in {**SCOPES, **{e: [e] for e in SIZES}}.items():
        group = []
        def samples(p, b):
            return [r for exp in names for r in data[exp, p, b]]
        for p, b in CONFIGS:
            rows = samples(p, b)
            n = len(rows)
            calls = sum(int(r["salad_called"]) for r in rows)
            correct = sum(int(r["correct"]) for r in rows)
            lat = [float(r["latency_ms"]) for r in rows]
            group.append(dict(experiment=scope, policy=p, budget_pct=b, queries=n,
                              correct=correct, recall_at_1=correct/n, salad_calls=calls,
                              salad_call_rate=calls/n, budget_error_pp=(100*calls-b*n)/n,
                              mean_latency_ms=np.mean(lat), p50_ms=np.median(lat), p95_ms=np.percentile(lat,95),
                              must_call=sum(r["mode"] == "must_call" for r in rows),
                              exhausted=sum(r["mode"] == "exhausted" for r in rows)))
        for row in group:
            for key, cost in (("pareto_calls", "salad_call_rate"), ("pareto_latency", "mean_latency_ms")):
                row[key] = int(not any(dominates(other, row, [cost]) for other in group))
        summaries.extend(group)
        for b in BUDGETS:
            fixed, online = [r for r in group if r["budget_pct"] == b]
            pairs = list(zip(samples("fixed", b), samples("online", b), strict=True))
            random_hit = (1-b/100)*group[0]["recall_at_1"] + b/100*group[1]["recall_at_1"]
            adjusted = sum(random_adjustment(data, e, b) for e in names)/len(pairs)
            comparisons.append(dict(experiment=scope, budget_pct=b, fixed_threshold=thresholds()[b],
                **{r["policy"]+"_"+k: r[k] for r in (fixed, online)
                   for k in ("recall_at_1", "salad_call_rate", "budget_error_pp", "mean_latency_ms")},
                recall_delta_pp=100*(online["correct"]-fixed["correct"])/len(pairs),
                latency_delta_ms=online["mean_latency_ms"]-fixed["mean_latency_ms"],
                gained=sum(a["correct"] < c["correct"] for a,c in pairs),
                lost=sum(a["correct"] > c["correct"] for a,c in pairs),
                boundary_changes=sum(c["mode"] != "quantile" and a["salad_called"] != c["salad_called"]
                                     for a,c in pairs),
                equal_quota_random_expected_recall=random_hit,
                adjusted_fixed_expected_recall=adjusted,
                online_minus_adjusted_fixed_pp=100*(online["recall_at_1"]-adjusted),
                online_minus_random_pp=100*(online["recall_at_1"]-random_hit)))
    save("summary", summaries)
    save("comparison", comparisons)
    save("pareto_fronts", [r for r in summaries if r["pareto_calls"] or r["pareto_latency"]])
    return summaries, comparisons


def plot(rows, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    colors = {"fixed": "#2469a4", "online": "#ce5418", "always_dinov2": "#18534d", "always_salad": "#18534d"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    for i, scope in enumerate(POOLS):
        group = [r for r in rows if r["experiment"] == scope]
        for j, (cost, flag, label) in enumerate((
                ("salad_call_rate", "pareto_calls", "Actual SALAD call rate (%)"),
                ("mean_latency_ms", "pareto_latency", "Mean measured latency (ms/query)"))):
            ax = axes[i, j]
            def xy(r):
                return r[cost]*(1 if j else 100), r["recall_at_1"]*100
            points = sorted(xy(r) for r in group if r[flag])
            ax.plot(*zip(*points), color="#4d6174", lw=1.5, zorder=1)
            for r in group:
                x, y = xy(r)
                c = colors[r["policy"]]
                base = r["policy"].startswith("always")
                ax.scatter(x, y, marker="D" if base else ("s" if r["policy"]=="online" else "o"),
                           s=56 if not base else 68, fc=c if r[flag] else "white", ec=c, lw=1.6, zorder=3)
                if not j and r["policy"]=="online" and r["budget_pct"] in (20, 50, 80):
                    ax.annotate(str(r["budget_pct"])+"%", (x, y), xytext=(6,-14),
                                textcoords="offset points", color=c, fontsize=9, weight="bold")
            ax.set_title(scope, loc="left", weight="bold", color="#16334d")
            ax.set_xlabel(label)
            ax.set_ylabel("Recall@1 (%)")
            ax.set_ylim((33,104) if i == 0 else (68,95))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.grid(color="#e1e8ee", lw=.7)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
    legend = [Line2D([], [], marker=m, ls="none", color=colors[p], label=l)
              for m,p,l in [("o","fixed","Fixed threshold"),("s","online","Online quota"),
                            ("D","always_salad","Standalone models")]]
    legend.append(Line2D([], [], color="#4d6174", label="Pareto frontier"))
    fig.legend(handles=legend, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5,.938))
    fig.suptitle("TrustVPR   /   DINOv2 margin routing to SALAD", fontsize=17, weight="bold", y=.97)
    fig.subplots_adjust(top=.84, bottom=.13, left=.075, right=.97, hspace=.42, wspace=.19)
    fig.text(.075,.04,"Filled markers are non-dominated. Diamonds show DINOv2 alone and SALAD alone. "
             "All points use the same T4 session.", fontsize=10, color="#364c60")
    fig.savefig(OUT/"pareto.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12,7.3), sharex=True, sharey="row")
    for i, scope in enumerate(POOLS):
        group = [r for r in comparisons if r["experiment"]==scope]
        ax, bx = axes[:,i]
        ax.set_title(scope, loc="left", weight="bold")
        for p in ("fixed","online"):
            ax.plot(BUDGETS,[r[p+"_budget_error_pp"] for r in group], marker="o",
                    lw=2, color=colors[p], label=p.capitalize())
        for k,l,c in [("recall_delta_pp","vs fixed threshold",colors["fixed"]),
                      ("online_minus_random_pp","vs random allocation",colors["online"]),
                      ("online_minus_adjusted_fixed_pp","vs random top-up","#157764")]:
            bx.plot(BUDGETS,[r[k] for r in group],marker="o",color=c,label=l,lw=2)
        bx.axhline(0, color="#596772", lw=.8)
        bx.set_xticks(BUDGETS)
        bx.set_xlabel("Target SALAD calls (%)")
        for a in (ax,bx):
            a.spines[:].set_visible(False)
            a.grid(color="#e1e8ee", lw=.7)
            a.set_axisbelow(True)
    axes[0,0].set_ylabel("Actual minus target (pp)")
    axes[1,0].set_ylabel("Online Recall@1 gain (pp)")
    axes[0,1].legend(frameon=False,loc="lower left")
    axes[1,0].legend(frameon=False,loc="upper left",fontsize=9,ncol=3, columnspacing=1)
    axes[1,0].set_ylim(-1.3,8.5)
    fig.suptitle("Budget drift and accuracy gain", fontsize=16, weight="bold")
    fig.tight_layout(pad=2)
    fig.savefig(OUT/"budget_drift.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(*compute(audit()))

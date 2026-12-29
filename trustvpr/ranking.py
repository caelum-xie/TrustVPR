"""EXP-02. Compare offline priority rankings on the frozen EXP-01 streams."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import oracle_gap as og

OUT = Path("results/ranking")
GATES = ("margin", "gain")
METRICS = ("spearman", "ndcg", "precision", "capture", "harm_selection", "harm_share", "r1")
B = np.array(og.BUDGETS)


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y != 0)


def correlation(x, y):
    def center(z):
        ranks = rankdata(z, axis=1)
        return ranks - ranks.mean(1, keepdims=True)
    u, v = center(x), center(y)
    return ratio((u*v).sum(1), np.sqrt((u*u).sum(1)*(v*v).sum(1)))


def measure(priority, delta, first):
    n = delta.shape[1]
    k = n * B // 100
    order = np.argsort(-priority, axis=1, kind="stable")
    actual = np.take_along_axis(delta, order, axis=1)
    ideal = np.sort(delta, axis=1)[:, ::-1]
    discount = 1 / np.log2(np.arange(n) + 2)
    def prefix(x):
        return x.cumsum(1)[:, k-1]
    return dict(rho=correlation(priority, delta)[:, None], dcg=prefix((actual+1)*discount),
                idcg=prefix((ideal+1)*discount), picked=prefix(actual == 1),
                harmed=prefix(actual == -1), plus=(delta == 1).sum(1, keepdims=True),
                minus=(delta == -1).sum(1, keepdims=True), base=first.sum(1, keepdims=True),
                k=k, n=n)


def pool(parts):
    # All routes in each pool have equal lengths. Preserve route-level quotas.
    def total(key):
        return sum(p[key] for p in parts)
    plus, minus, k = total("plus"), total("minus"), total("k")
    a, h = total("picked"), total("harmed")
    hits = total("base") + a - h
    values = dict(spearman=np.broadcast_to(total("rho")/len(parts), a.shape),
                  ndcg=ratio(total("dcg"), total("idcg")), precision=a/k,
                  capture=ratio(a, plus), harm_selection=ratio(h, minus),
                  harm_share=h/k, r1=hits/total("n"))
    return values, dict(queries=total("n"), correctable=plus[0, 0], corruptible=minus[0, 0],
                        calls=k, picked=a[0], harmed=h[0], missed=plus[0, 0]-a[0],
                        neutral=k-a[0]-h[0], hits=hits[0])


def interval(row, key, x):
    valid = x[1:][np.isfinite(x[1:])]
    row[key] = x[0] if np.isfinite(x[0]) else ""
    row[key+"_valid"] = len(valid)
    lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else ("", "")
    row[key+"_lo95"], row[key+"_hi95"] = lo, hi


def save(name, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load():
    path = og.SRC / "per_query.csv"
    proto = json.loads((og.OUT / "protocol.json").read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == proto["source_sha256"]
    raw = {}
    for r in og.read(path):
        if r["architecture"] == "salad" or (r["architecture"] in og.ARCH and
                r["control"] == "online" and r["budget_pct"] == "50"):
            key = r["experiment"], r["architecture"], r["gate"]
            raw.setdefault(key, []).append(r)
    return raw


def process(raw, e, arch, idx, cases):
    direct = raw[e, "salad", "none"]
    n = og.SIZES[e]
    q = np.array([int(r["query_frame"]) for r in direct])
    assert len(np.unique(q)) == len(q) == n and np.all(np.diff(q) > 0)
    full = np.array([int(r["predicted_frame"]) for r in direct])
    first = np.array([int(r["first_frame"]) for r in raw[e, arch, "gain"]])
    base = (abs(first-q) <= 2).astype(int)
    delta = (abs(full-q) <= 2).astype(int) - base
    results, ranks, scores = {}, {}, {}
    for gate in GATES:
        rr = raw[e, arch, gate]
        assert [int(r["query_frame"]) for r in rr] == q.tolist()
        assert [int(r["first_frame"]) for r in rr] == first.tolist()
        scores[gate] = np.array([float(r["score"]) for r in rr])
        assert np.isfinite(scores[gate]).all()
        priority = scores[gate] * (-1 if gate == "margin" else 1)
        ranks[gate] = np.argsort(np.argsort(-priority, kind="stable")) + 1
        results[gate] = measure(priority[idx], delta[idx], base[idx])
    for i in range(n):
        cases.append(dict(experiment=e, architecture=arch, query_frame=q[i], first_frame=first[i],
                          full_frame=full[i], first_error=abs(first[i]-q[i]), full_error=abs(full[i]-q[i]),
                          delta=delta[i], margin=scores["margin"][i], gain=scores["gain"][i],
                          margin_rank=ranks["margin"][i], gain_rank=ranks["gain"][i], queries=n))
    return results


def plot(rows, names, arch, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(names), 5, figsize=(16, 2.52*len(names)+1.55))
    titles = ["Spearman (full list)", "NDCG@K", "Precision@K", "Correction capture", "Harm selection ↓"]
    colors = {"margin": "#ae5716", "gain": "#006f85"}
    for i, (scene, model) in enumerate(names):
        for j, m in enumerate(METRICS[:5]):
            ax = axes[i, j]
            for g in GATES:
                part = [r for r in rows if (r["experiment"],r["architecture"],r["gate"]) == (scene,model,g)]
                if part[0][m] == "":
                    if g == "gain":
                        ax.text(.5,.5,"No harmful switches", ha="center", transform=ax.transAxes)
                    continue
                y, lo, hi = [np.array([r[m+s] for r in part]) for s in ("","_lo95","_hi95")]
                ax.fill_between(B, lo, hi, color=colors[g], alpha=.12)
                ax.plot(B, y, "o-" if g=="gain" else "s--", ms=3.5, color=colors[g], lw=1.7)
            if j == 0:
                ax.set_ylabel(scene.split()[0]+" / "+("Dual" if model=="separate" else "Shared"),
                              fontweight="bold")
                ax.axhline(0, lw=.7, color="#8b939a")
            if j == 4:
                ax.text(.04,.9,"n = "+str(part[0]["corruptible"]),transform=ax.transAxes,fontsize=9,
                        bbox=dict(facecolor="white",alpha=.8,edgecolor="none"))
            if not i:
                ax.set_title(titles[j], fontsize=12, weight="bold",pad=9)
            ax.set_ylim(*[(-.26,.68),(.35,1.04),(-.04,1.06),(-.04,1.06),(-.04,1.06)][j])
            ax.set_xticks(B[::2])
            ax.grid(axis="y",alpha=.2)
            ax.spines[["top","right"]].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0],color=colors["margin"],ls="--",marker="s",label="Small margin first"),
               Line2D([0],[0],color=colors["gain"],marker="o",label="High predicted gain first")]
    h = fig.get_figheight()
    fig.suptitle("EXP-02   /   "+arch+"   •   Offline ranking quality",y=1-.07/h,fontsize=18,weight="bold")
    fig.legend(handles=handles,ncol=2,loc="upper center",bbox_to_anchor=(.5,1-.39/h),frameon=False)
    fig.text(.5,.11/h,"Full aggregation budget (%)   •   Shading: pointwise 95% block intervals   •   Harm selection is conditional on n harmful queries",ha="center")
    fig.tight_layout(rect=(0,.36/h,1,1-.86/h))
    fig.savefig(OUT/filename,dpi=150)
    plt.close(fig)


def diagnose(cases):
    rows = []
    for (e, arch), group in group_cases(cases).items():
        for b in B:
            k = len(group)*b//100
            for gate in GATES:
                other = "gain" if gate == "margin" else "margin"
                for delta, label in ((1, "missed_correction"), (-1, "selected_harm")):
                    sub = [r for r in group if r["delta"] == delta and (r[gate+"_rank"] > k) == (delta == 1)]
                    err = "first_error" if delta == 1 else "full_error"
                    rows.append(dict(experiment=e, architecture=arch, budget_pct=b, gate=gate,
                                     error=label, count=len(sub),
                                     same_error_other_gate=sum((r[other+"_rank"] > k) == (delta == 1) for r in sub),
                                     frames_3_5=sum(r[err] <= 5 for r in sub),
                                     frames_6_20=sum(5 < r[err] <= 20 for r in sub),
                                     frames_over_20=sum(r[err] > 20 for r in sub)))
    save("errors", rows)


def group_cases(cases):
    groups = {}
    for r in cases:
        groups.setdefault((r["experiment"],r["architecture"]), []).append(r)
    return groups


def run():
    if not __debug__:
        raise RuntimeError("Enable assertions for EXP-01 audits")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load()
    rng = np.random.default_rng(og.SEED)
    data, cases, rows, contrasts = {}, [], [], []
    for names in og.SCOPES.values():
        idx = og.samples(og.SIZES[names[0]], rng)
        for e in names:
            for arch in og.ARCH:
                data[e, arch] = process(raw, e, arch, idx, cases)
    expected = {(r["experiment"], r["architecture"], int(r["budget_pct"])): int(r["gain_offline_hits"])
                for r in og.read(og.OUT / "summary.csv")}
    for name, names in og.GROUPS.items():
        for arch in og.ARCH:
            stats = {g: pool([data[e, arch][g] for e in names]) for g in GATES}
            for j, b in enumerate(B):
                common = dict(experiment=name, architecture=arch, budget_pct=b)
                for g, (values, counts) in stats.items():
                    row = dict(common, gate=g)
                    row.update({k: v[j] if np.ndim(v) else v for k, v in counts.items()})
                    if g == "gain":
                        assert row["hits"] == expected[name, arch, b]
                    for m in METRICS:
                        interval(row, m, values[m][:, j])
                    rows.append(row)
                diff = dict(common)
                for m in METRICS:
                    interval(diff, m, stats["gain"][0][m][:, j] - stats["margin"][0][m][:, j])
                contrasts.append(diff)
    save("summary", rows)
    save("gain_minus_margin", contrasts)
    save("per_query", cases)
    diagnose(cases)
    plot(rows, [(e,a) for e in og.SCOPES for a in og.ARCH], "Dataset pools", "overview.png")
    for a in og.ARCH:
        plot(rows, [(e,a) for e in og.SIZES], a.capitalize()+" backbone", a+".png")
    protocol = dict(block_frames=og.BLOCK, seed=og.SEED, replicates=og.REPS, budgets=og.BUDGETS,
                    input_sha256=hashlib.sha256((og.SRC/"per_query.csv").read_bytes()).hexdigest(),
                    ranking="offline per route, stable ties, ascending margin or descending gain",
                    relevance="delta + 1, linear, discount 1/log2(rank+1)", tolerance=2,
                    intervals="paired route blocks, percentile 95%, undefined samples excluded")
    (OUT/"protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf8")
    print(len(rows), len(contrasts), len(cases))


if __name__ == "__main__":
    run()

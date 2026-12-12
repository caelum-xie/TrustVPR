"""Validation-only selection under SALAD call budgets and held-out Pareto analysis."""
import csv
import json
from pathlib import Path

import numpy as np

SRC = Path("results/cascade_compare")
OUT = Path("results/budget_pareto")
MODELS = ("resnet18", "dinov2")
GATES = ("max_similarity", "top1_top2_margin", "logistic_regression")
POOLS = ("Nordland test", "Gardens Point external")
GROUPS = (*POOLS, "NL1", "NL2", "GP1", "GP2", "GP3")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validation_salad():
    protocol = json.loads((SRC / "protocol.json").read_text())
    root = Path("data/features/salad") / protocol["archive_md5"]["Nordland"]
    ids = np.arange(616, 956)
    banks = []
    for name in ("summer", "winter"):
        with np.load(root / (name + ".npz")) as data:
            meta = json.loads(str(data["metadata"]))
            assert meta["checkpoint_sha256"] == protocol["models"]["salad"]["checkpoint_sha256"]
            mask = np.isin(data["frame_ids"], ids)
            np.testing.assert_array_equal(data["frame_ids"][mask], ids)
            x = data["descriptors"][mask]
            banks.append(x / np.linalg.norm(x, axis=1, keepdims=True))
    scores = banks[1] @ banks[0].T
    return {(exp, int(i)): int(j) for exp, sim in (("NL1", scores), ("NL2", scores.T))
            for i, j in zip(ids, ids[sim.argmax(axis=1)], strict=True)}


def select():
    salad = validation_salad()
    scores = read(SRC / "validation_scores.csv")
    thresholds = read(SRC / "thresholds.csv")
    candidates = []
    for model in MODELS:
        data = [r for r in scores if r["first_stage"] == model]
        keys = [(r["experiment"], int(r["query_frame"])) for r in data]
        assert len(keys) == 680 and set(keys) == set(salad)
        first = np.array([int(r["first_stage_frame"]) for r in data])
        second = np.array([salad[k] for k in keys])
        truth = np.array([i for _, i in keys])
        for r in thresholds:
            if r["first_stage"] != model or r["experiment"] != "pooled":
                continue
            gate = r["policy"]
            route = np.array([float(row[gate]) < float(r["threshold"]) for row in data])
            assert route.sum() == int(r["salad_calls"])
            hit = abs(np.where(route, second, first) - truth) <= 2
            candidates.append(dict(first_stage=model, policy=gate, threshold=r["threshold"],
                                   target=float(r["target_rate"]), val_calls=int(route.sum()),
                                   val_rate=route.mean(), val_recall=hit.mean()))
    assert len(candidates) == 54
    save("validation_candidates", candidates)
    selected = []
    for pct in range(10, 100, 10):
        def rank(r):
            return (-r["val_recall"], r["val_calls"], MODELS.index(r["first_stage"]), GATES.index(r["policy"]))
        winners = [min((r for r in candidates if r["first_stage"] == m and r["val_calls"] <= 680*pct//100),
                       key=rank) for m in MODELS]
        best = min(winners, key=rank)
        selected.extend(dict(budget=pct/100, **r, best_on_validation=int(r is best)) for r in winners)
    save("frozen_selection", selected)
    return selected


def dominates(a, b, costs):
    return (a["recall_at_1"] >= b["recall_at_1"] and all(a[k] <= b[k] for k in costs)
            and (a["recall_at_1"] > b["recall_at_1"] or any(a[k] < b[k] for k in costs)))


def evaluate(selected):
    summary = read(SRC / "summary.csv")
    lookup = {(r["experiment"], r["first_stage"], r["policy"], float(r["validation_target_rate"] or 0)): r
              for r in summary}
    rows = []
    configs = selected + [dict.fromkeys(selected[0], "") | dict(first_stage=model, policy="always_"+model)
                          for model in (*MODELS, "salad")]
    for exp in GROUPS:
        group = []
        for cfg in configs:
            m = cfg["first_stage"]
            r = lookup[exp, MODELS[0] if m == "salad" else m, cfg["policy"], cfg["target"] or 0]
            assert r["threshold"] == cfg["threshold"]
            rate = float(r["salad_call_rate"])
            budget = cfg["budget"]
            label = m if not budget else f"{m}_{round(100*budget)}"
            group.append(dict(experiment=exp, config=label, **cfg, queries=int(r["queries"]),
                              recall_at_1=float(r["recall_at_1"]), salad_call_rate=rate,
                              over_budget_pp=(rate-budget)*100 if budget else "",
                              mean_latency_ms=float(r["mean_latency_ms"]),
                              recall_drop_vs_salad_pp=float(r["recall_drop_vs_salad_pp"]),
                              latency_delta_vs_salad_ms=float(r["latency_delta_vs_salad_ms"])))
        for r in group:
            for name, costs in (("calls", ["salad_call_rate"]), ("latency", ["mean_latency_ms"]),
                                ("joint", ["salad_call_rate", "mean_latency_ms"])):
                r["pareto_"+name] = int(not any(dominates(a, r, costs) for a in group))
        rows.extend(group)
    save("evaluation", rows)
    save("pareto_fronts", [r for r in rows if r["pareto_calls"] or r["pareto_latency"]])
    return rows


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    palette = {"resnet18": "#136ba3", "dinov2": "#c35814", "salad": "#047862"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    for i, exp in enumerate(POOLS):
        data = [r for r in rows if r["experiment"] == exp]
        for j, (cost, flag, xlabel) in enumerate([
                ("salad_call_rate", "pareto_calls", "Actual SALAD calls (%)"),
                ("mean_latency_ms", "pareto_latency", "Measured mean latency (ms/query)")]):
            ax = axes[i, j]
            def point(r):
                return r[cost]*(100 if j == 0 else 1), r["recall_at_1"]*100
            front = sorted(point(r) for r in data if r[flag])
            ax.plot(*zip(*front), color="#42576c", lw=1.3, zorder=1)
            for r in data:
                x, y = point(r)
                c = palette[r["first_stage"]]
                ax.scatter(x, y, s=65 if r[flag] else 39, marker="o" if r["budget"] else "D",
                           facecolor=c if r[flag] else "white", edgecolor=c, lw=1.4, zorder=3)
                if r["first_stage"] == "dinov2" and r["budget"] in (.1, .4, .5, .8):
                    dx, dy = (5, -14)
                    if not j and r["budget"] == .4:
                        dx, dy = (5, -17) if i else (-27, 7)
                    if i and not j and r["budget"] == .8:
                        dx, dy = (-26, 6)
                    if i and r["budget"] == .1:
                        dx, dy = (2, -16)
                    ax.annotate(f'{r["budget"]:.0%}', (x, y), xytext=(dx, dy),
                                textcoords="offset points", fontsize=9, color=c, weight="bold")
            ax.set_title(exp, loc="left", weight="bold", color="#24394c")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Recall@1 (%)")
            ax.set_ylim((12, 104) if not i else (48, 96))
            ax.grid(color="#e1e8ee", lw=.7)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
    handles = [Line2D([], [], color=c, marker="o" if m != "salad" else "D", ls="none", label=l)
               for (m, c), l in zip(palette.items(), ["ResNet18", "DINOv2", "SALAD"])]
    handles.append(Line2D([], [], color="#42576c", marker="o", label="Pareto frontier"))
    fig.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5,.944))
    fig.suptitle("TrustVPR   /   Accuracy vs. inference cost", weight="bold", fontsize=17, y=.975)
    fig.subplots_adjust(top=.84, bottom=.13, left=.075, right=.975, hspace=.40, wspace=.19)
    fig.text(.075,.04,"Diamonds: standalone models. Circles: frozen cascades. Filled markers: non-dominated. "
             "Labels: selected DINOv2 validation budgets.", fontsize=10, color="#364c60")
    fig.savefig(OUT / "pareto.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    selection = select()
    results = evaluate(selection)
    plot(results)

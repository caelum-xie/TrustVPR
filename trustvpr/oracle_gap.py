"""Exact-quota diagnostics on frozen T4 predictions, with paired route block bootstrap."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .online_budget import BUDGETS, WINDOW, MarginBudget
from .online_budget_report import SCOPES, SIZES
from .budget_pareto import read

SRC = Path("results/ablation")
OUT = Path("results/oracle_gap")
ARCH = ("separate", "shared")
GROUPS = {**SCOPES, **{s: (s,) for s in SIZES}}
POLICIES = ("margin_online", "gain_online", "gain_offline", "oracle")
DIFFS = {"margin_gap": (3, 0), "gain_gap": (3, 1), "ranking_gap": (3, 2),
         "offline_minus_online": (2, 1), "gain_minus_margin": (1, 0)}
REPS, BLOCK, SEED = 2000, 20, 42


def online(scores, prior):
    """Vectorize MarginBudget over replicates and all budgets. Lower scores win."""
    rows, n = scores.shape
    hist = np.empty((rows, WINDOW))
    hist[:, :len(BUDGETS)] = [prior[b] for b in BUDGETS]
    quota = np.tile(n * np.array(BUDGETS) // 100, (rows, 1))
    calls = np.empty((rows, len(BUDGETS), n), bool)
    for t in range(n):
        size = min(WINDOW, len(BUDGETS) + t)
        past = np.sort(hist[:, :size], axis=1)
        pos = (size - 1) * quota / (n - t)
        i = np.minimum(pos.astype(int), size - 2)
        low = np.take_along_axis(past, i, axis=1)
        high = np.take_along_axis(past, i + 1, axis=1)
        cut = low + (pos - i) * (high - low)
        calls[:, :, t] = (quota == n - t) | ((quota > 0) & (scores[:, t, None] < cut))
        quota -= calls[:, :, t]
        hist[:, (len(BUDGETS) + t) % WINDOW] = scores[:, t]
    assert not quota.any()
    return calls


def ranked(delta, score):
    """Net hits from exact top-k, preserving arrival order for tied scores."""
    order = np.argsort(-score, axis=1, kind="stable")
    gains = np.take_along_axis(delta, order, axis=1).cumsum(axis=1)
    return gains[:, delta.shape[1] * np.array(BUDGETS) // 100 - 1]


def samples(n, rng):
    assert n % BLOCK == 0
    blocks = rng.integers(n // BLOCK, size=(REPS, n // BLOCK))
    idx = (blocks[:, :, None] * BLOCK + np.arange(BLOCK)).reshape(REPS, n)
    return np.vstack([np.arange(n), idx])


def evaluate(raw, priors, idx, scene, arch):
    n = SIZES[scene]
    direct = raw[scene, "salad", "none", 100]
    frames = [int(r["query_frame"]) for r in direct]
    assert len(set(frames)) == len(frames) == n and frames == sorted(frames)
    full = np.array([int(r["predicted_frame"]) for r in direct])
    y = (abs(full - frames) <= 2).astype(int)
    assert y.tolist() == [int(r["correct"]) for r in direct]
    ref = raw[scene, arch, "gain", 50]
    first = np.array([int(r["first_frame"]) for r in ref])
    base = (abs(first - frames) <= 2).astype(int)
    delta = (y - base)[idx]
    hits = []
    for gate in ("margin", "gain"):
        scores = np.array([float(r["score"]) for r in raw[scene, arch, gate, 50]])
        assert np.isfinite(scores).all()
        prior = priors["margin"][arch] if gate == "margin" else priors[arch]
        prior = {int(k): v for k, v in prior.items()}
        signed = scores if gate == "margin" else -scores
        calls = online(signed[idx], prior)
        hits.append((calls * delta[:, None, :]).sum(axis=2))
        for j, b in enumerate(BUDGETS):
            ctl = MarginBudget(n, b, prior)
            mask = calls[0, j]
            assert mask.tolist() == [ctl.step(v) for v in signed]
            if b in (20, 50, 80):
                rr = raw[scene, arch, gate, b]
                assert [int(r["query_frame"]) for r in rr] == frames
                assert [int(r["first_frame"]) for r in rr] == first.tolist()
                assert [float(r["score"]) for r in rr] == scores.tolist()
                assert [int(r["full_called"]) for r in rr] == mask.tolist()
                assert [int(r["predicted_frame"]) for r in rr] == np.where(mask, full, first).tolist()
                assert [int(r["correct"]) for r in rr] == np.where(mask, y, base).tolist()
        if gate == "gain":
            hits.append(ranked(delta, scores[idx]))
    hits.append(ranked(delta, delta))
    out = np.stack(hits, axis=2) + base[idx].sum(axis=1)[:, None, None]
    assert (out[:, :, 3:] >= out).all()
    return out


def summarize(results):
    rows = []
    for scene, names in GROUPS.items():
        n = sum(SIZES[e] for e in names)
        for arch in ARCH:
            hits = sum(results[e, arch] for e in names)
            for j, b in enumerate(BUDGETS):
                row = dict(experiment=scene, architecture=arch, budget_pct=b, queries=n,
                           calls=sum(SIZES[e] * b // 100 for e in names),
                           online_source="T4_verified" if b in (20, 50, 80) else "score_replay")
                def add(key, values):
                    pct = 100 * values / n
                    row[key] = pct[0]
                    row[key + "_lo95"], row[key + "_hi95"] = np.percentile(pct[1:], [2.5, 97.5])
                for k, policy in enumerate(POLICIES):
                    row[policy + "_hits"] = hits[0, j, k]
                    add(policy + "_r1_pct", hits[:, j, k])
                for key, (a, c) in DIFFS.items():
                    add(key + "_pp", hits[:, j, a] - hits[:, j, c])
                rows.append(row)
    return rows


def plot(rows, names, filename):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(names), 2, figsize=(12, 3.05 * len(names) + 1.4),
                             sharex=True, sharey=True)
    curves = [("margin_gap", "Online margin gap", "#657489"),
              ("gain_gap", "Online gain gap", "#1559ad"),
              ("ranking_gap", "Offline gain gap", "#00816e"),
              ("offline_minus_online", "Offline minus online gain", "#c24f1c")]
    for i, name in enumerate(names):
        for j, arch in enumerate(ARCH):
            ax = axes[i, j]
            select = [r for r in rows if r["experiment"] == name and r["architecture"] == arch]
            ax.axhline(0, color="#485464", lw=1)
            for k, (metric, label, color) in enumerate(curves):
                key = metric + "_pp"
                values, low, high = [[r[key + suffix] for r in select]
                                     for suffix in ("", "_lo95", "_hi95")]
                ax.plot(BUDGETS, values, "o-" if k in (1, 3) else "--", ms=4,
                        color=color, lw=1.9, label=label)
                if k >= 2:
                    ax.fill_between(BUDGETS, low, high, color=color, alpha=.13)
            ax.set_title(name + "  /  " + ("Dual backbone" if not j else "Shared backbone"),
                         loc="left", weight="bold", fontsize=11)
            ax.set_xticks(BUDGETS)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            if not j:
                ax.set_ylabel("Recall@1 difference (pp)")
            if i == len(names) - 1:
                ax.set_xlabel("Full SALAD budget (%)")
    fig.suptitle("Where does the gap to Oracle come from?", y=1-.09/fig.get_figheight(),
                 fontsize=17, weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, 1-.45/fig.get_figheight()), ncol=4, frameon=False)
    fig.text(.5, .08/fig.get_figheight(),
             "Gap = Oracle minus policy. Shading shows pointwise 95% paired block intervals for the green and orange curves.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .31/fig.get_figheight(), 1, 1-.92/fig.get_figheight()))
    fig.savefig(OUT / filename, dpi=160)
    plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable route audits")
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {"margin": SRC / "calibration.json",
             "shared": Path("results/shared_backbone/models.json"),
             "separate": Path("results/gain_routing/models.json")}
    proto = json.loads((SRC / "protocol.json").read_bytes())
    priors = {}
    for k, path in paths.items():
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == proto["sha256"][k]
        model = json.loads(blob)
        priors[k] = model if k == "margin" else model["gain"]["prior"]
    raw = defaultdict(list)
    for r in read(SRC / "per_query.csv"):
        if r["control"] == "online" or r["architecture"] == "salad":
            raw[r["experiment"], r["architecture"], r["gate"], int(r["budget_pct"])].append(r)
    rng = np.random.default_rng(SEED)
    results = {}
    for names in SCOPES.values():
        idx = samples(SIZES[names[0]], rng)
        for scene in names:
            for arch in ARCH:
                results[scene, arch] = evaluate(raw, priors, idx, scene, arch)
    rows = summarize(results)
    old = {(r["experiment"], r["architecture"], r["gate"], int(r["budget_pct"])): int(r["correct"])
           for r in read(SRC / "summary.csv") if r["control"] == "online"}
    for row in rows:
        for gate in ("margin", "gain"):
            assert row[gate + "_online_hits"] == old[row["experiment"], row["architecture"], gate, row["budget_pct"]]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, list(SCOPES), "gap.png")
    plot(rows, list(SIZES), "scenes.png")
    protocol = dict(seed=SEED, replicates=REPS, block_frames=BLOCK, tolerance=2,
                    source_sha256=hashlib.sha256((SRC / "per_query.csv").read_bytes()).hexdigest(),
                    calibration_sha256=proto["sha256"], tie_break="arrival order",
                    interval="Paired nonoverlapping block percentile, resample aligned routes and reroute",
                    quota="exact per sequence", budgets=BUDGETS)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf8")
    print("Verified", len(rows), "rows")


if __name__ == "__main__":
    main()

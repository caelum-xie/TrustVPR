"""Recompute 22 ms GP3 paired P95 effects and leave one T4 session out in turn."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .benchmark import write_table
from .gp3_open_loop import POLICY_ORDERS, POLICIES
from .gp3_session_report import METRICS, read_csv
from .gp3_session_retest import DEFAULT_OUTPUT, FOCUS, SESSIONS

ALL = SESSIONS | FOCUS
ORIGINAL, PREFETCH, SALAD = POLICIES
OUTPUT = Path("results/gp3_22ms_sensitivity")


def interval(values):
    x = np.asarray(values)
    half = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean_ms=x.mean(), lower95_ms=x.mean()-half, upper95_ms=x.mean()+half,
                median_ms=np.median(x), negative=int(sum(x < 0)), n=len(x))


def collect(root):
    reference = json.loads((root / "T4-A/protocol.json").read_text())
    keys = ("threshold", "threshold_source_sha256", "archive_md5", "matching_tolerance_frames",
            "models", "gpu", "cpu_threads", "seed", "warmup_queries_before_stream")
    frames, routes, rounds, summaries = {}, {}, {}, []
    for session, offset in ALL.items():
        source = root / session
        protocol = json.loads((source / "protocol.json").read_text())
        if (any(protocol[k] != reference[k] for k in keys) or protocol["schedule_offset"] != offset
                or protocol["threshold"] != 0.0018219947814941406 or "T4" not in protocol["gpu"]):
            raise ValueError(f"Protocol mismatch in {session}")
        groups = defaultdict(list)
        for index, row in enumerate(read_csv(source / "per_query.csv")):
            if row["load"] == "22_ms":
                row["stream_in_session"] = index // 200 + 1
                groups[int(row["round"]), row["policy"]].append(row)
        if len(groups) != 18:
            raise ValueError(session)
        for policy in POLICIES:
            pooled = []
            for number in range(1, 7):
                rows = groups[number, policy]
                if len(rows) != 200 or len({r["query_frame"] for r in rows}) != 200:
                    raise ValueError((session, number, policy))
                order = POLICY_ORDERS[(number - 1 + offset) % 6]
                for i, r in enumerate(rows):
                    frame = r["query_frame"]
                    result = tuple(r[k] for k in ("predicted_frame", "salad_called", "correct"))
                    key = (policy == SALAD, frame)
                    call = policy == SALAD or float(r["margin"]) < protocol["threshold"]
                    if (frame != frames.setdefault((number, i), frame) or int(r["position"]) != i+1
                            or float(r["scheduled_arrival_ms"]) != i*22 or int(r["arrival_interval_ms"]) != 22
                            or int(r["policy_order"]) != order.index(policy)+1 or result != routes.setdefault(key, result)
                            or int(r["salad_called"]) != call
                            or abs(float(r["end_to_end_ms"])-float(r["queue_ms"])-float(r["service_ms"])) > 1e-5):
                        raise ValueError((session, number, policy, i))
                pooled.extend(rows)
                rounds[session, number, policy] = dict(
                    stream_in_session=rows[0]["stream_in_session"], policy_order=order.index(policy)+1,
                    max_end_to_end_ms=max(float(r["end_to_end_ms"]) for r in rows), **quantiles(rows))
            summaries.append(dict(session=session, policy=policy, queries=len(pooled),
                                  recall_at_1=np.mean([int(r["correct"]) for r in pooled]),
                                  salad_rate=np.mean([int(r["salad_called"]) for r in pooled]), **quantiles(pooled)))
    return rounds, summaries


def quantiles(rows):
    return {k: np.percentile([float(r[k[4:]]) for r in rows], 95) for k in METRICS}


def analyze(rounds):
    paired, within, across = [], [], []
    for baseline in (ORIGINAL, SALAD):
        for metric in METRICS:
            info = dict(baseline=baseline, metric=metric)
            effects = {}
            for session in ALL:
                delta = []
                for i in range(1, 7):
                    x = rounds[session, i, PREFETCH][metric]
                    y = rounds[session, i, baseline][metric]
                    delta.append(x-y)
                    paired.append(dict(**info, session=session, round=i, prefetch_ms=x, baseline_ms=y,
                                       delta_ms=x-y, contribution_to_grand_mean_ms=(x-y)/(6*len(ALL))))
                effects[session] = np.mean(delta)
                within.append(dict(**info, session=session, **interval(delta)))
            grand = np.mean(list(effects.values()))
            for omit in ["none", *ALL]:
                stats = interval([v for s, v in effects.items() if s != omit])
                across.append(dict(**info, omitted=omit, **stats, shift_ms=stats["mean_ms"]-grand,
                                   consistent_reduction=int(stats["negative"] == stats["n"] and stats["upper95_ms"] < 0)))
    return paired, within, across


def plot(across):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    for ax, (metric, label) in zip(axes, METRICS.items()):
        rows = [r for r in across if r["baseline"] == ORIGINAL and r["metric"] == metric]
        ax.axvline(0, color="#566878", linestyle="--", lw=1)
        for i, row in enumerate(rows):
            color = ["#174a71", "#ba4808"][i] if i < 2 else "#377f79"
            ax.hlines(-i, row["lower95_ms"], row["upper95_ms"], color, lw=2)
            ax.scatter(row["mean_ms"], -i, s=44, color=color, marker="D" if i == 0 else "o")
            ax.text(1.02, -i, f'{row["mean_ms"]:+.2f}', transform=ax.get_yaxis_transform(),
                    va="center", color=color, fontsize=10)
        ax.set_yticks(range(0, -7, -1), ["All six"] + [f"Without {s}" for s in ALL])
        ax.set_title(label, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", alpha=.2)
        ax.set_ylim(-6.55, .55)
        ax.set_xlabel("Prefetch minus original DINOv2 (ms)")
    fig.subplots_adjust(left=.145, right=.925, bottom=.22, top=.80, wspace=.28)
    fig.suptitle("GP3   /   22 ms arrivals      •      Leave-one-session-out sensitivity", weight="bold", y=.97)
    fig.text(.145, .035, "Negative values favor prefetch. Bars show pointwise 95% t intervals across session means. All rounds retained.")
    fig.savefig(OUTPUT / "sensitivity.png", dpi=180)
    plt.close(fig)


def main():
    rounds, summaries = collect(DEFAULT_OUTPUT)
    paired, within, across = analyze(rounds)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    write_table(OUTPUT / "streams.csv", sorted(
        [dict(session=s, round=i, policy=p, **row) for (s, i, p), row in rounds.items()],
        key=lambda x: (x["session"], x["stream_in_session"])))
    for name, rows in (("session_summary", summaries), ("paired_rounds", paired),
                       ("session_effects", within), ("leave_one_out", across)):
        write_table(OUTPUT / f"{name}.csv", rows)
    protocol = {
        "experiment": "GP3", "arrival_interval_ms": 22,
        "original_sessions": list(SESSIONS), "new_sessions": list(FOCUS),
        "raw_input": DEFAULT_OUTPUT.as_posix() + "/T4-*/per_query.csv",
        "design": "A-C interleaved multiple intervals. D-F only replayed 22 ms. "
                  "Each session used all six policy permutations, 200 queries per policy and round.",
        "threshold": 0.0018219947814941406, "fallback": "margin < threshold",
        "primary": "All six sessions, no stalls excluded. Compute linear P95 within each stream, "
                   "subtract comparator from prefetch, average paired differences within session, "
                   "then weight independent sessions equally.",
        "intervals": "Pointwise Student t 95% intervals over rounds within each session or across "
                     "session means for main and sensitivity estimates. Negative favors prefetch.",
        "sensitivity": "Each omitted label removes one complete session. Shift is estimate minus "
                       "all-session estimate. The six subsets overlap.",
        "decision": "All session means negative and upper 95% limit below zero.",
        "contribution": "Each paired round contributes delta / 36 ms to the primary estimate.",
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    plot(across)


if __name__ == "__main__":
    main()

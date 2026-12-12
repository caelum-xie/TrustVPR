"""Report GP3 latency effects within and across independent T4 sessions."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .benchmark import write_table
from .gp3_session_retest import DEFAULT_OUTPUT, LOADS, SESSIONS

METRICS = {"p95_queue_ms": "Queue P95", "p95_end_to_end_ms": "End-to-end P95"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def report(root):
    summary, rounds, paired, intervals, diagnostics = [], [], [], [], []
    threshold_digests = set()
    estimated = defaultdict(list)
    for session, offset in SESSIONS.items():
        source = root / session
        protocol = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
        if ("T4" not in protocol["gpu"] or protocol["rounds"] != 6 or protocol["unique_queries"] != 200
                or protocol["arrival_intervals_ms"] != LOADS or protocol["schedule_offset"] != offset):
            raise ValueError(f"Unexpected runtime or replay protocol for {session}")
        threshold_digests.add(protocol["threshold_source_sha256"])
        summary.extend({"session": session, **row} for row in read_csv(source / "summary.csv"))
        rounds.extend({"session": session, **row} for row in read_csv(source / "per_round.csv"))
        paired.extend({"session": session, **row} for row in read_csv(source / "paired_round_deltas.csv"))
        for row in read_csv(source / "paired_intervals.csv"):
            intervals.append({"session": session, **row})
            estimated[row["load"], row["baseline"], row["metric"]].append(row)

        samples = defaultdict(list)
        for row in read_csv(source / "per_query.csv"):
            samples[row["load"], int(row["round"]), row["policy"]].append(row)
        if len(samples) != 54 or any(len(group) != 200 for group in samples.values()):
            raise ValueError(f"Incomplete raw replay trials for {session}")
        for (load, number, policy), group in samples.items():
            diagnostics.append({
                "session": session, "load": load, "round": number, "policy": policy,
                "longest_service_ms": max(float(row["service_ms"]) for row in group),
                "longest_queue_ms": max(float(row["queue_ms"]) for row in group),
                "longest_end_to_end_ms": max(float(row["end_to_end_ms"]) for row in group),
                "max_older_requests_outstanding": max(int(row["older_requests_outstanding_at_arrival"]) for row in group),
            })
    if len(threshold_digests) != 1:
        raise ValueError("The frozen threshold source changed across sessions")

    across = []
    for (load, baseline, metric), matching in estimated.items():
        if len(matching) != len(SESSIONS):
            raise ValueError(f"Expected one estimate per session for {load}/{baseline}/{metric}")
        values = np.array([float(row["mean_paired_delta_ms"]) for row in matching])
        wins = np.count_nonzero(values < 0)
        mean = values.mean()
        radius = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        across.append({
            "load": load, "arrival_interval_ms": LOADS[load], "baseline": baseline, "metric": metric,
            "independent_sessions": len(values), "sessions_with_lower_mean_paired_delta": int(wins),
            "rounds_with_lower_latency": sum(int(row["lower_latency_rounds"]) for row in matching),
            "total_rounds": sum(int(row["rounds"]) for row in matching),
            "mean_session_delta_ms": mean, "ci95_lower_ms": mean - radius, "ci95_upper_ms": mean + radius,
            "min_session_delta_ms": values.min(), "max_session_delta_ms": values.max(),
            "consistent_reduction": int(wins == len(values) and mean + radius < 0),
        })

    write_table(root / "session_summary.csv", summary)
    write_table(root / "per_round.csv", rounds)
    write_table(root / "paired_round_deltas.csv", paired)
    write_table(root / "session_intervals.csv", intervals)
    write_table(root / "cross_session_intervals.csv", across)
    write_table(root / "stall_diagnostics.csv", diagnostics)
    protocol = {
        "sessions": list(SESSIONS), "arrival_intervals_ms": LOADS,
        "order_offsets": SESSIONS, "rounds_per_interval_and_session": 6,
        "queries_per_round": 200, "threshold_source_sha256": threshold_digests.pop(),
        "within_session": "Pooled P95 combines all queries within a session and interval. Paired effects compare "
                          "each round's quantile for the prefetch policy against the baseline on the same frames.",
        "across_sessions": "Compute one mean paired effect for each independent session. Weight sessions equally "
                           "and use a pointwise 95% Student t interval over those session effects.",
        "replication_rule": "All session mean effects must be below zero and the cross-session interval upper "
                            "bound must be below zero. All measured rounds are retained.",
    }
    (root / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return intervals, across


def plot(root, intervals, across):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    palette = {"T4-A": "#0072B2", "T4-B": "#A55200", "T4-C": "#008258", "Across sessions": "#262626"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.65), sharey=True)
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        for group_index, load in enumerate(LOADS):
            group = [row for row in intervals if (row["load"], row["baseline"], row["metric"])
                     == (load, "dinov2_original", metric)]
            all_sessions, = (row for row in across if (row["load"], row["baseline"], row["metric"])
                             == (load, "dinov2_original", metric))
            for i, row in enumerate((*group, all_sessions)):
                session = row.get("session", "Across sessions")
                x = float(row["mean_paired_delta_ms"]) if "session" in row else row["mean_session_delta_ms"]
                ax.errorbar(
                    x, group_index * 5 + i,
                    xerr=[[x - float(row["ci95_lower_ms"])], [float(row["ci95_upper_ms"]) - x]],
                    marker="D" if "session" not in row else "o", color=palette[session], capsize=3,
                    markersize=5.5, linestyle="none", label=session if group_index == 0 else None,
                )
        ax.set_title(label, fontsize=13)
        ax.axvline(0, color="#333333", linestyle=":", linewidth=1)
        ax.set_xscale("symlog", linthresh=5)
        lower, upper = ax.get_xlim()
        ticks = (-500, -100, -20, -5, 0, 5, 20, 100, 500)
        ax.xaxis.set_major_locator(FixedLocator([tick for tick in ticks if lower <= tick <= upper]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Prefetch minus original (ms, symmetric log)")
        ax.grid(axis="x", alpha=0.24)
        ax.set_axisbelow(True)
    axes[0].set_yticks([i * 5 + 1.5 for i in range(len(LOADS))], [f"{ms} ms" for ms in LOADS.values()])
    axes[0].set_ylim(len(LOADS) * 5 - 1, -1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.065))
    fig.text(0.5, 0.028, "95% paired intervals within each session and across the three session effects.",
             ha="center", fontsize=9)
    fig.suptitle("GP3 prefetch across independent T4 sessions", fontsize=16)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.86, wspace=0.18)
    fig.savefig(root / "cross_session_p95.png", dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    plot(args.root, *report(args.root))


if __name__ == "__main__":
    main()

"""Sweep six GP3 arrival rates and compare queueing and end-to-end tail latency."""

import argparse
import csv
import json
from pathlib import Path

import torch

from . import gp3_open_loop, gp3_retest
from .benchmark import write_table

DEFAULT_OUTPUT = Path("results/gp3_load_sweep")
LOADS = {f"{interval}_ms": interval for interval in (40, 30, 25, 22, 20, 18)}
POLICIES = {
    "dinov2_original": ("Original DINOv2", "#0072B2", "o"),
    "dinov2_prefetch": ("DINOv2 one-ahead prefetch", "#008A62", "s"),
    "always_salad": ("All SALAD", "#B55C00", "D"),
}
METRICS = {"p95_queue_ms": "Queue latency", "p95_end_to_end_ms": "End-to-end latency"}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def assess(output):
    summary = {(row["load"], row["policy"]): row for row in read_csv(output / "summary.csv")}
    paired = {(row["load"], row["metric"]): row for row in read_csv(output / "paired_intervals.csv")
              if row["baseline"] == "dinov2_original"}
    stability = []
    for load, ms in LOADS.items():
        a = summary[load, "dinov2_prefetch"]
        b = summary[load, "dinov2_original"]
        for metric in METRICS:
            decision = paired[load, metric]
            stability.append({
                "load": load, "arrival_interval_ms": ms, "offered_queries_per_second": 1000 / ms, "metric": metric,
                "original_pooled_p95_ms": float(b[metric]), "prefetch_pooled_p95_ms": float(a[metric]),
                "pooled_delta_ms": float(a[metric]) - float(b[metric]),
                "rounds": int(decision["rounds"]), "prefetch_lower_rounds": int(decision["lower_latency_rounds"]),
                "mean_paired_delta_ms": float(decision["mean_paired_delta_ms"]),
                "ci95_lower_ms": float(decision["ci95_lower_ms"]), "ci95_upper_ms": float(decision["ci95_upper_ms"]),
                "stable_reduction": int(float(decision["ci95_upper_ms"]) < 0),
            })
    write_table(output / "stability.csv", stability)
    path = output / "protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    protocol["stability_rule"] = (
        "An observed stable reduction at a tested interval means the upper bound of the pointwise 95% paired "
        "round interval for prefetch minus original is below zero. Assess queue and end-to-end P95 separately. "
        "Pooled quantiles and the mean of paired round quantile differences are separate estimands."
    )
    path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return summary, stability


def plot(output, summary, stability):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    rates = [1000 / interval for interval in LOADS.values()]
    labels = [f"{rate:.1f}\n{interval} ms" for rate, interval in zip(rates, LOADS.values(), strict=True)]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.35))
    for ax, (metric, title) in zip(axes, METRICS.items(), strict=True):
        for policy, (label, color, marker) in POLICIES.items():
            ax.plot(rates, [float(summary[load, policy][metric]) for load in LOADS],
                    color=color, label=label, marker=marker, markersize=5.5, linewidth=1.9)
        ax.set_title(title, fontsize=13)
        ax.set_yscale("symlog", linthresh=1)
        if metric == "p95_end_to_end_ms":
            ax.set_yscale("log")
        lower, upper = ax.get_ylim()
        ticks = (0.2, 0.5, 1, 2, 5, 10, 20, 30, 50, 100, 200, 500)
        ax.yaxis.set_major_locator(FixedLocator([tick for tick in ticks if lower <= tick <= upper]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("P95 latency (ms, log scale above 1 ms)")
        ax.set_xticks(rates, labels)
        ax.set_xlabel("Offered queries/s and arrival interval")
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("GP3 fixed-arrival replay", fontsize=16)
    handles, legend = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.subplots_adjust(left=0.077, right=0.98, bottom=0.24, top=0.85, wspace=0.26)
    fig.savefig(output / "p95_vs_load.png", dpi=190, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.35))
    for ax, (metric, title) in zip(axes, METRICS.items(), strict=True):
        data = [row for row in stability if row["metric"] == metric]
        for row in data:
            value = row["mean_paired_delta_ms"]
            ax.errorbar(
                row["offered_queries_per_second"], value,
                yerr=[[value - row["ci95_lower_ms"]], [row["ci95_upper_ms"] - value]],
                fmt="o", capsize=4, markersize=6, color="#00825E",
                markerfacecolor="#00825E" if row["stable_reduction"] else "white",
            )
        ax.axhline(0, color="#333333", linestyle=":", linewidth=1.2)
        ax.set_title(title, fontsize=13)
        ax.set_yscale("symlog", linthresh=5)
        ax.set_ylabel("Paired P95 difference (ms, symmetric log)")
        ax.set_xticks(rates, labels)
        ax.set_xlabel("Offered queries/s and arrival interval")
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
    fig.suptitle("Prefetch minus original DINOv2", fontsize=16)
    fig.text(0.5, 0.053, "95% paired round intervals. Filled markers indicate intervals entirely below zero.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.21, top=0.85, wspace=0.25)
    fig.savefig(output / "prefetch_p95_effect.png", dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=gp3_open_loop.ROUNDS)
    parser.add_argument("--thresholds", type=Path, default=gp3_retest.DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if not args.plots_only:
        if args.rounds < 2:
            parser.error("At least two rounds are required for paired latency comparison.")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
        gp3_open_loop.evaluate(args, loads=LOADS)
    plot(args.output, *assess(args.output))


if __name__ == "__main__":
    main()

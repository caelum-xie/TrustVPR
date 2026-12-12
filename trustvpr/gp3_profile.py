"""Profile GP3 stage latency and compare the slowest requests with direct SALAD."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import gp3_retest
from .benchmark import write_table

DEFAULT_OUTPUT = Path("results/gp3_profile")
TAIL_FRACTION = 0.05
STAGES = ("latency_ms", "decode_ms", "first_stage_ms", "salad_ms", "routing_and_sync_ms")


def execution_group(row):
    if row["policy"] == "always_salad":
        return "direct_salad"
    return "fallback" if row["salad_called"] else "no_fallback"


def latency_stats(rows):
    result = {}
    for column in STAGES:
        values = np.array([row[column] for row in rows])
        result[f"mean_{column}"] = values.mean()
        result[f"p50_{column}"] = np.percentile(values, 50)
        result[f"p95_{column}"] = np.percentile(values, 95)
    return result


def summarize_profiles(rows):
    direct = {(row["round"], row["query_frame"]): row for row in rows if row["policy"] == "always_salad"}
    baseline_p95 = np.percentile([row["latency_ms"] for row in direct.values()], 95)
    grouped, tails = [], []
    for policy in gp3_retest.POLICIES:
        records = [row for row in rows if row["policy"] == policy]
        tail_count = math.ceil(TAIL_FRACTION * len(records))
        slowest = sorted(records, key=lambda row: row["latency_ms"], reverse=True)[:tail_count]
        groups = ("direct_salad",) if policy == "always_salad" else ("all", "no_fallback", "fallback")
        for group in groups:
            members = [row for row in records if group == "all" or execution_group(row) == group]
            if not members:
                continue
            exceeds = sum(row["latency_ms"] > baseline_p95 for row in members)
            grouped.append({
                "policy": policy, "execution_group": group, "requests": len(members),
                "share_of_policy_requests": len(members) / len(records),
                "recall_at_1": sum(row["correct"] for row in members) / len(members),
                "salad_call_rate": sum(row["salad_called"] for row in members) / len(members),
                "direct_salad_p95_ms": baseline_p95, "above_direct_salad_p95": int(exceeds),
                "share_above_direct_salad_p95": exceeds / len(members), **latency_stats(members),
            })

            tail = [row for row in slowest if group == "all" or execution_group(row) == group]
            if not tail:
                continue
            matched = [direct[row["round"], row["query_frame"]] for row in tail]
            stats = {f"mean_{column}": np.mean([row[column] for row in tail]) for column in STAGES}
            matched_stats = {f"matched_direct_salad_mean_{column}": np.mean([row[column] for row in matched])
                             for column in STAGES}
            tails.append({
                "policy": policy, "execution_group": group, "policy_tail_requests": tail_count,
                "requests": len(tail), "share_of_policy_tail": len(tail) / tail_count,
                "share_of_policy_requests": len(members) / len(records),
                "mean_latency_delta_vs_matched_direct_salad_ms":
                    stats["mean_latency_ms"] - matched_stats["matched_direct_salad_mean_latency_ms"],
                **stats, **matched_stats,
            })
    return grouped, tails


def evaluate(args):
    per_query, per_round, protocol = gp3_retest.run_repeated(args, profile=True)
    grouped, tails = summarize_profiles(per_query)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "per_query.csv", per_query)
    write_table(output / "summary_by_route.csv", grouped)
    write_table(output / "tail_breakdown.csv", tails)
    write_table(output / "per_round.csv", per_round)
    _, deltas = gp3_retest.paired_differences(per_round)
    write_table(output / "latency_deltas.csv", deltas)
    protocol.update({
        "profiling": {
            "decode_ms": "PIL decode from an in-memory compressed payload, EXIF transpose and RGB conversion.",
            "first_stage_ms": "Preprocess, device transfer, descriptor forward, exact cosine retrieval, Top-1 and margin.",
            "salad_ms": "SALAD preprocess, device transfer, descriptor forward, exact cosine retrieval and Top-1. "
                        "Includes direct SALAD when that is the complete retrieval policy.",
            "routing_and_sync_ms": "Remaining request time, including threshold decision, final synchronization "
                                   "and timer overhead.",
            "synchronization": "No extra CUDA synchronization between phases. Returning GPU scalar results already "
                               "waits for retrieval. Full request synchronization preserves the unprofiled timing protocol.",
        },
        "tail": "Sort each policy's requests by observed total latency and take the slowest 5%. Match direct SALAD "
                "by round and query ID for each tail row. Phase means add up to total means; "
                "phase quantiles describe separate distributions.",
        "paired_interval": "Single-session 95% Student t interval over the differences in paired round means.",
    })
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=gp3_retest.DEFAULT_ROUNDS)
    parser.add_argument("--thresholds", type=Path, default=gp3_retest.DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("At least two rounds are required for paired latency comparison.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
    evaluate(args)


if __name__ == "__main__":
    main()

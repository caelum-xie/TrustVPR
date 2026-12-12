"""Retest two fixed GP3 cascades and a shared all-SALAD control over repeated rounds."""

import argparse
import csv
import json
from hashlib import file_digest
from itertools import combinations, permutations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.stats import t

from . import adaptive, confidence, gardens_point
from .benchmark import write_table
from .image_archive import verify_archive

DEFAULT_THRESHOLDS = Path("results/cascade_compare/thresholds.csv")
DEFAULT_OUTPUT = Path("results/gp3_retest")
GATE = "top1_top2_margin"
TARGETS = {"dinov2": 0.2, "resnet18": 0.5}
POLICIES = (*TARGETS, "always_salad")
DEFAULT_ROUNDS = 12


def read_thresholds(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frozen = {}
    for policy, target in TARGETS.items():
        matching = [row for row in rows if row["first_stage"] == policy and row["policy"] == GATE
                    and row["experiment"] == "pooled" and float(row["target_rate"]) == target]
        if len(matching) != 1:
            raise ValueError(f"Expected one original validation threshold for {policy} at {target:.0%}")
        frozen[policy] = float(matching[0]["threshold"])
    return frozen


def round_schedule(count, round_number, policies=POLICIES):
    rng = np.random.default_rng(np.random.SeedSequence([adaptive.SEED, round_number]))
    query_order = rng.permutation(count)
    orders = list(permutations(policies))
    full, remainder = divmod(count, len(orders))
    order_indexes = np.tile(np.arange(len(orders)), full).tolist()
    order_indexes.extend(((round_number - 1) * remainder + i) % len(orders) for i in range(remainder))
    rng.shuffle(order_indexes)
    return [(index, orders[order]) for index, order in zip(query_order, order_indexes, strict=True)]


def measure_round(case, engines, banks, payloads, frozen, round_number, profile=False):
    schedule = round_schedule(len(payloads), round_number)

    def infer(index, policy, stages=None):
        if policy == "always_salad":
            return engines["resnet18"].infer(payloads[index], banks["resnet18"], policy, stage_times=stages)
        return engines[policy].infer(payloads[index], banks[policy], GATE, threshold=frozen[policy], stage_times=stages)

    for index, order in schedule[:adaptive.WARMUP]:
        for policy in order:
            infer(index, policy)
    rows = []
    for index, order in schedule:
        frame = case.queries[index]
        for order_in_query, policy in enumerate(order, 1):
            stages = {} if profile else None
            stage_one, salad_frame, margin, elapsed = infer(index, policy, stages)
            chosen = salad_frame if salad_frame is not None else stage_one
            rows.append({
                "round": round_number, "sample_order": len(rows) + 1, "order_within_query": order_in_query,
                "query_frame": frame.number, "query_image": frame.member, "policy": policy,
                "gate": GATE if policy in frozen else "", "validation_target_rate": TARGETS.get(policy),
                "threshold": frozen.get(policy), "margin": margin, "first_stage_frame": stage_one,
                "salad_frame": salad_frame, "salad_called": int(salad_frame is not None),
                "predicted_frame": chosen, "correct": int(abs(chosen - frame.number) <= adaptive.TOLERANCE),
                "latency_ms": elapsed, **(stages or {}),
            })
    return rows


def summarize(rows, policy):
    selected = [row for row in rows if row["policy"] == policy]
    hits = sum(row["correct"] for row in selected)
    calls = sum(row["salad_called"] for row in selected)
    latency = np.array([row["latency_ms"] for row in selected])
    return {
        "policy": policy, "timed_queries": len(selected), "correct": hits, "recall_at_1": hits / len(selected),
        "salad_calls": calls, "salad_call_rate": calls / len(selected), "mean_latency_ms": latency.mean(),
        "p50_latency_ms": np.percentile(latency, 50), "p95_latency_ms": np.percentile(latency, 95),
    }


def paired_differences(by_round):
    lookup = {(row["round"], row["policy"]): row for row in by_round}
    rounds = sorted({row["round"] for row in by_round})
    per_round, estimates = [], []
    for candidate, baseline in combinations(POLICIES, 2):
        differences = []
        for number in rounds:
            first, second = lookup[number, candidate], lookup[number, baseline]
            delta = first["mean_latency_ms"] - second["mean_latency_ms"]
            differences.append(delta)
            per_round.append({
                "round": number, "candidate": candidate, "baseline": baseline,
                "candidate_mean_latency_ms": first["mean_latency_ms"], "baseline_mean_latency_ms": second["mean_latency_ms"],
                "mean_latency_delta_ms": delta, "recall_delta_pp": 100 * (first["recall_at_1"] - second["recall_at_1"]),
                "p50_latency_delta_ms": first["p50_latency_ms"] - second["p50_latency_ms"],
                "p95_latency_delta_ms": first["p95_latency_ms"] - second["p95_latency_ms"],
            })
        deltas = np.array(differences)
        mean, sd = deltas.mean(), deltas.std(ddof=1)
        radius = t.ppf(0.975, len(deltas) - 1) * sd / np.sqrt(len(deltas))
        estimates.append({
            "candidate": candidate, "baseline": baseline, "rounds": len(deltas),
            "candidate_faster_rounds": int(np.count_nonzero(deltas < 0)),
            "candidate_slower_rounds": int(np.count_nonzero(deltas > 0)),
            "mean_latency_delta_ms": mean, "median_round_delta_ms": np.median(deltas), "round_delta_sd_ms": sd,
            "min_round_delta_ms": deltas.min(), "max_round_delta_ms": deltas.max(),
            "ci95_lower_ms": mean - radius, "ci95_upper_ms": mean + radius,
        })
    return per_round, estimates


@torch.inference_mode()
def run_repeated(args, profile=False):
    torch.set_num_threads(2)
    frozen = read_thresholds(args.thresholds)
    checksum = verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5)
    engines = {}
    for name in ("resnet18", "dinov2"):
        model_file = confidence.DEFAULT_MODELS / name / "logistic_regression.npz"
        engines[name] = adaptive.OnlineRetrieval(
            args.device, adaptive.ConfidenceGate(model_file), first_stage=name, shared_engine=engines.get("resnet18"),
        )
    with ZipFile(gardens_point.DEFAULT_ARCHIVE) as archive:
        case, = adaptive.experiment_cases(archive, gardens_point, "gardens_point_external",
                                          {"GP3": gardens_point.GP_EXPERIMENTS["GP3"]})
        banks = {
            name: {model: engine.bank(archive, case, model) for model in engine.encoders}
            for name, engine in engines.items()
        }
        payloads = [archive.read(frame.member) for frame in case.queries]

    print(f"Original thresholds frozen for all rounds: {frozen}", flush=True)
    per_query, by_round = [], []
    for number in range(1, args.rounds + 1):
        rows = measure_round(case, engines, banks, payloads, frozen, number, profile)
        per_query.extend(rows)
        metrics = [{"round": number, **summarize(rows, policy)} for policy in POLICIES]
        by_round.extend(metrics)
        delta = metrics[0]["mean_latency_ms"] - metrics[-1]["mean_latency_ms"]
        print(f"Round {number}/{args.rounds} complete: DINOv2 minus all-SALAD = {delta:+.3f} ms", flush=True)

    n_queries = len(case.queries)
    with args.thresholds.open("rb") as stream:
        threshold_digest = file_digest(stream, "sha256").hexdigest()
    shared = engines["resnet18"]
    protocol = {
        "experiment": "GP3", "archive_md5": checksum, "matching_tolerance_frames": adaptive.TOLERANCE,
        "reference_sequence": case.reference_label, "query_sequence": gardens_point.GP_EXPERIMENTS["GP3"][1],
        "reference_frames": len(case.reference), "unique_queries": n_queries, "rounds": args.rounds,
        "validation_targets": TARGETS, "frozen_thresholds": frozen, "threshold_gate": GATE,
        "threshold_source": str(args.thresholds), "threshold_source_sha256": threshold_digest,
        "fallback_rule": "Use the SALAD Top-1 when the first-stage margin is strictly below the frozen threshold.",
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": np.__version__,
        "models": {**{name: engine.encoders[name].provenance for name, engine in engines.items()},
                   "salad": shared.encoders["salad"].provenance},
        "reference_builds": shared.reference_builds, "seed": adaptive.SEED, "query_batch_size": 1,
        "inference_dtype": {"resnet18": "float32", "dinov2": "float32", "cosine": "float32",
                            "salad": shared.encoders["salad"].provenance["precision"]},
        "measurement_order": "Shuffle the queries each round; assign the six policy permutations evenly, "
                             "rotating the remainder across rounds. Run all three policies for each query.",
        "warmup_queries_per_round": adaptive.WARMUP,
        "latency": "Single synchronized online request, including decode, preprocess, forward, retrieval and routing; "
                   "excludes ZIP reads, gallery construction, model load and warmup. No query latencies are reused.",
        "paired_interval": "Two-sided 95% Student t interval over the per-round differences in mean latency "
                           "(candidate minus baseline). Repeated rounds on one device and one query set "
                           "characterize within-session variability.",
    }
    return per_query, by_round, protocol


def evaluate(args):
    per_query, by_round, protocol = run_repeated(args)
    summary = [{"rounds": args.rounds, "unique_queries": protocol["unique_queries"], **summarize(per_query, policy)}
               for policy in POLICIES]
    round_deltas, estimates = paired_differences(by_round)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "per_query.csv", per_query)
    write_table(output / "per_round.csv", by_round)
    write_table(output / "summary.csv", summary)
    write_table(output / "paired_rounds.csv", round_deltas)
    write_table(output / "latency_deltas.csv", estimates)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--thresholds", type=Path, default=DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.rounds < 2:
        parser.error("At least two rounds are required for paired latency comparison.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
    evaluate(args)


if __name__ == "__main__":
    main()

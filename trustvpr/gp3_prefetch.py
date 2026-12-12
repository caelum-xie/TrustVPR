"""Measure one-query CPU prefetch on GP3 without excluding its admission and wait time."""

import argparse
import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch
from scipy.stats import t

from . import adaptive, confidence, gardens_point, gp3_retest
from .benchmark import write_table
from .image_archive import decode_image, verify_archive

DEFAULT_OUTPUT = Path("results/gp3_prefetch")
POLICIES = ("dinov2_original", "dinov2_prefetch", "always_salad")
BLOCK_SIZE = 10


@dataclass(frozen=True)
class Submission:
    index: int
    admitted: int
    future: Future | None


@torch.inference_mode()
def prepare_query(engine, payload):
    start = perf_counter_ns()
    image = decode_image(payload)
    batch = engine.preprocess(engine.first_stage, [image])
    return (image, batch), start, perf_counter_ns()


def ms(duration):
    return duration / 1e6


def run_block(engine, banks, payloads, frames, indexes, threshold, worker, policy, number, block, slot):
    prefetch = policy == "dinov2_prefetch"
    start = perf_counter_ns()

    def submit(index):
        admitted = perf_counter_ns()
        future = worker.submit(prepare_query, engine, payloads[index]) if prefetch else None
        return Submission(index, admitted, future)

    current = submit(indexes[0])
    rows = []
    for position in range(len(indexes)):
        index = current.index
        service_start = perf_counter_ns()
        upcoming = submit(indexes[position + 1]) if position + 1 < len(indexes) else None
        ready, worker_start, worker_done = None, None, None
        wait_start, wait_end = None, None
        if current.future is not None:
            wait_start = perf_counter_ns()
            ready, worker_start, worker_done = current.future.result()
            wait_end = perf_counter_ns()
        route = "always_salad" if policy == "always_salad" else gp3_retest.GATE
        first, salad, margin, inference = engine.infer(
            payloads[index], banks, route, threshold=threshold if route == gp3_retest.GATE else None, prepared=ready,
        )
        end = perf_counter_ns()
        chosen = first if salad is None else salad
        frame = frames[index]
        rows.append({
            "round": number, "block": block, "policy_order_in_block": slot, "position_in_block": position + 1,
            "policy": policy, "query_frame": frame.number, "first_stage_frame": first, "salad_frame": salad,
            "predicted_frame": chosen, "margin": margin, "threshold": threshold if route == gp3_retest.GATE else None,
            "correct": int(abs(chosen - frame.number) <= adaptive.TOLERANCE), "salad_called": int(salad is not None),
            "admission_offset_ms": ms(current.admitted - start), "service_start_offset_ms": ms(service_start - start),
            "completion_offset_ms": ms(end - start), "end_to_end_ms": ms(end - current.admitted),
            "queue_ms": ms(service_start - current.admitted), "service_ms": ms(end - service_start),
            "inference_ms": inference, "prefetch_wait_ms": ms(wait_end - wait_start) if prefetch else None,
            "worker_start_offset_ms": ms(worker_start - start) if prefetch else None,
            "worker_ready_offset_ms": ms(worker_done - start) if prefetch else None,
            "worker_preprocess_ms": ms(worker_done - worker_start) if prefetch else None,
            "prefetch_ready_at_service_start": int(worker_done <= service_start) if prefetch else None,
        })
        current = upcoming
    return rows


def summary(rows, policy):
    selected = [row for row in rows if row["policy"] == policy]
    n = len(selected)
    block_end = {(row["round"], row["block"]): row["completion_offset_ms"] for row in selected}
    metrics = {
        "policy": policy, "queries": n, "recall_at_1": sum(row["correct"] for row in selected) / n,
        "salad_call_rate": sum(row["salad_called"] for row in selected) / n,
        "block_wall_ms_per_query": sum(block_end.values()) / n,
        "prefetch_ready_at_service_start_rate": np.mean([row["prefetch_ready_at_service_start"] for row in selected])
        if policy == "dinov2_prefetch" else None,
    }
    for metric in ("end_to_end_ms", "queue_ms", "service_ms", "prefetch_wait_ms", "worker_preprocess_ms"):
        values = [row[metric] for row in selected if row[metric] is not None]
        metrics.update({
            f"mean_{metric}": np.mean(values) if values else None,
            f"p50_{metric}": np.percentile(values, 50) if values else None,
            f"p95_{metric}": np.percentile(values, 95) if values else None,
        })
    return metrics


def paired_summaries(by_round, metrics=("mean_end_to_end_ms", "p95_end_to_end_ms", "p95_service_ms")):
    grouped = {(row["round"], row["policy"]): row for row in by_round}
    numbers = sorted({row["round"] for row in by_round})
    details, estimates = [], []
    for baseline in ("dinov2_original", "always_salad"):
        for metric in metrics:
            differences = []
            for number in numbers:
                a = grouped[number, "dinov2_prefetch"][metric]
                b = grouped[number, baseline][metric]
                differences.append(a - b)
                details.append({
                    "round": number, "candidate": "dinov2_prefetch", "baseline": baseline,
                    "metric": metric, "paired_delta_ms": a - b,
                })
            deltas = np.array(differences)
            radius = t.ppf(0.975, len(deltas) - 1) * deltas.std(ddof=1) / np.sqrt(len(deltas))
            estimates.append({
                "candidate": "dinov2_prefetch", "baseline": baseline, "metric": metric, "rounds": len(deltas),
                "lower_latency_rounds": int(np.count_nonzero(deltas < 0)),
                "mean_paired_delta_ms": deltas.mean(), "ci95_lower_ms": deltas.mean() - radius,
                "ci95_upper_ms": deltas.mean() + radius,
            })
    return details, estimates


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    threshold = gp3_retest.read_thresholds(args.thresholds)["dinov2"]
    checksum = verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5)
    model = confidence.DEFAULT_MODELS / "dinov2" / "logistic_regression.npz"
    engine = adaptive.OnlineRetrieval(args.device, adaptive.ConfidenceGate(model), first_stage="dinov2")
    with ZipFile(gardens_point.DEFAULT_ARCHIVE) as archive:
        case, = adaptive.experiment_cases(archive, gardens_point, "gardens_point_external",
                                          {"GP3": gardens_point.GP_EXPERIMENTS["GP3"]})
        banks = {name: engine.bank(archive, case, name) for name in engine.encoders}
        payloads = [archive.read(frame.member) for frame in case.queries]
    n = len(case.queries)
    block_count = (n + BLOCK_SIZE - 1) // BLOCK_SIZE
    rows, by_round = [], []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="trustvpr-prefetch") as worker:
        for number in range(1, args.rounds + 1):
            schedule = gp3_retest.round_schedule(block_count, number, POLICIES)
            frame_rng = np.random.default_rng(np.random.SeedSequence([adaptive.SEED, number, 100]))
            indexes = frame_rng.permutation(n).tolist()
            for slot, policy in enumerate(schedule[0][1], 1):
                run_block(engine, banks, payloads, case.queries, indexes[:adaptive.WARMUP],
                          threshold, worker, policy, number, 0, slot)
            current = []
            for block, (block_index, order) in enumerate(schedule, 1):
                start = block_index * BLOCK_SIZE
                group = indexes[start:start + BLOCK_SIZE]
                for slot, policy in enumerate(order, 1):
                    current.extend(run_block(engine, banks, payloads, case.queries, group,
                                             threshold, worker, policy, number, block, slot))
            rows.extend(current)
            by_round.extend({"round": number, **summary(current, policy)} for policy in POLICIES)
            print(f"Round {number}/{args.rounds} complete", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    overall = [{"rounds": args.rounds, "unique_queries": n, **summary(rows, policy)} for policy in POLICIES]
    for row in overall:
        print(f'{row["policy"]}: mean {row["mean_end_to_end_ms"]:.3f} ms, P95 {row["p95_end_to_end_ms"]:.3f} ms',
              flush=True)
    deltas, estimates = paired_summaries(by_round)
    write_table(output / "per_query.csv", rows)
    write_table(output / "summary.csv", overall)
    write_table(output / "per_round.csv", by_round)
    write_table(output / "paired_round_deltas.csv", deltas)
    write_table(output / "paired_intervals.csv", estimates)
    with args.thresholds.open("rb") as stream:
        threshold_digest = file_digest(stream, "sha256").hexdigest()
    protocol = {
        "experiment": "GP3", "archive_md5": checksum, "matching_tolerance_frames": adaptive.TOLERANCE,
        "threshold": threshold, "threshold_source": str(args.thresholds), "threshold_source_sha256": threshold_digest,
        "threshold_rule": "Run SALAD when the frozen DINOv2 Top-1 / Top-2 margin is strictly below the threshold.",
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "rounds": args.rounds, "unique_queries": n,
        "query_batch_size": 1, "cpu_threads": torch.get_num_threads(), "seed": adaptive.SEED,
        "worker_threads": 1, "maximum_pending_queries_beyond_current": 1, "block_size": BLOCK_SIZE,
        "reference_builds": engine.reference_builds,
        "models": {name: encoder.provenance for name, encoder in engine.encoders.items()},
        "measurement_order": "Shuffle GP3 queries each round. Interleave short blocks of the three policies, "
                             "which execute matching queries in the same order inside the block. "
                             "Rotate all six policy permutations and run warmup outside the reported blocks.",
        "arrival_model": "Identical one-ahead closed-loop admission for all policies. Admit the first frame at block "
                         "start; admit the next frame at the start of the current frame's service. Original and direct "
                         "SALAD keep the waiting frame compressed; prefetch decodes and applies the DINOv2 transform.",
        "end_to_end_ms": "From admission to completion, including queue time, any remaining worker wait, and "
                         "synchronized GPU inference. Block-start and block-end requests are included.",
        "service_ms": "From serving the frame on the main thread to completion, including any remaining worker wait.",
        "block_wall_ms_per_query": "Sum of complete per-policy block durations, including startup and drain, "
                                   "divided by the number of completed queries.",
        "prefetch": "A single CPU thread decodes and runs the same CPU transform as the original pipeline. "
                    "Reuse the decoded image if SALAD is called. All CUDA execution stays on the main thread.",
        "paired_intervals": "95% Student t intervals over paired per-round differences on this one GPU session.",
    }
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

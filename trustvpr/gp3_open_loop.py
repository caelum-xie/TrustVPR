"""Replay identical GP3 arrivals on serial DINOv2, one-ahead CPU prefetch, and SALAD."""

import argparse
import json
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns, sleep
from zipfile import ZipFile

import numpy as np
import torch

from . import adaptive, confidence, gardens_point, gp3_prefetch, gp3_retest
from .benchmark import write_table
from .image_archive import verify_archive

DEFAULT_OUTPUT = Path("results/gp3_open_loop")
ROUNDS = 6
LOADS = {"light": 40, "near_saturation": 18}
POLICIES = gp3_prefetch.POLICIES
POLICY_ORDERS = tuple(permutations(POLICIES))
LEAD_NS = 2_000_000


def wait_until(deadline):
    remaining = deadline - perf_counter_ns()
    while remaining > 0:
        sleep(remaining / 1e9)
        remaining = deadline - perf_counter_ns()


def prepare_at_arrival(engine, payload, scheduled_arrival):
    wait_until(scheduled_arrival)
    return gp3_prefetch.prepare_query(engine, payload)


def replay(engine, banks, frames, payloads, order, worker, policy, threshold, interval_ms):
    prefetch = policy == "dinov2_prefetch"
    route = "always_salad" if policy == "always_salad" else gp3_retest.GATE
    period = interval_ms * 1_000_000
    engine.synchronize()
    epoch = perf_counter_ns() + LEAD_NS

    def schedule(position):
        return worker.submit(prepare_at_arrival, engine, payloads[order[position]], epoch + position * period)

    future = schedule(0) if prefetch else None
    completion_times, rows = [], []
    for position, index in enumerate(order):
        arrival = epoch + position * period
        wait_until(arrival)
        start = perf_counter_ns()
        prepared, worker_start, worker_ready, prefetch_wait = None, None, None, None
        if future is not None:
            prepared, worker_start, worker_ready = future.result()
            prefetch_wait = perf_counter_ns() - start
            future = schedule(position + 1) if position + 1 < len(order) else None
        initial, salad, margin, _ = engine.infer(
            payloads[index], banks, route, threshold=threshold if policy != "always_salad" else None, prepared=prepared,
        )
        end = perf_counter_ns()
        outstanding = position - bisect_right(completion_times, arrival)
        completion_times.append(end)
        frame = frames[index]
        chosen = initial if salad is None else salad
        rows.append({
            "position": position + 1, "query_frame": frame.number, "policy": policy,
            "first_stage_frame": initial, "salad_frame": salad, "predicted_frame": chosen, "margin": margin,
            "salad_called": int(salad is not None), "correct": int(abs(chosen - frame.number) <= adaptive.TOLERANCE),
            "scheduled_arrival_ms": gp3_prefetch.ms(arrival - epoch),
            "service_start_ms": gp3_prefetch.ms(start - epoch), "completion_ms": gp3_prefetch.ms(end - epoch),
            "older_requests_outstanding_at_arrival": outstanding,
            "queue_ms": gp3_prefetch.ms(start - arrival), "end_to_end_ms": gp3_prefetch.ms(end - arrival),
            "service_ms": gp3_prefetch.ms(end - start),
            "prefetch_wait_ms": gp3_prefetch.ms(prefetch_wait) if prefetch else None,
            "worker_start_ms": gp3_prefetch.ms(worker_start - epoch) if prefetch else None,
            "worker_ready_ms": gp3_prefetch.ms(worker_ready - epoch) if prefetch else None,
            "worker_preprocess_ms": gp3_prefetch.ms(worker_ready - worker_start) if prefetch else None,
        })
    return rows


def summarize(rows, load, policy):
    selected = [row for row in rows if row["load"] == load and row["policy"] == policy]
    n = len(selected)
    interval = selected[0]["arrival_interval_ms"]
    queues = np.array([row["queue_ms"] for row in selected])
    final_position = max(row["position"] for row in selected)
    result = {
        "load": load, "policy": policy, "arrival_interval_ms": interval, "offered_queries_per_second": 1000 / interval,
        "queries": n, "recall_at_1": sum(row["correct"] for row in selected) / n,
        "salad_call_rate": sum(row["salad_called"] for row in selected) / n,
        "main_service_to_arrival_interval_ratio": np.mean([row["service_ms"] for row in selected]) / interval,
        "max_older_outstanding_at_arrival": max(row["older_requests_outstanding_at_arrival"] for row in selected),
        "mean_older_outstanding_at_final_arrival": np.mean([
            row["older_requests_outstanding_at_arrival"] for row in selected if row["position"] == final_position
        ]),
        "share_queued_over_1ms": np.mean(queues > 1),
    }
    for metric in ("queue_ms", "end_to_end_ms", "service_ms", "prefetch_wait_ms", "worker_preprocess_ms"):
        values = [row[metric] for row in selected if row[metric] is not None]
        result.update({
            f"mean_{metric}": np.mean(values) if values else None,
            f"p50_{metric}": np.percentile(values, 50) if values else None,
            f"p95_{metric}": np.percentile(values, 95) if values else None,
        })
    return result


def balanced_load_order(loads, number):
    names = tuple(loads)
    n = len(names)
    if n == 3:
        orders = tuple(permutations(names))
        return orders[(number - 1) % len(orders)]
    offsets = [0] + [(i + 1) // 2 if i % 2 else n - i // 2 for i in range(1, n)]
    return tuple(names[(number - 1 + offset) % n] for offset in offsets)


@torch.inference_mode()
def evaluate(args, loads=LOADS, schedule_offset=0):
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
    rows, per_round = [], []
    policy_offsets = {load: i * (3 if len(loads) == 2 else 1) for i, load in enumerate(loads)}
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="trustvpr-prefetch") as worker:
        for number in range(1, args.rounds + 1):
            rng = np.random.default_rng(np.random.SeedSequence([adaptive.SEED, number]))
            order = rng.permutation(len(case.queries)).tolist()
            schedule_number = number + schedule_offset
            for load_slot, load in enumerate(balanced_load_order(loads, schedule_number), 1):
                interval = loads[load]
                policies = POLICY_ORDERS[(schedule_number - 1 + policy_offsets[load]) % len(POLICY_ORDERS)]
                round_rows = []
                for policy_slot, policy in enumerate(policies, 1):
                    gp3_prefetch.run_block(engine, banks, payloads, case.queries, order[:adaptive.WARMUP],
                                           threshold, worker, policy, number, 0, policy_slot)
                    timing = replay(engine, banks, case.queries, payloads, order, worker, policy, threshold, interval)
                    round_rows.extend({"load": load, "round": number, "load_order": load_slot,
                                       "policy_order": policy_slot, "arrival_interval_ms": interval, **row}
                                      for row in timing)
                per_round.extend({"round": number, **summarize(round_rows, load, policy)} for policy in POLICIES)
                rows.extend(round_rows)
                print(f"Round {number}/{args.rounds}: {load} ({interval} ms per arrival) completed", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    summary = [summarize(rows, load, policy) for load in loads for policy in POLICIES]
    paired_rows, intervals = [], []
    for load in loads:
        details, estimates = gp3_prefetch.paired_summaries(
            [row for row in per_round if row["load"] == load], ("p95_queue_ms", "mean_end_to_end_ms", "p95_end_to_end_ms"),
        )
        paired_rows.extend({"load": load, **row} for row in details)
        intervals.extend({"load": load, **row} for row in estimates)
    write_table(output / "per_query.csv", rows)
    write_table(output / "per_round.csv", per_round)
    write_table(output / "summary.csv", summary)
    write_table(output / "paired_round_deltas.csv", paired_rows)
    write_table(output / "paired_intervals.csv", intervals)
    with args.thresholds.open("rb") as stream:
        threshold_digest = file_digest(stream, "sha256").hexdigest()
    protocol = {
        "experiment": "GP3", "archive_md5": checksum, "matching_tolerance_frames": adaptive.TOLERANCE,
        "threshold": threshold, "threshold_source": str(args.thresholds), "threshold_source_sha256": threshold_digest,
        "rounds": args.rounds, "unique_queries": len(case.queries), "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None, "device": args.device,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "seed": adaptive.SEED,
        "schedule_offset": schedule_offset,
        "arrival_intervals_ms": loads,
        "interval_selection": "Fixed GP3 replay intervals in milliseconds: " + str(list(loads.values())),
        "arrival_model": "Each policy sees the same fixed schedule relative to its own clock origin and processes "
                         "the same shuffled 200-query stream in FIFO order. Scheduled arrivals advance independently "
                         "of service; backlog is retained until the stream drains.",
        "prefetch": "One CPU worker prepares at most one future query. The worker cannot read or transform an "
                    "image before its scheduled arrival. GPU work and fallback stay on the main thread.",
        "queue_ms": "Time from nominal arrival to main-thread service start, including the OS wake-up delay when idle. "
                    "For the prefetch policy this interval can contain useful CPU preprocessing.",
        "end_to_end_ms": "Time from nominal arrival to synchronized result, inclusive of queue and remaining worker wait.",
        "load_ratio": "Observed mean main-thread service latency divided by the fixed interarrival interval. "
                      "The prefetch worker may perform CPU work during the queue interval.",
        "order": "Use the same query permutation across all intervals and policies within each round. "
                 "Rotate a balanced load order and cycle through policy permutations; each stream runs uninterrupted.",
        "warmup_queries_before_stream": adaptive.WARMUP,
        "paired_intervals": "95% Student t intervals over differences of per-round measurements within this session.",
        "models": {name: encoder.provenance for name, encoder in engine.encoders.items()},
        "reference_builds": engine.reference_builds,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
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

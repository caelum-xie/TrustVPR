"""Compare host clocks, CUDA Events and GPU activity for the fixed GP3 DINOv2 cascade."""

import argparse
import json
from collections import defaultdict
from contextlib import nullcontext
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns
from zipfile import ZipFile

import numpy as np
import torch

from . import adaptive, confidence, gardens_point, gp3_retest
from .benchmark import write_table
from .image_archive import decode_image, verify_archive

DEFAULT_OUTPUT = Path("results/gp3_cuda")
POLICIES = ("dinov2", "always_salad")
TRACE_SAMPLES = 80
TRACE_BATCH = 20
PHASE_FIELDS = {
    "preprocess": ("preprocess_wall_ms", None),
    "host_to_device": ("h2d_wall_ms", "h2d_cuda_ms"),
    "model_forward": ("forward_dispatch_wall_ms", "forward_cuda_ms"),
    "cosine_and_top_k": ("cosine_enqueue_wall_ms", "cosine_cuda_ms"),
    "result_readback": ("readback_wall_ms", None),
    "retrieval_with_readback": ("retrieval_wall_ms", None),
    "encoder_wall": ("stage_wall_ms", None),
}
CUDA_FIELDS = ("h2d_cuda_ms", "forward_cuda_ms", "cosine_cuda_ms")


def ms(ns):
    return ns / 1e6


class TimedRetrieval:
    def __init__(self, engine, banks, threshold):
        self.engine = engine
        self.banks = banks
        self.threshold = threshold
        self.events = {model: tuple(torch.cuda.Event(enable_timing=True) for _ in range(4)) for model in engine.encoders}

    def retrieve(self, model, image, trace_label=None):
        encoder, bank = self.engine.encoders[model], self.banks[model]
        marks = self.events[model]
        stage_start = perf_counter_ns()
        cpu_batch = torch.stack([encoder.transform(image)])
        preprocess_done = perf_counter_ns()
        marks[0].record()
        batch = cpu_batch.to(self.engine.device)
        transfer_done = perf_counter_ns()
        marks[1].record()
        with torch.profiler.record_function(trace_label) if trace_label else nullcontext():
            forward_start, cpu_start = perf_counter_ns(), thread_time_ns()
            descriptor = encoder.encode_batch(batch)
            forward_done, cpu_done = perf_counter_ns(), thread_time_ns()
        marks[2].record()

        cosine_start = perf_counter_ns()
        descriptor = torch.nn.functional.normalize(descriptor.float(), dim=1)
        similarities = torch.mv(bank.descriptors, descriptor[0])
        if model == "dinov2":
            _, index = torch.max(similarities, dim=0)
            top = similarities.topk(2).values
        else:
            index = similarities.argmax()
        cosine_enqueued = perf_counter_ns()
        marks[3].record()
        readback_start = perf_counter_ns()
        margin = float(top[0].item()) - float(top[1].item()) if model == "dinov2" else None
        frame = int(bank.frames[index.item()])
        done = perf_counter_ns()
        return frame, margin, {
            "preprocess_wall_ms": ms(preprocess_done - stage_start),
            "h2d_wall_ms": ms(transfer_done - preprocess_done),
            "forward_dispatch_wall_ms": ms(forward_done - forward_start),
            "forward_thread_cpu_ms": ms(cpu_done - cpu_start),
            "cosine_enqueue_wall_ms": ms(cosine_enqueued - cosine_start),
            "readback_wall_ms": ms(done - readback_start),
            "retrieval_wall_ms": ms(done - cosine_start),
            "stage_wall_ms": ms(done - stage_start),
        }

    def infer(self, payload, policy, trace_label=None):
        model = "dinov2" if policy == "dinov2" else "salad"
        self.engine.synchronize()
        start = perf_counter_ns()
        image = decode_image(payload)
        decoded = perf_counter_ns()
        first, margin, primary = self.retrieve(model, image, trace_label)
        fallback = {}
        salad_frame = first if model == "salad" else None
        if model == "dinov2" and margin < self.threshold:
            salad_frame, _, fallback = self.retrieve("salad", image)
        self.engine.synchronize()
        end = perf_counter_ns()
        for name, timings in ((model, primary), ("salad", fallback)):
            if timings:
                marks = self.events[name]
                timings.update({field: a.elapsed_time(b) for field, a, b in zip(CUDA_FIELDS, marks[:-1], marks[1:])})
                timings["compute_cuda_span_ms"] = timings["forward_cuda_ms"] + timings["cosine_cuda_ms"]
        return {
            "policy": policy, "margin": margin, "salad_called": int(salad_frame is not None),
            "first_stage_frame": first if model == "dinov2" else None, "salad_frame": salad_frame,
            "predicted_frame": first if salad_frame is None else salad_frame,
            "decode_wall_ms": ms(decoded - start), "total_wall_ms": ms(end - start),
            **{f"primary_{field}": value for field, value in primary.items()},
            **{f"fallback_{field}": fallback.get(field) for field in primary},
        }


def stats(values, prefix):
    if not values:
        return {f"{prefix}_mean_ms": None, f"{prefix}_p50_ms": None, f"{prefix}_p95_ms": None}
    return {f"{prefix}_mean_ms": np.mean(values), f"{prefix}_p50_ms": np.percentile(values, 50),
            f"{prefix}_p95_ms": np.percentile(values, 95)}


def stage_summary(rows):
    direct = [row for row in rows if row["policy"] == "always_salad"]
    dino = [row for row in rows if row["policy"] == "dinov2"]
    without = [row for row in dino if not row["salad_called"]]
    fallback = [row for row in dino if row["salad_called"]]
    groups = (
        ("dinov2", "all", "primary", dino),
        ("dinov2", "no_fallback", "primary", without),
        ("dinov2", "fallback", "primary", fallback),
        ("dinov2", "fallback", "fallback", fallback),
        ("always_salad", "direct", "primary", direct),
    )
    result = []
    for policy, route, role, selected in groups:
        if not selected:
            continue
        phases = dict(PHASE_FIELDS)
        if role == "primary":
            phases.update({"decode": ("decode_wall_ms", None), "request_total": ("total_wall_ms", None)})
        for phase, (wall, cuda) in phases.items():
            full_wall = wall if phase in ("decode", "request_total") else f"{role}_{wall}"
            result.append({
                "policy": policy, "route": route, "role": role, "phase": phase, "requests": len(selected),
                **stats([row[full_wall] for row in selected], "wall"),
                **stats([row[f"{role}_{cuda}"] for row in selected] if cuda else [], "cuda"),
            })
    return result


def tail_summary(rows):
    metrics = (
        "decode_wall_ms", "total_wall_ms", "primary_stage_wall_ms", "primary_preprocess_wall_ms",
        "primary_h2d_wall_ms", "primary_h2d_cuda_ms", "primary_forward_dispatch_wall_ms",
        "primary_forward_thread_cpu_ms", "primary_forward_cuda_ms", "primary_cosine_enqueue_wall_ms",
        "primary_cosine_cuda_ms", "primary_readback_wall_ms", "primary_compute_cuda_span_ms",
    )
    normal_path = [row for row in rows if row["policy"] == "dinov2" and not row["salad_called"]]
    ranked = sorted(normal_path, key=lambda row: row["primary_stage_wall_ms"])
    count = max(1, round(len(ranked) * 0.05))
    center = (len(ranked) - count) // 2
    direct = {(row["round"], row["query_frame"]): row for row in rows if row["policy"] == "always_salad"}
    result = []
    for group, selected in (("middle_5_percent", ranked[center:center + count]), ("slowest_5_percent", ranked[-count:])):
        for policy, cohort in (("dinov2", selected), ("always_salad", [direct[r["round"], r["query_frame"]]
                                                                     for r in selected])):
            for metric in metrics:
                result.append({"cohort": group, "policy": policy, "metric": metric, "requests": len(cohort),
                               **stats([row[metric] for row in cohort], "cohort")})
    return result


def marked_kernel_times(trace):
    entries = [event for event in trace["traceEvents"] if event.get("ph") == "X" and "dur" in event]
    launches = defaultdict(list)
    for event in entries:
        if event.get("cat") in ("cuda_runtime", "cuda_driver", "cpu_op"):
            launches[event.get("pid"), event.get("tid")].append(event)
    kernels = defaultdict(list)
    by_external = defaultdict(list)
    for event in entries:
        if event.get("cat") == "kernel":
            args = event.get("args", {})
            if "correlation" in args:
                kernels[args["correlation"]].append(event)
            if "External id" in args:
                by_external[args["External id"]].append(event)
    result = {}
    for region in entries:
        label = region.get("name", "")
        if not label.startswith("gp3_forward_"):
            continue
        start, end = region["ts"], region["ts"] + region["dur"]
        activities = {}
        for event in launches[region.get("pid"), region.get("tid")]:
            if start <= event["ts"] < end:
                args = event.get("args", {})
                for kernel in (*kernels.get(args.get("correlation"), ()), *by_external.get(args.get("External id"), ())):
                    activities[id(kernel)] = kernel
        spans = sorted((kernel["ts"], kernel["ts"] + kernel["dur"]) for kernel in activities.values())
        if not spans:
            continue
        first, last = spans[0]
        span_start, busy = first, 0
        for start, end in spans[1:]:
            if start > last:
                busy += last - first
                first, last = start, end
            else:
                last = max(last, end)
        busy += last - first
        result[label] = {
            "kernel_count": len(spans), "kernel_active_ms": busy / 1e3,
            "first_to_last_kernel_ms": (last - span_start) / 1e3,
            "between_kernel_gap_ms": (last - span_start - busy) / 1e3,
        }
    return result


def collect_kernel_samples(engine, payloads, frames):
    indices = np.random.default_rng(adaptive.SEED).choice(len(payloads), size=TRACE_SAMPLES, replace=False)
    result = []
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with TemporaryDirectory() as temp:
        for start in range(0, len(indices), TRACE_BATCH):
            batch = indices[start:start + TRACE_BATCH]
            samples = {}
            with torch.profiler.profile(activities=activities) as trace:
                for offset, index in enumerate(batch):
                    label = f"gp3_forward_{start + offset}"
                    row = engine.infer(payloads[index], "dinov2", trace_label=label)
                    samples[label] = {"sample": start + offset + 1, "query_frame": frames[index].number,
                                      "salad_called": row["salad_called"],
                                      "forward_cuda_ms": row["primary_forward_cuda_ms"],
                                      "forward_dispatch_wall_ms": row["primary_forward_dispatch_wall_ms"],
                                      "forward_thread_cpu_ms": row["primary_forward_thread_cpu_ms"],
                                      "readback_wall_ms": row["primary_readback_wall_ms"]}
            path = Path(temp) / f"{start}.json"
            trace.export_chrome_trace(str(path))
            active = marked_kernel_times(json.loads(path.read_text(encoding="utf-8")))
            result.extend({**sample, **active[label]} for label, sample in samples.items() if label in active)
            path.unlink()
            print(f"CUDA activity: {len(result)}/{start + len(batch)} forward samples matched", flush=True)
    return result


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    threshold = gp3_retest.read_thresholds(args.thresholds)["dinov2"]
    checksum = verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5)
    model_path = confidence.DEFAULT_MODELS / "dinov2" / "logistic_regression.npz"
    engine = adaptive.OnlineRetrieval("cuda", adaptive.ConfidenceGate(model_path), first_stage="dinov2")
    with ZipFile(gardens_point.DEFAULT_ARCHIVE) as archive:
        case, = adaptive.experiment_cases(archive, gardens_point, "gardens_point_external",
                                          {"GP3": gardens_point.GP_EXPERIMENTS["GP3"]})
        banks = {model: engine.bank(archive, case, model) for model in engine.encoders}
        payloads = [archive.read(frame.member) for frame in case.queries]
    timed = TimedRetrieval(engine, banks, threshold)
    rows = []
    for number in range(1, args.rounds + 1):
        schedule = gp3_retest.round_schedule(len(payloads), number, POLICIES)
        for index, order in schedule[:adaptive.WARMUP]:
            for policy in order:
                timed.infer(payloads[index], policy)
        for index, order in schedule:
            frame = case.queries[index]
            for slot, policy in enumerate(order, 1):
                row = timed.infer(payloads[index], policy)
                rows.append({
                    "round": number, "order_within_query": slot, "query_frame": frame.number, **row,
                    "correct": int(abs(row["predicted_frame"] - frame.number) <= adaptive.TOLERANCE),
                })
        print(f"Round {number}/{args.rounds} complete", flush=True)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "per_query.csv", rows)
    write_table(output / "stage_summary.csv", stage_summary(rows))
    write_table(output / "tail_comparison.csv", tail_summary(rows))
    trace_error = None
    try:
        samples = collect_kernel_samples(timed, payloads, case.queries)
        if samples:
            write_table(output / "kernel_activity.csv", samples)
    except (RuntimeError, OSError, ValueError) as error:
        samples = []
        trace_error = str(error)
        print(f"CUDA activity collection failed: {error}", flush=True)
    with args.thresholds.open("rb") as stream:
        threshold_digest = file_digest(stream, "sha256").hexdigest()
    protocol = {
        "experiment": "GP3", "matching_tolerance_frames": adaptive.TOLERANCE, "archive_md5": checksum,
        "threshold": threshold, "threshold_source": str(args.thresholds), "threshold_source_sha256": threshold_digest,
        "threshold_rule": "Use SALAD only if the frozen DINOv2 Top-1 / Top-2 margin is strictly below the threshold.",
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "rounds": args.rounds, "unique_queries": len(case.queries), "seed": adaptive.SEED,
        "query_batch_size": 1, "reference_builds": engine.reference_builds,
        "models": {name: encoder.provenance for name, encoder in engine.encoders.items()},
        "wall_clock": "Per-request monotonic wall clock and a per-thread CPU clock for model dispatch. The wall forward "
                      "column measures the Python model call and kernel submission; it does not wait for GPU completion. "
                      "The readback column includes waiting for already enqueued work and reading scalar results.",
        "cuda_events": "Four same-stream events bound the H2D copy, encoder forward, and cosine/top-k enqueues. "
                       "The timed regions add no explicit stage synchronization; scalar reads and end-of-request "
                       "synchronization follow the existing retrieval. Event spans may include gaps between GPU activities.",
        "tail": "Rank no-fallback DINOv2 queries by first-stage wall time and compare slowest 5% with a middle 5% cohort. "
                "Direct SALAD records are matched by round and frame.",
        "kernel_activity": {
            "matched_samples": len(samples), "requested_samples": TRACE_SAMPLES, "error": trace_error,
            "method": "Independent profiler pass; CUDA launch correlation within each annotated forward links device "
                      "kernels. Sum the union of their activity intervals. The gap within first-to-last is time with no "
                      "attributed forward kernel active. Timing with profiler enabled is separate from the main benchmark.",
        },
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--rounds", type=int, default=gp3_retest.DEFAULT_ROUNDS)
    parser.add_argument("--thresholds", type=Path, default=gp3_retest.DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("At least one round is required.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for event and GPU activity timing.")
    evaluate(args)


if __name__ == "__main__":
    main()

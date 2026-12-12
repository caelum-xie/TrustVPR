"""Sweep validation-only SALAD budgets and measure the online paths they select."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from . import adaptive, confidence, gardens_point, nordland
from .benchmark import write_table
from .image_archive import decode_image, verify_archive

TARGETS = tuple(level / 100 for level in range(10, 100, 10))
DEFAULT_OUTPUT = Path("results/adaptive_sweep")
RANDOM = "random"
LABELS = {
    "max_similarity": "Max similarity",
    "top1_top2_margin": "Top-1 / Top-2 margin",
    "logistic_regression": "Logistic regression",
}
COLORS = ("#0072B2", "#B55C00", "#00825D")
POOLED = ("Nordland test", "Gardens Point external")


@dataclass(frozen=True)
class PathSample:
    correct: bool
    salad_called: bool
    latency_ms: float


def measure_paths(engines, archive, case, case_index, thresholds):
    banks = {
        name: {model: engine.bank(archive, case, model) for model in engine.encoders}
        for name, engine in engines.items()
    }
    payloads = [archive.read(frame.member) for frame in case.queries]
    baseline_engine = next(iter(engines))
    for payload in payloads[:adaptive.WARMUP]:
        for name, engine in engines.items():
            engine.infer(payload, banks[name], f"always_{name}")
            engine.infer(payload, banks[name], "logistic_regression", threshold=2.0)

    paths, query_rows, guided_paths = {}, [], {}
    timing_rng = np.random.default_rng(np.random.SeedSequence([adaptive.SEED, case_index, 100]))
    for index in timing_rng.permutation(len(payloads)):
        frame, payload = case.queries[index], payloads[index]
        decoded = decode_image(payload)
        requests = [("", "always_salad", True, None)]
        confidence_by_model = {}
        for name, engine in engines.items():
            bank = banks[name][name]
            scores = engine.scores(name, decoded, bank)
            confidence_by_model[name] = adaptive.confidence_values(engine, scores, bank)
            _, values = confidence_by_model[name]
            requests.extend(((name, f"always_{name}", False, None), (name, RANDOM, False, None),
                             (name, RANDOM, True, None)))
            for policy in confidence.METHODS:
                representative = {}
                for target in TARGETS:
                    threshold = thresholds[name][target][policy]
                    calls_salad = values[policy] < threshold
                    guided_paths[index, name, policy, target] = calls_salad
                    representative.setdefault(calls_salad, threshold)
                requests.extend((name, policy, calls_salad, threshold)
                                for calls_salad, threshold in representative.items())

        timing_rng.shuffle(requests)
        for name, policy, expected_call, threshold in requests:
            runner = name or baseline_engine
            first_stage_frame, salad_frame, score, elapsed = engines[runner].infer(
                payload, banks[runner], policy, threshold, random_route=(policy == RANDOM and expected_call),
            )
            calls_salad = salad_frame is not None
            first_frame, values = confidence_by_model.get(name, (None, {}))
            if calls_salad != expected_call or first_stage_frame != first_frame:
                raise RuntimeError(f"Online route changed for {case.experiment}/{frame.number} using {policy}")
            if policy in values and score != values[policy]:
                raise RuntimeError(f"Online confidence changed for {case.experiment}/{frame.number} using {policy}")
            chosen = salad_frame if calls_salad else first_stage_frame
            correct = abs(chosen - frame.number) <= adaptive.TOLERANCE
            paths[index, name, policy, calls_salad] = PathSample(correct, calls_salad, elapsed)
            query_rows.append({
                "experiment": case.experiment, "split": case.split, "query_frame": frame.number,
                "query_image": frame.member, "sample_order": len(query_rows) + 1, "first_stage": name, "policy": policy,
                "salad_called": int(calls_salad), "confidence": score, "measured_threshold": threshold,
                "first_stage_frame": first_stage_frame, "salad_frame": salad_frame, "predicted_frame": chosen,
                "correct": int(correct), "latency_ms": elapsed,
            })

    indices = range(len(payloads))
    shared_salad = [paths[i, "", "always_salad", True] for i in indices]
    samples = {name: {
        (f"always_{name}", None): [paths[i, name, f"always_{name}", False] for i in indices],
        ("always_salad", None): shared_salad,
    } for name in engines}
    for policy_index, policy in enumerate(confidence.METHODS):
        random_rng = np.random.default_rng(np.random.SeedSequence([adaptive.SEED, case_index, policy_index]))
        permutation = random_rng.permutation(len(payloads))
        for name in engines:
            for target in TARGETS:
                guided = [paths[i, name, policy, guided_paths[i, name, policy, target]] for i in indices]
                calls = sum(sample.salad_called for sample in guided)
                random_calls = set(permutation[:calls])
                samples[name][policy, target] = guided
                samples[name][f"random_{policy}", target] = [paths[i, name, RANDOM, i in random_calls] for i in indices]
    print(f"Measured {case.experiment}: {len(query_rows)} online paths", flush=True)
    return samples, query_rows


def measure_case(engine, archive, case, case_index, thresholds):
    name = engine.first_stage
    samples, rows = measure_paths({name: engine}, archive, case, case_index, {name: thresholds})
    single_stage_rows = [
        {"resnet18_frame" if key == "first_stage_frame" else key: value
         for key, value in row.items() if key != "first_stage"}
        for row in rows
    ]
    return samples[name], single_stage_rows


def summarize(experiment, split, samples, thresholds):
    baseline = samples["always_salad", None]
    salad_recall = np.mean([sample.correct for sample in baseline])
    salad_mean = np.mean([sample.latency_ms for sample in baseline])
    rows = []
    for (policy, target), records in samples.items():
        matched_policy = policy.removeprefix("random_") if policy.startswith("random_") else ""
        threshold = thresholds[target][policy] if target is not None and not matched_policy else None
        correct = sum(record.correct for record in records)
        calls = sum(record.salad_called for record in records)
        recall = correct / len(records)
        latency = np.array([record.latency_ms for record in records])
        latency_delta = latency.mean() - salad_mean
        rows.append({
            "experiment": experiment, "split": split, "policy": policy, "matched_policy": matched_policy,
            "validation_target_rate": target, "threshold": threshold, "queries": len(records),
            "correct": correct, "recall_at_1": recall, "salad_calls": calls, "salad_call_rate": calls / len(records),
            "mean_latency_ms": latency.mean(), "p50_latency_ms": np.percentile(latency, 50),
            "p95_latency_ms": np.percentile(latency, 95), "all_salad_recall_at_1": salad_recall,
            "all_salad_mean_latency_ms": salad_mean, "recall_drop_vs_salad_pp": (salad_recall - recall) * 100,
            "latency_delta_vs_salad_ms": latency_delta, "faster_than_salad": int(latency_delta < 0),
        })
    return rows


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    gate = adaptive.ConfidenceGate(args.confidence_model)
    archive_checksums = {
        "Nordland": verify_archive(nordland.DEFAULT_ARCHIVE, nordland.ORIGINAL_ARCHIVE_MD5),
        "Gardens Point": verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5),
    }
    engine = adaptive.OnlineRetrieval(args.device, gate)
    summary, calibration, path_samples = [], [], []
    thresholds = {}
    with ZipFile(nordland.DEFAULT_ARCHIVE) as nl, ZipFile(gardens_point.DEFAULT_ARCHIVE) as gp:
        validation = adaptive.validation_scores(engine, nl)
        for target in TARGETS:
            thresholds[target], rows = adaptive.thresholds_from_validation(validation, target)
            calibration.extend(rows)
        print("Frozen 27 thresholds from the pooled Nordland validation scores.", flush=True)
        groups = (
            (nl, adaptive.experiment_cases(nl, nordland, "nordland_test", nordland.NL_EXPERIMENTS,
                                          nordland.ROUTE_SPLITS["test"])),
            (gp, adaptive.experiment_cases(gp, gardens_point, "gardens_point_external", gardens_point.GP_EXPERIMENTS)),
        )
        case_index = 0
        for group, (archive, cases) in zip(POOLED, groups, strict=True):
            pooled = defaultdict(list)
            for case in cases:
                samples, rows = measure_case(engine, archive, case, case_index, thresholds)
                case_index += 1
                path_samples.extend(rows)
                summary.extend(summarize(case.experiment, case.split, samples, thresholds))
                for key, records in samples.items():
                    pooled[key].extend(records)
            summary.extend(summarize(group, "pooled", pooled, thresholds))

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "summary.csv", summary)
    write_table(output / "thresholds.csv", calibration)
    write_table(output / "path_samples.csv", path_samples)
    write_table(output / "validation_scores.csv", validation)
    with args.confidence_model.open("rb") as stream:
        model_digest = file_digest(stream, "sha256").hexdigest()
    protocol = {
        "archive_md5": archive_checksums, "matching_tolerance_frames": adaptive.TOLERANCE,
        "target_rates": TARGETS, "thresholds": thresholds,
        "threshold_rule": "Fit on pooled Nordland validation requests only; route when score < threshold.",
        "logistic_regression": {
            "encoder": "ResNet18", "fit_split": "Nordland train", "C_selected_on": "Nordland validation",
            "C": gate.regularization, "model_sha256": model_digest,
        },
        "reference_scope": "The designated reference sequence within the same dataset split as the query.",
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": np.__version__,
        "models": {model: encoder.provenance for model, encoder in engine.encoders.items()},
        "reference_builds": engine.reference_builds,
        "random_controls": {
            "seed": adaptive.SEED,
            "sampling": "One uniform permutation per case and gate; use its prefix to match the exact call count.",
        },
        "query_batch_size": 1, "cpu_threads": torch.get_num_threads(),
        "warmup_queries_per_case": adaptive.WARMUP,
        "measurement_order": "Randomized query order within each case and randomized path order within each query.",
        "measurement_seed": adaptive.SEED,
        "sample_reuse": "A query and gate are timed once per distinct branch selected by a frozen threshold. "
                        "Each measurement uses a representative frozen threshold that selects that branch. "
                        "All targets selecting the same branch reuse its measured latency and retrieval result. "
                        "Both random-routing branches are measured separately from the gates.",
        "latency_includes": "One real online request, including image decode, preprocessing, device transfer, "
                            "forward passes, cosine retrieval, routing and CUDA synchronization.",
        "latency_excludes": "Offline galleries, model load, ZIP reads, warmup, screening and metric aggregation.",
        "pooled_aggregation": "Micro-averaged accuracy, calls and latency from all query samples in each dataset.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def plot_curves(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for x_metric, scale, x_label, filename in (
        ("salad_call_rate", 100, "Actual SALAD call rate (%)", "recall_vs_call_rate.png"),
        ("mean_latency_ms", 1, "Mean measured latency (ms/query)", "recall_vs_latency.png"),
    ):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(12.4, 6.1))
        for ax, group in zip(axes, POOLED, strict=True):
            group_rows = [row for row in rows if row["experiment"] == group]
            for (policy, label), color in zip(LABELS.items(), COLORS, strict=True):
                for random in (False, True):
                    selected = f"random_{policy}" if random else policy
                    series = sorted((row for row in group_rows if row["policy"] == selected),
                                    key=lambda row: float(row["validation_target_rate"]))
                    ax.plot(
                        [scale * float(row[x_metric]) for row in series],
                        [100 * float(row["recall_at_1"]) for row in series],
                        color=color, alpha=0.82 if random else 1,
                        label=f"Random · {label}" if random else label,
                        linewidth=1.3 if random else 1.9, linestyle="--" if random else "-",
                        marker="o", markerfacecolor="white" if random else color, markersize=4.2,
                    )
            for policy, label, marker in (("always_resnet18", "All ResNet18", "^"), ("always_salad", "All SALAD", "D")):
                reference = next(row for row in group_rows if row["policy"] == policy)
                x, y = scale * float(reference[x_metric]), 100 * float(reference["recall_at_1"])
                ax.scatter(x, y, color="#292929", marker=marker, s=51, zorder=4, label=label)
                if policy == "always_salad" and scale == 1:
                    ax.axvline(x, linestyle=":", color="#777777", linewidth=1.1)
            ax.set_title(group, fontsize=13)
            ax.set_xlabel(x_label)
            ax.grid(alpha=0.22)
            ax.set_axisbelow(True)
            if scale == 100:
                ax.set_xlim(-3, 103)
        axes[0].set_ylabel("Recall@1 (%)")
        axes[0].set_ylim(10, 103)
        fig.suptitle("ResNet18 → SALAD routing sweep", fontsize=16)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.023), ncol=4, frameon=False, fontsize=9)
        fig.text(0.5, 0.15, "Points follow increasing validation targets from 10% to 90%.", ha="center", fontsize=9)
        fig.subplots_adjust(left=0.075, right=0.978, bottom=0.25, top=0.87, wspace=0.12)
        fig.savefig(output / filename, dpi=190, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--confidence-model", type=Path, default=adaptive.DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plots-only", action="store_true", help="Recreate figures from the existing summary CSV.")
    args = parser.parse_args()
    if not args.plots_only:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
        evaluate(args)
    plot_curves(args.output)


if __name__ == "__main__":
    main()

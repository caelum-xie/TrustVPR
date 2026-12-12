"""Compare ResNet18 and DINOv2 as first-stage encoders in the same SALAD sweep."""

import argparse
import csv
import json
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from . import adaptive, confidence, gardens_point, nordland
from .adaptive_sweep import LABELS, POOLED, TARGETS, measure_paths, summarize
from .benchmark import write_table
from .image_archive import verify_archive

DEFAULT_OUTPUT = Path("results/cascade_compare")
ENCODERS = {"resnet18": "ResNet18", "dinov2": "DINOv2 ViT-S/14"}
COLORS = {"resnet18": "#0072B2", "dinov2": "#B55C00"}


def compare_rows(summary):
    by_key = {(row["first_stage"], row["experiment"], row["policy"], row["validation_target_rate"]): row
              for row in summary}
    pairs = []
    for (name, experiment, policy, target), resnet in by_key.items():
        if name != "resnet18" or policy not in confidence.METHODS:
            continue
        dino = by_key["dinov2", experiment, policy, target]
        row = {
            "experiment": experiment, "split": resnet["split"], "policy": policy,
            "validation_target_rate": target, "queries": resnet["queries"],
            "all_salad_recall_at_1": resnet["all_salad_recall_at_1"],
            "all_salad_mean_latency_ms": resnet["all_salad_mean_latency_ms"],
        }
        for first_stage, guided in (("resnet18", resnet), ("dinov2", dino)):
            random = by_key[first_stage, experiment, f"random_{policy}", target]
            for field in ("threshold", "recall_at_1", "salad_call_rate", "mean_latency_ms",
                          "recall_drop_vs_salad_pp", "faster_than_salad"):
                row[f"{first_stage}_{field}"] = guided[field]
            row[f"{first_stage}_random_recall_at_1"] = random["recall_at_1"]
            row[f"{first_stage}_random_mean_latency_ms"] = random["mean_latency_ms"]
        row["dinov2_minus_resnet18_recall_pp"] = 100 * (dino["recall_at_1"] - resnet["recall_at_1"])
        row["dinov2_minus_resnet18_call_rate_pp"] = 100 * (dino["salad_call_rate"] - resnet["salad_call_rate"])
        row["dinov2_minus_resnet18_latency_ms"] = dino["mean_latency_ms"] - resnet["mean_latency_ms"]
        pairs.append(row)
    return pairs


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    checksums = {
        "Nordland": verify_archive(nordland.DEFAULT_ARCHIVE, nordland.ORIGINAL_ARCHIVE_MD5),
        "Gardens Point": verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5),
    }
    engines, gate_models = {}, {}
    for name in ENCODERS:
        path = args.model_dir / name / "logistic_regression.npz"
        gate = adaptive.ConfidenceGate(path)
        engines[name] = adaptive.OnlineRetrieval(args.device, gate, first_stage=name, shared_engine=engines.get("resnet18"))
        with path.open("rb") as stream:
            gate_models[name] = {"model_sha256": file_digest(stream, "sha256").hexdigest(), "C": gate.regularization}

    summary, calibration, validation, path_samples, thresholds = [], [], [], [], {}
    with ZipFile(nordland.DEFAULT_ARCHIVE) as nl, ZipFile(gardens_point.DEFAULT_ARCHIVE) as gp:
        for name, engine in engines.items():
            val = adaptive.validation_scores(engine, nl)
            for row in val:
                row["first_stage_frame"] = row.pop(f"{name}_frame")
            validation.extend({"first_stage": name, **row} for row in val)
            thresholds[name] = {}
            for target in TARGETS:
                thresholds[name][target], rows = adaptive.thresholds_from_validation(val, target)
                calibration.extend({"first_stage": name, **row} for row in rows)
            print(f"{ENCODERS[name]}: froze 27 thresholds from Nordland validation", flush=True)
        groups = (
            (nl, adaptive.experiment_cases(nl, nordland, "nordland_test", nordland.NL_EXPERIMENTS,
                                          nordland.ROUTE_SPLITS["test"])),
            (gp, adaptive.experiment_cases(gp, gardens_point, "gardens_point_external", gardens_point.GP_EXPERIMENTS)),
        )
        case_index = 0
        for group, (archive, cases) in zip(POOLED, groups, strict=True):
            pooled = {name: defaultdict(list) for name in ENCODERS}
            for case in cases:
                samples, rows = measure_paths(engines, archive, case, case_index, thresholds)
                case_index += 1
                path_samples.extend(rows)
                for name, paths in samples.items():
                    summary.extend({"first_stage": name, **row}
                                   for row in summarize(case.experiment, case.split, paths, thresholds[name]))
                    for key, records in paths.items():
                        pooled[name][key].extend(records)
            for name, paths in pooled.items():
                summary.extend({"first_stage": name, **row}
                               for row in summarize(group, "pooled", paths, thresholds[name]))

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    write_table(output / "summary.csv", summary)
    write_table(output / "comparison.csv", compare_rows(summary))
    write_table(output / "thresholds.csv", calibration)
    write_table(output / "validation_scores.csv", validation)
    write_table(output / "path_samples.csv", path_samples)
    shared = engines["resnet18"]
    protocol = {
        "archive_md5": checksums, "matching_tolerance_frames": adaptive.TOLERANCE,
        "target_rates": TARGETS, "thresholds": thresholds,
        "threshold_rule": "Select each encoder and gate's threshold on pooled NL1/NL2 validation only. "
                          "Use SALAD when score < threshold.",
        "logistic_regressions": gate_models,
        "gate_fit_split": "Nordland train with C selected on Nordland validation",
        "reference_scope": "Designated reference sequence within each independent split.",
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": np.__version__,
        "models": {**{name: engine.encoders[name].provenance for name, engine in engines.items()},
                   "salad": shared.encoders["salad"].provenance},
        "inference_dtype": {"resnet18": "float32", "dinov2": "float32", "cosine": "float32",
                            "salad": shared.encoders["salad"].provenance["precision"]},
        "reference_builds": shared.reference_builds,
        "query_batch_size": 1, "cpu_threads": torch.get_num_threads(), "seed": adaptive.SEED,
        "warmup_queries_per_case": adaptive.WARMUP,
        "measurement": "Randomize query order within each case and run both cascades in interleaved, randomized "
                       "order for each query. Measure a shared direct SALAD baseline once per query. "
                       "Use a frozen representative threshold and reuse a measured route only for thresholds "
                       "taking that same branch with the same encoder and confidence gate.",
        "random_controls": "A single uniform permutation per case and gate is shared across encoders. "
                           "Take its prefix of the exact call count for each encoder and target. "
                           "Measure random route branches independently of the confidence gates.",
        "latency": "Single real request including decode, preprocessing, device transfer, forward passes, "
                   "cosine retrieval, routing and CUDA synchronization. Excludes offline gallery construction, "
                   "model loading, ZIP reads, warmup, screening and aggregation.",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output.resolve()}", flush=True)


def plot_curves(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "summary.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for x_metric, scale, title, filename in (
        ("salad_call_rate", 100, "Actual SALAD call rate (%)", "recall_vs_call_rate.png"),
        ("mean_latency_ms", 1, "Mean measured latency (ms/query)", "recall_vs_latency.png"),
    ):
        fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.25), sharex="col", sharey="row")
        for i, (policy, label) in enumerate(LABELS.items()):
            for j, group in enumerate(POOLED):
                ax = axes[i, j]
                group_rows = [row for row in rows if row["experiment"] == group]
                for name, encoder in ENCODERS.items():
                    for random in (False, True):
                        code = f"random_{policy}" if random else policy
                        series = sorted((r for r in group_rows if r["first_stage"] == name and r["policy"] == code),
                                        key=lambda row: float(row["validation_target_rate"]))
                        color = COLORS[name]
                        ax.plot([scale * float(r[x_metric]) for r in series], [100 * float(r["recall_at_1"]) for r in series],
                                color=color, linestyle="--" if random else "-", marker="o", markersize=3.8,
                                markerfacecolor="white" if random else color, linewidth=1.25 if random else 1.9,
                                label=f"{encoder} · random" if random else encoder)
                baseline = next(row for row in group_rows if row["policy"] == "always_salad")
                x, y = scale * float(baseline[x_metric]), 100 * float(baseline["recall_at_1"])
                ax.scatter(x, y, marker="D", color="#292929", s=40, label="All SALAD", zorder=4)
                if x_metric == "mean_latency_ms":
                    ax.axvline(x, linestyle=":", color="#595959", linewidth=1)
                else:
                    ax.set_xlim(-3, 104)
                ax.grid(alpha=0.22)
                ax.set_axisbelow(True)
                if i == 0:
                    ax.set_title(group, fontsize=13, pad=10)
                if i == 2:
                    ax.set_xlabel(title)
                if j == 0:
                    ax.set_ylabel(f"{label}\nRecall@1 (%)")
        fig.suptitle("First-stage encoders for the SALAD cascade", fontsize=16)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.072), ncol=5, frameon=False, fontsize=9)
        fig.text(0.5, 0.035, "Points follow increasing Nordland validation targets from 10% to 90%.", ha="center", fontsize=9)
        fig.subplots_adjust(left=0.12, right=0.978, bottom=0.16, top=0.9, hspace=0.22, wspace=0.09)
        fig.savefig(output / filename, dpi=190, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model-dir", type=Path, default=confidence.DEFAULT_MODELS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if not args.plots_only:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
        evaluate(args)
    plot_curves(args.output)


if __name__ == "__main__":
    main()

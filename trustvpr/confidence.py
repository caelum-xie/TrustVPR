"""Fit and evaluate confidence in the correctness of frozen-model VPR matches."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import gardens_point, nordland
from .benchmark import DEEP_BASELINES, write_table
from .cached_sequences import Sequence, load_sequences
from .retrieval import cosine_scores, top_k_scores

TOP_K = 10
ENTROPY_TEMPERATURE = 0.05
CANDIDATE_C = (0.01, 0.1, 1.0, 10.0, 100.0)
FEATURES = (
    "max_similarity", "top1_top2_margin", "nonneighbor_margin",
    "top10_similarity_mean", "top10_similarity_std", "top10_entropy", "top10_neighbor_fraction",
)
METHODS = ("max_similarity", "top1_top2_margin", "logistic_regression")
DEFAULT_OUTPUT = Path("results/confidence")
DEFAULT_MODELS = Path("data/models/confidence")


def describe_scores(similarities: np.ndarray, reference_ids: np.ndarray, tolerance: int):
    candidates, top = top_k_scores(similarities, TOP_K)
    top = top.astype(np.float64)
    candidate_ids = reference_ids[candidates]
    neighbors = np.abs(reference_ids[None, :] - candidate_ids[:, :1]) <= tolerance
    best_distant = np.max(np.where(neighbors, -np.inf, similarities), axis=1)
    if not np.isfinite(best_distant).all():
        raise ValueError("Each query must have a reference candidate outside the winning frame neighborhood")
    probabilities = np.exp((top - top[:, :1]) / ENTROPY_TEMPERATURE)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    entropy = -(probabilities * np.log(probabilities)).sum(axis=1) / np.log(TOP_K)
    nearby_fraction = (np.abs(candidate_ids - candidate_ids[:, :1]) <= tolerance).mean(axis=1)
    features = np.column_stack((
        top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - best_distant,
        top.mean(axis=1), top.std(axis=1), entropy, nearby_fraction,
    ))
    return features, candidate_ids[:, :2]


def retrieval_features(reference: Sequence, queries: Sequence, tolerance: int):
    reference_ids = np.array([frame.number for frame in reference.frames])
    query_ids = np.array([frame.number for frame in queries.frames])
    similarities = cosine_scores(queries.vectors, reference.vectors)
    features, candidate_ids = describe_scores(similarities, reference_ids, tolerance)
    offsets = candidate_ids[:, 0] - query_ids
    return features, np.abs(offsets) <= tolerance, candidate_ids, offsets


def auc(correct: np.ndarray, scores: np.ndarray) -> float | None:
    if correct.all() or not correct.any():
        return None
    return float(roc_auc_score(correct, scores))


def select_estimator(train, validation):
    train_features = np.concatenate([entry[0] for entry in train])
    train_labels = np.concatenate([entry[1] for entry in train])
    if train_labels.all() or not train_labels.any():
        raise ValueError("Logistic regression requires both correct and incorrect training predictions")

    trials, best = [], None
    best_auc = -1.0
    for value in CANDIDATE_C:
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=value, solver="lbfgs", max_iter=2000))
        estimator.fit(train_features, train_labels)
        values = [auc(labels, estimator.predict_proba(features)[:, 1]) for features, labels, _, _ in validation]
        defined = [value for value in values if value is not None]
        if not defined:
            raise ValueError("A validation direction must have both correct and incorrect predictions")
        macro = float(np.mean(defined))
        trials.append({"C": value, "nl1_auroc": values[0], "nl2_auroc": values[1], "macro_auroc": macro})
        if macro > best_auc:
            best, best_auc = estimator, macro
    return best, trials


def risk_coverage(correct: np.ndarray, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-confidence, kind="stable")
    ordered_scores = confidence[order]
    # A threshold accepts all tied scores together, so no tie is broken with labels or route order.
    ends = np.r_[np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]) + 1, len(order)]
    cumulative_errors = np.cumsum(~correct[order])
    return ordered_scores[ends - 1], ends / len(order), cumulative_errors[ends - 1] / ends


def make_plot(records, output: Path, model_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    titles = {
        "NL1": "NL1  ·  Summer → winter", "NL2": "NL2  ·  Winter → summer",
        "GP1": "GP1  ·  Viewpoint", "GP2": "GP2  ·  Illumination", "GP3": "GP3  ·  Both changes",
    }
    styles = {
        "max_similarity": ("#A65618", "--", "Maximum similarity"),
        "top1_top2_margin": ("#61748B", ":", "Top-1 / Top-2 margin"),
        "logistic_regression": ("#005A70", "-", "Logistic regression"),
    }
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.6), sharex=True, sharey=True)
    for name, axis in zip(titles, axes.flat):
        for method, (color, linestyle, label) in styles.items():
            _, coverage, risk = records[name, method]
            axis.step(coverage, risk, where="pre", linewidth=1.8, color=color, linestyle=linestyle, label=label)
        axis.set_title(titles[name], loc="left", fontsize=11, fontweight="semibold")
        axis.set(ylim=(0, 1), xlim=(0, 1), xticks=(0, .25, .5, .75, 1), yticks=(0, .25, .5, .75, 1))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    axes.flat[-1].set_axis_off()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="center left", frameon=False, fontsize=10)
    fig.suptitle(f"{model_name} confidence  |  Risk–coverage", x=.075, y=.977, ha="left", fontsize=17)
    fig.text(.075, .918, "Nordland held-out routes and Gardens Point external evaluation", color="#465365", fontsize=10)
    fig.supxlabel("Coverage (% of queries accepted)", y=.035, fontsize=10)
    fig.supylabel("Risk (% of accepted matches that are wrong)", x=.025, fontsize=10)
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.10, hspace=.38, wspace=.19)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


def run(encoder_name: str, output: Path, model_dir: Path, cache_dir: Path | None = None) -> list[dict]:
    backend = DEEP_BASELINES[encoder_name]
    encoder = backend.SequenceFeatures(cache_dir or backend.DEFAULT_CACHE, "cpu", 32)
    nl, nl_sources = load_sequences(nordland, ("NL1",), nordland.NL_EXPERIMENTS, encoder)

    def nordland_entries(split):
        routes = {label: data.select(nordland.ROUTE_SPLITS[split]) for label, data in nl.items()}
        return [retrieval_features(routes[reference], routes[query], nordland.MATCHING_TOLERANCE)
                for reference, query in nordland.NL_EXPERIMENTS.values()]

    train, validation = nordland_entries("train"), nordland_entries("validation")
    estimator, trials = select_estimator(train, validation)
    scaler, regression = estimator.steps[0][1], estimator.steps[1][1]
    print(f"Selected C={regression.C:g} on Nordland validation", flush=True)

    # Evaluation happens after both fitting and hyperparameter selection.
    test = nordland_entries("test")
    gp, gp_sources = load_sequences(gardens_point, ("GP1", "GP2"), gardens_point.GP_EXPERIMENTS, encoder)
    external = [retrieval_features(gp[reference], gp[query], gardens_point.MATCHING_TOLERANCE)
                for reference, query in gardens_point.GP_EXPERIMENTS.values()]
    datasets = [("nordland_test", nordland.NL_EXPERIMENTS, test), ("gardens_point_external", gardens_point.GP_EXPERIMENTS, external)]

    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(model_dir / "logistic_regression.npz", features=FEATURES, C=regression.C,
             center=scaler.mean_, scale=scaler.scale_, coefficient=regression.coef_[0], intercept=regression.intercept_[0])
    write_table(output / "validation.csv", trials)
    per_query, metrics, curve_rows, curves = [], [], [], {}
    for split, pairs, entries in datasets:
        sequences = nl if split == "nordland_test" else gp
        for (experiment, (reference, query)), (features, labels, candidates, offsets) in zip(pairs.items(), entries, strict=True):
            queries = sequences[query].frames
            if split == "nordland_test":
                queries = queries[nordland.ROUTE_SPLITS["test"]]
            probability = estimator.predict_proba(features)[:, 1]
            for i, frame in enumerate(queries):
                per_query.append({
                    "experiment": experiment, "split": split, "reference_sequence": reference, "query_sequence": query,
                    "query_frame": frame.number, "query_image": frame.member, "top1_frame": int(candidates[i, 0]),
                    "top2_frame": int(candidates[i, 1]), "top1_frame_offset": int(offsets[i]), "correct": int(labels[i]),
                    **dict(zip(FEATURES, features[i])), "logistic_regression": probability[i],
                })
            for method, scores in zip(METHODS, (features[:, 0], features[:, 1], probability), strict=True):
                thresholds, coverage, risk = risk_coverage(labels, scores)
                curves[experiment, method] = thresholds, coverage, risk
                metrics.append({
                    "experiment": experiment, "split": split, "method": method, "query_count": len(labels),
                    "correct_count": int(labels.sum()), "auroc": auc(labels, scores),
                    "aurc": float(np.sum(np.diff(coverage, prepend=0) * risk)),
                })
                curve_rows.extend({"experiment": experiment, "method": method, "threshold": threshold,
                                   "coverage": accepted, "risk": error}
                                  for threshold, accepted, error in zip(thresholds, coverage, risk, strict=True))

    write_table(output / "per_query.csv", per_query)
    write_table(output / "auroc.csv", metrics)
    write_table(output / "risk_coverage.csv", curve_rows)
    make_plot(curves, output / "risk_coverage.png", encoder.name)
    protocol = {
        "encoder": encoder_name,
        "feature_sources": {"nordland": nl_sources, "gardens_point": gp_sources},
        "matching_tolerance_frames": nordland.MATCHING_TOLERANCE,
        "features": FEATURES, "top_k": TOP_K, "entropy_temperature": ENTROPY_TEMPERATURE,
        "train_validation_test_frame_ids": {
            split: [nl["Summer"].frames[bounds.start].number, nl["Summer"].frames[bounds.stop - 1].number]
            for split, bounds in nordland.ROUTE_SPLITS.items() if split in ("train", "validation", "test")
        },
        "training_queries": sum(len(entry[1]) for entry in train),
        "training_correct": int(sum(entry[1].sum() for entry in train)),
        "validation_queries": sum(len(entry[1]) for entry in validation),
        "validation_correct": int(sum(entry[1].sum() for entry in validation)),
        "selected_C": regression.C,
        "validation_selection": "Mean AUROC over defined Nordland validation directions; ties choose smaller C.",
        "auroc_positive_class": "Correct Top-1 retrieval",
        "risk": "Fraction of accepted predictions with incorrect Top-1 retrieval",
        "coverage": "Fraction of all queries accepted, keeping tied scores together at each threshold",
        "aurc": "Empirical right-step integral over the risk-coverage curve, including the first coverage increment",
        "environment": {"numpy": np.__version__, "scikit-learn": sklearn.__version__, "matplotlib": version("matplotlib")},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=DEEP_BASELINES, default="dinov2")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    output = args.output or (DEFAULT_OUTPUT / args.encoder)
    model_dir = args.model_dir or (DEFAULT_MODELS / args.encoder)
    try:
        run(args.encoder, output, model_dir, args.cache_dir)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"Confidence evaluation failed: {error}\n")
    print(f"Results: {output.resolve()}")


if __name__ == "__main__":
    main()

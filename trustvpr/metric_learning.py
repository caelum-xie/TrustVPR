"""Train PCA and triplet projections over cached DINOv2 features."""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import sklearn
import torch
from sklearn.decomposition import PCA
from torch import nn
from torch.nn.functional import normalize

from . import dinov2, gardens_point, nordland
from .benchmark import RECALL_KS, match_descriptors, write_query_results, write_table
from .cached_sequences import Sequence, load_sequences
from .retrieval import l2_normalize

SEEDS = (42, 123, 2026)
OUTPUT_DIMENSION = 128
HIDDEN_DIMENSION = 256
BATCH_SIZE = 128
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
MARGIN = 0.2
MAX_EPOCHS = 30
PATIENCE = 6
MIN_NEGATIVE_GAP = 10
HARD_CANDIDATES = 20
# Conservative bounds for the documented long stop on the Nordland training route.
STATION_FRAMES = (1285, 1799)
DEFAULT_OUTPUT = Path("results/metric_learning")
DEFAULT_MODELS = Path("data/models/metric_learning")


def hard_negatives(summer: np.ndarray, winter: np.ndarray, frame_ids: np.ndarray) -> np.ndarray:
    distances = np.abs(frame_ids[:, None] - frame_ids[None, :])
    stationary = (STATION_FRAMES[0] <= frame_ids) & (frame_ids <= STATION_FRAMES[1])
    allowed = (distances >= MIN_NEGATIVE_GAP) & ~(stationary[:, None] & stationary[None, :])
    if np.min(allowed.sum(axis=1)) < HARD_CANDIDATES:
        raise ValueError("Too few eligible cross-season training negatives")
    similarity = np.where(allowed, summer @ winter.T, -np.inf)
    # Global indices address the concatenated [summer, winter] training matrix.
    winter_candidates = np.argsort(-similarity, axis=1, kind="stable")[:, :HARD_CANDIDATES] + len(frame_ids)
    summer_candidates = np.argsort(-similarity.T, axis=1, kind="stable")[:, :HARD_CANDIDATES]
    return np.concatenate([winter_candidates, summer_candidates])


def score_pair(reference, queries, reference_vectors, query_vectors, tolerance):
    return match_descriptors(reference.frames, queries.frames, reference_vectors, query_vectors, tolerance)


def validation_scores(model: nn.Module, summer: Sequence, winter: Sequence) -> tuple[float, ...]:
    summer_vectors, winter_vectors = (project(model, sequence.vectors) for sequence in (summer, winter))
    tolerance = nordland.MATCHING_TOLERANCE
    forward = score_pair(summer, winter, summer_vectors, winter_vectors, tolerance)[2]
    reverse = score_pair(winter, summer, winter_vectors, summer_vectors, tolerance)[2]
    return tuple(float((forward[k].mean() + reverse[k].mean()) / 2) for k in RECALL_KS)


def project(model: nn.Module, vectors: np.ndarray) -> np.ndarray:
    with torch.inference_mode():
        inputs = torch.from_numpy(l2_normalize(vectors))
        return normalize(model(inputs), dim=1).numpy()


def train_projection(train_input, negative_ids, validation, seed, epochs):
    rng = np.random.default_rng(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(384, HIDDEN_DIMENSION), nn.GELU(), nn.Linear(HIDDEN_DIMENSION, OUTPUT_DIMENSION))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.TripletMarginLoss(margin=MARGIN, p=2)
    inputs = torch.from_numpy(train_input)
    season_count = len(train_input) // 2
    all_ids = np.arange(len(train_input))
    best_scores, best_state, best_epoch = (-1.0,), None, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(all_ids)
        negative = negative_ids[all_ids, rng.integers(HARD_CANDIDATES, size=len(all_ids))]
        epoch_loss = 0.0
        for begin in range(0, len(order), BATCH_SIZE):
            anchor_ids = order[begin:begin + BATCH_SIZE]
            positive_ids = (anchor_ids + season_count) % len(all_ids)
            triplets = np.concatenate([anchor_ids, positive_ids, negative[anchor_ids]])
            anchor, positive, negative_batch = normalize(model(inputs[triplets]), dim=1).chunk(3)
            loss = loss_function(anchor, positive, negative_batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(anchor_ids)

        model.eval()
        scores = validation_scores(model, *validation)
        history.append({"seed": seed, "epoch": epoch, "train_loss": epoch_loss / len(order),
                        **{f"val_recall_at_{k}": score for k, score in zip(RECALL_KS, scores)}})
        if scores > best_scores:
            best_scores, best_state, best_epoch = scores, deepcopy(model.state_dict()), epoch
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    print(f"Seed {seed}: validation Recall@1 {best_scores[0]:.2%}, selected epoch {best_epoch}/{len(history)}", flush=True)
    return model, history, {"seed": seed, "selected_epoch": best_epoch, "epochs_ran": len(history),
                            "validation_recall": dict(zip(RECALL_KS, best_scores))}


def evaluate(output, experiment, method, seed, reference, queries, transform, tolerance):
    name = method if seed is None else f"{method}_seed_{seed}"
    relative = Path(experiment.lower()) / name / "per_query.csv"
    csv_path = output / relative
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    reference_vectors, query_vectors = transform(reference.vectors), transform(queries.vectors)
    indices, scores, hits = score_pair(reference, queries, reference_vectors, query_vectors, tolerance)
    write_query_results(csv_path, reference.frames, queries.frames, indices, scores, hits)
    return {
        "experiment": experiment, "method": method, "seed": seed,
        "dimension": query_vectors.shape[1], "query_count": len(queries.frames),
        **{f"recall_at_{k}": float(hits[k].mean()) for k in RECALL_KS},
        **{f"hits_at_{k}": int(hits[k].sum()) for k in RECALL_KS},
        "per_query_csv": relative.as_posix(),
    }


def summarize(records):
    groups = {}
    for record in records:
        groups.setdefault((record["experiment"], record["method"]), []).append(record)
    output = []
    for (experiment, method), group in groups.items():
        row = {"experiment": experiment, "method": method, "runs": len(group),
               "dimension": group[0]["dimension"], "query_count": group[0]["query_count"]}
        for k in RECALL_KS:
            values = [record[f"recall_at_{k}"] for record in group]
            row[f"recall_at_{k}_mean"] = float(np.mean(values))
            row[f"recall_at_{k}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        output.append(row)
    return output


def run(output: Path, model_dir: Path, cache_dir: Path, epochs: int = MAX_EPOCHS) -> list[dict]:
    if epochs < 1:
        raise ValueError("Epoch count must be positive")
    encoder = dinov2.SequenceFeatures(cache_dir, "cpu", BATCH_SIZE)
    nordland_data, nl_sources = load_sequences(nordland, ("NL1",), nordland.NL_EXPERIMENTS, encoder)
    train = [nordland_data[season].select(nordland.ROUTE_SPLITS["train"]) for season in ("Summer", "Winter")]
    validation = [nordland_data[season].select(nordland.ROUTE_SPLITS["validation"]) for season in ("Summer", "Winter")]
    train_ids = np.array([frame.number for frame in train[0].frames])
    summer, winter = (l2_normalize(sequence.vectors) for sequence in train)
    training = np.concatenate([summer, winter])
    candidates = hard_negatives(summer, winter, train_ids)
    pca = PCA(n_components=OUTPUT_DIMENSION, svd_solver="full").fit(training)

    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(model_dir / "pca128.npz", mean=pca.mean_, components=pca.components_)
    projections, histories, selections = {}, [], []
    for seed in SEEDS:
        model, history, selected = train_projection(training, candidates, validation, seed, epochs)
        torch.save(model.state_dict(), model_dir / f"triplet_seed_{seed}.pt")
        projections[seed] = model
        histories.extend(history)
        selections.append(selected)
    write_table(output / "training_history.csv", histories)

    # Checkpoint selection is complete before any held-out evaluations.
    gardens_data, gp_sources = load_sequences(gardens_point, ("GP1", "GP2"), gardens_point.GP_EXPERIMENTS, encoder)
    held_out = {season: data.select(nordland.ROUTE_SPLITS["test"]) for season, data in nordland_data.items()}
    records = []
    for sequences, experiments, tolerance in (
        (held_out, nordland.NL_EXPERIMENTS, nordland.MATCHING_TOLERANCE),
        (gardens_data, gardens_point.GP_EXPERIMENTS, gardens_point.MATCHING_TOLERANCE),
    ):
        for experiment, (reference_label, query_label) in experiments.items():
            reference, queries = sequences[reference_label], sequences[query_label]
            evaluators = [
                ("dinov2", None, lambda vectors: vectors),
                ("pca128", None, lambda vectors: pca.transform(l2_normalize(vectors))),
            ]
            for seed, model in projections.items():
                evaluators.append(("triplet128", seed, lambda vectors, model=model: project(model, vectors)))
            records.extend(evaluate(output, experiment, method, seed, reference, queries, transform, tolerance)
                           for method, seed, transform in evaluators)

    summary = summarize(records)
    write_table(output / "per_run_metrics.csv", records)
    write_table(output / "summary.csv", summary)
    protocol = {
        "feature_sources": {"nordland": nl_sources, "gardens_point": gp_sources},
        "training_frame_range": [int(train_ids[0]), int(train_ids[-1])],
        "training_frame_pairs": len(train_ids),
        "validation_frame_range": [validation[0].frames[0].number, validation[0].frames[-1].number],
        "nordland_test_frame_range": [held_out["Summer"].frames[0].number, held_out["Summer"].frames[-1].number],
        "matching_tolerance_frames": nordland.MATCHING_TOLERANCE,
        "positive_rule": "Same frame ID in the opposite season",
        "negative_rule": "Opposite season, rank by frozen-feature cosine, sample uniformly from top eligible candidates",
        "minimum_negative_frame_gap": MIN_NEGATIVE_GAP,
        "station_pair_exclusion_range_inclusive": STATION_FRAMES,
        "hard_negative_candidates": HARD_CANDIDATES,
        "pca": {"dimension": OUTPUT_DIMENSION, "whiten": False,
                "explained_variance_ratio": float(pca.explained_variance_ratio_.sum())},
        "mlp": {"widths": [384, HIDDEN_DIMENSION, OUTPUT_DIMENSION], "activation": "GELU", "output_l2_normalized": True},
        "training": {"optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                     "triplet_margin": MARGIN, "batch_size": BATCH_SIZE, "max_epochs": epochs,
                     "patience": PATIENCE, "seeds": SEEDS},
        "selection": "Mean validation Recall@1 across both directions, then Recall@5, Recall@10 and earliest epoch",
        "selected_checkpoints": selections,
        "environment": {"torch": str(torch.__version__), "numpy": np.__version__, "scikit-learn": sklearn.__version__},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--cache-dir", type=Path, default=dinov2.DEFAULT_CACHE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        run(args.output, args.model_dir, args.cache_dir, args.epochs)
    except (BadZipFile, OSError, ValueError) as error:
        parser.exit(1, f"Metric learning failed: {error}\n")
    print(f"Results: {args.output.resolve()}")


if __name__ == "__main__":
    main()

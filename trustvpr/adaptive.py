"""Benchmark online ResNet18-to-SALAD routing with frozen validation thresholds."""

import argparse
import json
import platform
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch
from scipy.special import expit

from . import confidence, dinov2, gardens_point, nordland, resnet18, salad
from .benchmark import write_table
from .image_archive import Frame, decode_image, read_image, verify_archive

DEFAULT_OUTPUT = Path("results/adaptive")
DEFAULT_MODEL = confidence.DEFAULT_MODELS / "resnet18" / "logistic_regression.npz"
TOLERANCE = 2
REFERENCE_BATCH = 16
WARMUP = 8
SEED = 42
BASELINES = ("always_resnet18", "always_salad")
FIRST_STAGE_MODELS = {"resnet18": resnet18, "dinov2": dinov2}


@dataclass(frozen=True)
class Case:
    experiment: str
    split: str
    reference_label: str
    reference: list[Frame]
    queries: list[Frame]


@dataclass(frozen=True)
class ReferenceBank:
    frames: np.ndarray
    descriptors: torch.Tensor


class ConfidenceGate:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as model:
            if tuple(model["features"]) != confidence.FEATURES:
                raise ValueError("The fitted confidence features do not match the online extractor")
            self.center = model["center"]
            self.scale = model["scale"]
            self.coefficient = model["coefficient"]
            self.intercept = float(model["intercept"])
            self.regularization = float(model["C"])

    def probability(self, features: np.ndarray) -> float:
        return float(expit(((features - self.center) / self.scale) @ self.coefficient + self.intercept))


class OnlineRetrieval:
    def __init__(self, device: str, gate: ConfidenceGate, first_stage="resnet18", shared_engine=None):
        self.device = device
        self.gate = gate
        self.first_stage = first_stage
        model = FIRST_STAGE_MODELS[first_stage]
        initial = model.SequenceFeatures(model.DEFAULT_CACHE, device, REFERENCE_BATCH)
        initial.load_model()
        self.encoders = {first_stage: initial}
        self.banks: dict[tuple[str, str, str], ReferenceBank] = {}
        self.reference_builds = []
        if shared_engine is None:
            fallback = salad.SequenceFeatures(salad.DEFAULT_CACHE, device, REFERENCE_BATCH)
            fallback.load_model()
        else:
            if shared_engine.device != device:
                raise ValueError("Shared retrieval models must use the same device")
            fallback = shared_engine.encoders["salad"]
            self.banks = shared_engine.banks
            self.reference_builds = shared_engine.reference_builds
        self.encoders["salad"] = fallback

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def preprocess(self, model: str, images) -> torch.Tensor:
        transform = self.encoders[model].transform
        return torch.stack([transform(image) for image in images])

    def encode_preprocessed(self, model: str, batch: torch.Tensor) -> torch.Tensor:
        descriptors = self.encoders[model].encode_batch(batch.to(self.device)).float()
        return torch.nn.functional.normalize(descriptors, dim=1)

    def encode(self, model: str, images) -> torch.Tensor:
        return self.encode_preprocessed(model, self.preprocess(model, images))

    def bank(self, archive: ZipFile, case: Case, model: str) -> ReferenceBank:
        key = (case.split, case.reference_label, model)
        if key not in self.banks:
            self.synchronize()
            start = perf_counter_ns()
            blocks = []
            for offset in range(0, len(case.reference), REFERENCE_BATCH):
                images = [read_image(archive, frame) for frame in case.reference[offset:offset + REFERENCE_BATCH]]
                blocks.append(self.encode(model, images))
            ids = np.array([frame.number for frame in case.reference])
            self.banks[key] = ReferenceBank(ids, torch.cat(blocks))
            self.synchronize()
            self.reference_builds.append({
                "split": case.split, "reference_sequence": case.reference_label, "model": model,
                "frames": len(ids), "elapsed_ms": (perf_counter_ns() - start) / 1e6,
            })
        return self.banks[key]

    def scores(self, model: str, image, bank: ReferenceBank) -> torch.Tensor:
        return torch.mv(bank.descriptors, self.encode(model, [image])[0])

    def close_match(self, scores: torch.Tensor, bank: ReferenceBank, policy: str) -> tuple[int, float | None]:
        if policy == "logistic_regression":
            features, candidate_ids = confidence.describe_scores(
                scores.cpu().numpy()[None, :], bank.frames, TOLERANCE,
            )
            return int(candidate_ids[0, 0]), self.gate.probability(features[0])

        best, index = torch.max(scores, dim=0)
        score = None
        if policy == "max_similarity":
            score = float(best.item())
        if policy == "top1_top2_margin":
            top = scores.topk(2).values
            score = float(float(top[0].item()) - float(top[1].item()))
        return int(bank.frames[index.item()]), score

    def route_score(self, similarities, bank, policy, controller):
        if policy == "learned_priority":
            features, ids = confidence.describe_scores(similarities.cpu().numpy()[None, :], bank.frames, TOLERANCE)
            return int(ids[0, 0]), controller.score(features[0])
        return self.close_match(similarities, bank, policy)

    def infer(self, payload, banks, policy, threshold=None, random_route=False, stage_times=None, prepared=None,
              controller=None):
        if controller is not None and (policy not in ("top1_top2_margin", "learned_priority")
                                       or threshold is not None or random_route):
            raise ValueError("Online control requires an exclusive routing policy")
        if policy == "learned_priority" and (controller is None or self.first_stage != "dinov2"):
            raise ValueError("Learned priority requires DINOv2 and a controller")
        self.synchronize()
        start = perf_counter_ns()
        image = decode_image(payload) if prepared is None else prepared[0]
        if stage_times is not None:
            decoded = perf_counter_ns()
            first_stage_ns, salad_ns = 0, 0
        first_stage_frame, salad_frame, score = None, None, None
        if policy != "always_salad":
            bank = banks[self.first_stage]
            if prepared is None:
                similarities = self.scores(self.first_stage, image, bank)
            else:
                descriptor = self.encode_preprocessed(self.first_stage, prepared[1])
                similarities = torch.mv(bank.descriptors, descriptor[0])
            first_stage_frame, score = self.route_score(similarities, bank, policy, controller)
            if stage_times is not None:
                first_stage_ns = perf_counter_ns() - decoded
        fallback = controller.step(score) if controller is not None else (threshold is not None and score < threshold)
        if policy == "always_salad" or random_route or fallback:
            if stage_times is not None:
                salad_start = perf_counter_ns()
            bank = banks["salad"]
            salad_frame = int(bank.frames[self.scores("salad", image, bank).argmax().item()])
            if stage_times is not None:
                salad_ns = perf_counter_ns() - salad_start
        self.synchronize()
        elapsed = perf_counter_ns() - start
        if stage_times is not None:
            decode_ns = decoded - start
            stage_times.update({
                "decode_ms": decode_ns / 1e6,
                "first_stage_ms": first_stage_ns / 1e6,
                "salad_ms": salad_ns / 1e6,
                "routing_and_sync_ms": (elapsed - decode_ns - first_stage_ns - salad_ns) / 1e6,
            })
        return first_stage_frame, salad_frame, score, elapsed / 1e6


def experiment_cases(archive, dataset, split, pairs, bounds=slice(None)):
    for experiment, (reference_label, _) in pairs.items():
        reference, queries = dataset.read_sequences(archive, experiment)
        yield Case(experiment, split, reference_label, reference[bounds], queries[bounds])


def threshold_at_rate(scores: np.ndarray, target: float) -> float:
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite validation confidence")
    values, counts = np.unique(scores, return_counts=True)
    reachable = np.r_[0, np.cumsum(counts)]
    cut = int(np.argmin(np.abs(reachable - target * len(scores))))
    if cut == len(values):
        return float(np.nextafter(values[-1], np.inf))
    return float(values[cut])


def confidence_values(engine, scores, bank):
    features, candidates = confidence.describe_scores(scores.cpu().numpy()[None, :], bank.frames, TOLERANCE)
    max_score, margin = features[0, :2]
    return int(candidates[0, 0]), {
        "max_similarity": float(max_score), "top1_top2_margin": float(margin),
        "logistic_regression": engine.gate.probability(features[0]),
    }


def validation_scores(engine, archive):
    rows = []
    for case in experiment_cases(archive, nordland, "nordland_validation", nordland.NL_EXPERIMENTS,
                                 nordland.ROUTE_SPLITS["validation"]):
        bank = engine.bank(archive, case, engine.first_stage)
        for frame in case.queries:
            scores = engine.scores(engine.first_stage, read_image(archive, frame), bank)
            candidate, values = confidence_values(engine, scores, bank)
            rows.append({
                "experiment": case.experiment, "query_frame": frame.number,
                f"{engine.first_stage}_frame": candidate, **values,
            })
    return rows


def thresholds_from_validation(rows, target):
    thresholds = {}
    calibration = []
    for policy in confidence.METHODS:
        threshold = threshold_at_rate(np.array([row[policy] for row in rows]), target)
        thresholds[policy] = threshold
        for experiment in ("pooled", *nordland.NL_EXPERIMENTS):
            scores = [row[policy] for row in rows if experiment == "pooled" or row["experiment"] == experiment]
            calls = sum(score < threshold for score in scores)
            calibration.append({
                "policy": policy, "experiment": experiment, "threshold": threshold, "target_rate": target,
                "queries": len(scores), "salad_calls": int(calls), "salad_call_rate": calls / len(scores),
            })
    return thresholds, calibration


def calibrate(engine, archive, target):
    rows = validation_scores(engine, archive)
    thresholds, calibration = thresholds_from_validation(rows, target)
    return thresholds, calibration, rows


def run_policy(engine, case, payloads, banks, policy, threshold, matched_policy, mask):
    # Prime this policy on the current database with the same batch size as measured requests.
    for payload, random_route in zip(payloads[:WARMUP], mask[:WARMUP], strict=True):
        engine.infer(payload, banks, policy, threshold, random_route)
    rows = []
    for frame, payload, random_route in zip(case.queries, payloads, mask, strict=True):
        resnet_frame, salad_frame, score, elapsed = engine.infer(payload, banks, policy, threshold, random_route)
        chosen = resnet_frame if salad_frame is None else salad_frame
        rows.append({
            "experiment": case.experiment, "split": case.split, "policy": policy, "matched_policy": matched_policy,
            "query_frame": frame.number, "query_image": frame.member, "reference_sequence": case.reference_label,
            "resnet18_called": int(resnet_frame is not None), "salad_called": int(salad_frame is not None),
            "resnet18_frame": resnet_frame, "salad_frame": salad_frame, "predicted_frame": chosen,
            "confidence": score, "threshold": threshold, "correct": int(abs(chosen - frame.number) <= TOLERANCE),
            "latency_ms": elapsed,
        })
    latency = np.array([row["latency_ms"] for row in rows])
    correct = sum(row["correct"] for row in rows)
    calls = sum(row["salad_called"] for row in rows)
    summary = {
        "experiment": case.experiment, "split": case.split, "policy": policy, "matched_policy": matched_policy,
        "queries": len(rows), "correct": correct, "recall_at_1": correct / len(rows), "salad_calls": calls,
        "salad_call_rate": calls / len(rows), "mean_latency_ms": latency.mean(),
        "p50_latency_ms": np.percentile(latency, 50), "p95_latency_ms": np.percentile(latency, 95),
    }
    return rows, summary


def benchmark_case(engine, archive, case, thresholds, case_index):
    banks = {model: engine.bank(archive, case, model) for model in engine.encoders}
    payloads = [archive.read(frame.member) for frame in case.queries]
    no_random = np.zeros(len(payloads), dtype=bool)
    rows, summaries = [], []
    for policy in (*BASELINES, *confidence.METHODS):
        records, summary = run_policy(engine, case, payloads, banks, policy, thresholds.get(policy), "", no_random)
        rows.extend(records)
        summaries.append(summary)
    for policy_index, guided in enumerate(summaries[len(BASELINES):]):
        matched_policy = guided["policy"]
        random = np.random.default_rng(np.random.SeedSequence([SEED, case_index, policy_index]))
        mask = no_random.copy()
        mask[random.choice(len(mask), size=guided["salad_calls"], replace=False)] = True
        records, summary = run_policy(
            engine, case, payloads, banks, f"random_{matched_policy}", None, matched_policy, mask,
        )
        rows.extend(records)
        summaries.append(summary)
    print(f"Measured {case.experiment}: {len(rows)} timed requests", flush=True)
    return rows, summaries


@torch.inference_mode()
def evaluate(args):
    torch.set_num_threads(2)
    gate = ConfidenceGate(args.confidence_model)
    archive_checksums = {
        "Nordland": verify_archive(nordland.DEFAULT_ARCHIVE, nordland.ORIGINAL_ARCHIVE_MD5),
        "Gardens Point": verify_archive(gardens_point.DEFAULT_ARCHIVE, gardens_point.ORIGINAL_ARCHIVE_MD5),
    }
    engine = OnlineRetrieval(args.device, gate)
    per_query, summary = [], []
    with ZipFile(nordland.DEFAULT_ARCHIVE) as nl, ZipFile(gardens_point.DEFAULT_ARCHIVE) as gp:
        thresholds, calibration, validation = calibrate(engine, nl, args.target_rate)
        print(f"Frozen validation thresholds: {thresholds}", flush=True)
        nl_test = experiment_cases(nl, nordland, "nordland_test", nordland.NL_EXPERIMENTS,
                                   nordland.ROUTE_SPLITS["test"])
        gp_external = experiment_cases(gp, gardens_point, "gardens_point_external", gardens_point.GP_EXPERIMENTS)
        cases = [(nl, case) for case in nl_test] + [(gp, case) for case in gp_external]
        for case_index, (archive, case) in enumerate(cases):
            rows, summaries = benchmark_case(engine, archive, case, thresholds, case_index)
            per_query.extend(rows)
            summary.extend(summaries)

    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "per_query.csv", per_query)
    write_table(args.output / "summary.csv", summary)
    write_table(args.output / "thresholds.csv", calibration)
    write_table(args.output / "validation_scores.csv", validation)
    with args.confidence_model.open("rb") as stream:
        model_digest = file_digest(stream, "sha256").hexdigest()
    protocol = {
        "archive_md5": archive_checksums, "matching_tolerance_frames": TOLERANCE,
        "reference_scope": "All gallery frames in the same split and reference sequence as the query.",
        "routing_rule": "Run ResNet18 first; use SALAD's standalone Top-1 only if routed.",
        "threshold_rule": "Closest reachable target on pooled NL1/NL2 validation; route when score < threshold; "
                          "ties in reachable counts favor fewer calls.",
        "validation_target_salad_call_rate": args.target_rate, "thresholds": thresholds,
        "logistic_regression": {
            "encoder": "ResNet18", "fit_split": "Nordland train", "C_selected_on": "Nordland validation",
            "C": gate.regularization, "features": confidence.FEATURES, "model_sha256": model_digest,
        },
        "random_control": {
            "seed": SEED, "sampling": "Uniform without replacement within experiment; exactly matched call count.",
        },
        "device": args.device, "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "platform": platform.platform(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "torch_cpu_threads": torch.get_num_threads(), "inference_dtype": {
            "resnet18": "float32", "salad": engine.encoders["salad"].provenance["precision"], "cosine": "float32",
        },
        "models": {model: encoder.provenance for model, encoder in engine.encoders.items()},
        "query_batch_size": 1, "warmup_requests_per_policy_and_case": WARMUP,
        "reference_batch_size": REFERENCE_BATCH, "reference_builds": engine.reference_builds,
        "latency_includes": "Decode in-memory compressed image, preprocess, device transfer, forward pass, cosine "
                            "retrieval, routing and conditional second-stage execution, with CUDA synchronization.",
        "latency_excludes": "ZIP reads, model load, reference gallery construction, warmup, metrics and CSV writing.",
        "inference_order": [row["policy"] for row in summary if row["experiment"] == cases[0][1].experiment],
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {args.output.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--confidence-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--target-rate", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 0 <= args.target_rate <= 1:
        parser.error("--target-rate must be in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu to measure this host.")
    evaluate(args)


if __name__ == "__main__":
    main()

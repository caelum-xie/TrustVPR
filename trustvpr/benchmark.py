"""Run a Gardens Point or Nordland baseline and export retrieval results."""

import argparse
import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import PIL
from PIL import Image

from . import dinov2, gardens_point, nordland, resnet18, salad
from .alignment import write_contact_sheet
from .image_archive import Frame, read_image, verify_archive
from .retrieval import top_k_cosine

IMAGE_SIZE = (64, 48)
RECALL_KS = (1, 5, 10)
EXPERIMENTS = {**gardens_point.GP_EXPERIMENTS, **nordland.NL_EXPERIMENTS}
HOG_OPTIONS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": False,
}


def grayscale_image(archive: ZipFile, frame: Frame) -> np.ndarray:
    image = read_image(archive, frame).convert("L")
    return np.asarray(image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)


def pixel_descriptors(archive: ZipFile, frames: list[Frame]) -> np.ndarray:
    return np.stack([grayscale_image(archive, frame).ravel() for frame in frames])


def hog_descriptors(archive: ZipFile, frames: list[Frame]) -> np.ndarray:
    from skimage.feature import hog

    return np.stack([hog(grayscale_image(archive, frame), **HOG_OPTIONS) for frame in frames])


BASELINES = {
    "pixel": ("Grayscale Pixel + exact cosine nearest neighbor", pixel_descriptors),
    "hog": ("HOG + exact cosine nearest neighbor", hog_descriptors),
}
DEEP_BASELINES = {"resnet18": resnet18, "dinov2": dinov2, "salad": salad}
METHODS = (*BASELINES, *DEEP_BASELINES)


def write_table(path: Path, records: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def match_descriptors(
    reference: list[Frame],
    queries: list[Frame],
    reference_descriptors: np.ndarray,
    query_descriptors: np.ndarray,
    tolerance: int,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    indices, scores = top_k_cosine(query_descriptors, reference_descriptors, max(RECALL_KS))
    reference_ids = np.array([frame.number for frame in reference])
    query_ids = np.array([frame.number for frame in queries])
    within_tolerance = np.abs(reference_ids[indices] - query_ids[:, None]) <= tolerance
    hits = {k: within_tolerance[:, :k].any(axis=1) for k in RECALL_KS}
    return indices, scores, hits


def write_query_results(
    output: Path,
    reference: list[Frame],
    queries: list[Frame],
    indices: np.ndarray,
    scores: np.ndarray,
    recall_hits: dict[int, np.ndarray],
) -> None:
    fields = ["query_frame", "query_image", "ground_truth_frame", "ground_truth_image",
              "top1_frame_offset", "top1_absolute_frame_error"]
    fields.extend(f"hit_at_{k}" for k in RECALL_KS)
    for rank in range(1, max(RECALL_KS) + 1):
        fields.extend([f"rank_{rank}_frame", f"rank_{rank}_cosine"])

    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, query in enumerate(queries):
            expected = reference[row]
            offset = reference[indices[row, 0]].number - expected.number
            values = [query.number, query.member, expected.number, expected.member,
                      offset, abs(offset)]
            values.extend(int(recall_hits[k][row]) for k in RECALL_KS)
            for column, candidate in enumerate(indices[row]):
                values.extend([reference[candidate].number, f"{scores[row, column]:.9f}"])
            writer.writerow(values)


def write_alignment_figure(
    output: Path, archive: ZipFile, reference: list[Frame], queries: list[Frame], experiment: str
) -> list[int]:
    reference_label, query_label = gardens_point.GP_EXPERIMENTS[experiment]
    return write_contact_sheet(
        output, archive, reference, queries, np.linspace(0, len(queries) - 1, 8, dtype=int).tolist(),
        title=f"Gardens Point {experiment} | Frame alignment check",
        subtitle="Eight evenly spaced same-ID pairs from the original sequences",
        labels=(f"{reference_label} | reference", f"{query_label} | query"),
    )


def run(
    archive_path: Path,
    output_dir: Path,
    method: str = "pixel",
    *,
    experiment: str = "GP2",
    scope: str = "full",
    cache_dir: Path | None = None,
    device: str = "auto",
    batch_size: int = 32,
) -> dict:
    reference_label, query_label = EXPERIMENTS[experiment]
    dataset = nordland if experiment in nordland.NL_EXPERIMENTS else gardens_point
    encoder = DEEP_BASELINES.get(method)
    if scope not in ("full", "test") or (dataset is gardens_point and scope != "full"):
        raise ValueError("The test scope is only available for Nordland")
    checksum = verify_archive(archive_path, dataset.ORIGINAL_ARCHIVE_MD5)

    sample_ids = None
    test = nordland.ROUTE_SPLITS["test"] if scope == "test" else slice(None)
    with ZipFile(archive_path) as archive:
        reference, queries = dataset.read_sequences(archive, experiment)
        if encoder is not None:
            method_label = encoder.DESCRIPTION
            features = encoder.SequenceFeatures(cache_dir or encoder.DEFAULT_CACHE, device, batch_size)
            query_descriptors, query_meta = features.get(archive, queries, checksum, query_label)
            reference_descriptors, reference_meta = features.get(archive, reference, checksum, reference_label)
            reference, queries = reference[test], queries[test]
            query_descriptors, reference_descriptors = query_descriptors[test], reference_descriptors[test]
        else:
            method_label, describe = BASELINES[method]
            reference, queries = reference[test], queries[test]
            query_descriptors = describe(archive, queries)
            reference_descriptors = describe(archive, reference)
        indices, scores, hits = match_descriptors(
            reference, queries, reference_descriptors, query_descriptors, dataset.MATCHING_TOLERANCE
        )

        output_dir.mkdir(parents=True, exist_ok=True)
        if experiment == "GP2" and method == "pixel":
            sample_ids = write_alignment_figure(
                output_dir / "frame_alignment.png", archive, reference, queries, experiment
            )
        write_query_results(output_dir / "per_query.csv", reference, queries, indices, scores, hits)

    metrics = {
        "experiment": experiment,
        "reference_sequence": reference_label,
        "query_sequence": query_label,
        "dataset_doi": dataset.DATASET_DOI,
        "archive_md5": checksum,
        "reference_count": len(reference),
        "query_count": len(queries),
        "frame_number_range": [queries[0].number, queries[-1].number],
        "matching_tolerance_frames": dataset.MATCHING_TOLERANCE,
        "method": method_label,
    }
    if encoder is not None:
        metrics[method] = encoder.CONFIG
        metrics["feature_sources"] = {"query": query_meta, "reference": reference_meta}
    else:
        metrics["resize_width_height"] = list(IMAGE_SIZE)
        metrics["resize_interpolation"] = "bilinear"
    metrics.update({
        "descriptor_dimension": query_descriptors.shape[1],
        "recall": {f"Recall@{k}": float(hits[k].mean()) for k in RECALL_KS},
        "hit_counts": {f"Recall@{k}": int(hits[k].sum()) for k in RECALL_KS},
    })
    if dataset is nordland:
        metrics["scope"] = scope
    environment = {"python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__}
    if sample_ids is not None:
        metrics["alignment_sample_frame_numbers"] = sample_ids
    if method == "hog":
        metrics["hog_parameters"] = HOG_OPTIONS
        environment["scikit-image"] = version("scikit-image")
    metrics["environment"] = environment
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="defaults to the experiment's dataset ZIP under data/")
    parser.add_argument("--experiment", choices=EXPERIMENTS, type=str.upper, default="GP2")
    parser.add_argument("--method", choices=METHODS, default="pixel")
    parser.add_argument("--scope", choices=("full", "test"), default="full", help="Nordland evaluation scope")
    parser.add_argument("--output", type=Path, help="defaults to a directory under results/")
    parser.add_argument("--cache-dir", type=Path, help="defaults to data/features/<method> for frozen encoders")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="device for new neural features")
    parser.add_argument("--batch-size", type=int, default=32, help="neural feature extraction batch size")
    args = parser.parse_args()
    is_nordland = args.experiment in nordland.NL_EXPERIMENTS
    default_archive = nordland.DEFAULT_ARCHIVE if is_nordland else gardens_point.DEFAULT_ARCHIVE
    suffix = f"_{args.scope}" if is_nordland else ""
    output_dir = args.output or Path(f"results/{args.experiment.lower()}_{args.method}{suffix}")
    try:
        metrics = run(
            args.archive or default_archive, output_dir, method=args.method,
            experiment=args.experiment, scope=args.scope,
            cache_dir=args.cache_dir, device=args.device, batch_size=args.batch_size,
        )
    except ModuleNotFoundError as error:
        if error.name in ("torch", "torchvision"):
            parser.exit(1, "Neural feature extraction requires matching torch and torchvision installations. See README.md.\n")
        if error.name in ("transformers", "safetensors"):
            parser.exit(1, "DINOv2 feature extraction requires Transformers and Safetensors. See README.md.\n")
        if error.name != "skimage":
            raise
        parser.exit(1, "HOG requires scikit-image. Install it with python -m pip install -r requirements.txt\n")
    except (OSError, BadZipFile, ValueError) as error:
        parser.exit(1, f"{args.experiment} failed: {error}\n")

    for label, value in metrics["recall"].items():
        print(f"{label}: {value:.2%} ({metrics['hit_counts'][label]}/{metrics['query_count']})")
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

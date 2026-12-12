"""Persist frozen-model descriptors in validated caches per source sequence."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np

from .image_archive import Frame, read_image


def inference_device(torch, requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable in this PyTorch installation")
    return requested


class SequenceFeatureCache:
    name: str
    config: dict
    checkpoint_sha256: str
    load_model: Callable[[], None]

    def __init__(self, cache_dir: Path, device: str, batch_size: int):
        if batch_size < 1:
            raise ValueError(f"{self.name} batch size must be positive")
        self.cache_dir = cache_dir
        self.requested_device = device
        self.batch_size = batch_size
        self.model = None

    def encode_batch(self, batch):
        return self.model(batch)

    def get(
        self, archive: ZipFile, frames: list[Frame], archive_md5: str, sequence: str, *, cache_only: bool = False
    ) -> tuple[np.ndarray, dict]:
        path = self.cache_dir / archive_md5 / f"{sequence.lower().replace(' ', '_')}.npz"
        frame_ids = np.array([frame.number for frame in frames], dtype=np.int64)
        expected = {"archive_md5": archive_md5, "sequence": sequence, "configuration": self.config}
        shape = (len(frames), self.config["dimension"])
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as stored:
                    metadata = json.loads(stored["metadata"].item())
                    vectors = stored["descriptors"]
                    if (
                        all(metadata[key] == value for key, value in expected.items())
                        and metadata["checkpoint_sha256"] == self.checkpoint_sha256
                        and np.array_equal(stored["frame_ids"], frame_ids)
                        and vectors.shape == shape
                        and vectors.dtype == np.float32
                        and np.isfinite(vectors).all()
                    ):
                        print(f"{self.name} cache hit: {sequence} ({len(frames)} frames)", flush=True)
                        return vectors, metadata
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, AttributeError, BadZipFile):
                pass
            if not cache_only:
                print(f"Refreshing invalid {self.name} cache: {path}", file=sys.stderr, flush=True)

        if cache_only:
            raise FileNotFoundError(f"Missing or invalid {self.name} feature cache: {path}")

        if self.model is None:
            self.load_model()
        print(f"Extracting {self.name} features: {sequence} ({len(frames)} frames, {self.device})", flush=True)
        vectors = np.empty(shape, dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(frames), self.batch_size):
                stop = start + self.batch_size
                batch = self.torch.stack([self.transform(read_image(archive, frame)) for frame in frames[start:stop]])
                vectors[start:stop] = self.encode_batch(batch.to(self.device)).float().cpu().numpy()
        if not np.isfinite(vectors).all():
            raise ValueError(f"Non-finite {self.name} features for {sequence}")

        metadata = {**expected, **self.provenance}
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as temporary:
                partial = Path(temporary.name)
                np.savez(temporary, frame_ids=frame_ids, descriptors=vectors, metadata=json.dumps(metadata))
            partial.replace(path)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
        print(f"Saved {self.name} cache: {path}", flush=True)
        return vectors, metadata

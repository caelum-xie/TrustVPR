"""Read validated feature tables for experiments over frozen encoders."""

from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np

from .image_archive import Frame, verify_archive


@dataclass(frozen=True)
class Sequence:
    frames: list[Frame]
    vectors: np.ndarray

    def select(self, bounds: slice) -> "Sequence":
        return Sequence(self.frames[bounds], self.vectors[bounds])


def load_sequences(dataset, experiments, pair_labels, encoder):
    result, provenance = {}, {}
    checksum = verify_archive(dataset.DEFAULT_ARCHIVE, dataset.ORIGINAL_ARCHIVE_MD5)
    with ZipFile(dataset.DEFAULT_ARCHIVE) as archive:
        for experiment in experiments:
            reference, queries = dataset.read_sequences(archive, experiment)
            for label, frames in zip(pair_labels[experiment], (reference, queries), strict=True):
                if label not in result:
                    vectors, metadata = encoder.get(archive, frames, checksum, label, cache_only=True)
                    result[label] = Sequence(frames, vectors)
                    provenance[label] = metadata
    return result, provenance

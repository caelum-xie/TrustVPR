"""Exact cosine retrieval for equally sized, nonempty descriptor matrices."""

import numpy as np


def l2_normalize(descriptors: np.ndarray) -> np.ndarray:
    descriptors = np.asarray(descriptors, dtype=np.float32)
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    return np.divide(descriptors, norms, out=np.zeros_like(descriptors), where=norms > 0)


def cosine_scores(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return l2_normalize(query) @ l2_normalize(reference).T


def top_k_scores(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    # Preserve reference order when scores tie.
    indices = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return indices, np.take_along_axis(scores, indices, axis=1)


def top_k_cosine(
    query: np.ndarray, reference: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    return top_k_scores(cosine_scores(query, reference), k)

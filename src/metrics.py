import numpy as np
from typing import Tuple
from scipy.stats import bootstrap

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cosine similarity matrix using normalized dot product (faster than cdist)."""
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    return A_norm @ B_norm.T  # (n, m)

def retrieval_topk_acc(sim_mat: np.ndarray, k: int = 1, attacked_count: int = None) -> Tuple[float, np.ndarray]:
    """
    sim_mat: (N, N+D) where the first N columns correspond to attacked versions of the N queries (aligned).
    Returns (mean accuracy, vector of 0/1 per query).
    """
    N, M = sim_mat.shape
    if attacked_count is None:
        attacked_count = N
    # Top-k indices per row (unsorted, but good for membership)
    topk = np.argpartition(-sim_mat, kth=min(k-1, M-1), axis=1)[:, :k]
    correct = []
    for i in range(N):
        # ground truth attacked counterpart is column i (within the first N)
        in_topk = i in topk[i, :k]
        correct.append(1 if in_topk else 0)
    correct = np.array(correct, dtype=np.int32)
    return float(correct.mean()), correct

def bootstrap_ci(vector: np.ndarray, n_resamples: int = 1000, confidence_level: float = 0.95,
                 seed: int = 42, stat_fn=np.mean) -> Tuple[float, float, float]:
    """
    Bootstrap CI for a 1D vector (not vectorized statistic).
    Returns (stat, low, high).
    """
    rng = np.random.default_rng(seed)
    res = bootstrap(
        (vector,),
        stat_fn,
        vectorized=False,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        random_state=rng,
        method="basic",
    )
    return float(stat_fn(vector)), float(res.confidence_interval.low), float(res.confidence_interval.high)

def cosine(u: np.ndarray, v: np.ndarray) -> float:
    return float( (u @ v) / (np.linalg.norm(u)*np.linalg.norm(v) + 1e-12) )

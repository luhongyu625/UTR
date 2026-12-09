"""Metrics for evaluating belief distributions and superposition recovery."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ------------------------------------------------------------------
# Normalisation
# ------------------------------------------------------------------


def normalize_vec(x: np.ndarray) -> np.ndarray:
    """Normalise a 1-D vector to a valid probability distribution."""
    y = np.real(x).astype(np.float64, copy=True)
    y[~np.isfinite(y)] = 0.0
    y[y < 0.0] = 0.0
    total = float(np.sum(y))
    if total <= EPS:
        return np.ones_like(y) / y.size
    return y / total


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise normalisation to probability distributions."""
    y = np.real(x).astype(np.float64, copy=True)
    y[~np.isfinite(y)] = 0.0
    y[y < 0.0] = 0.0
    s = y.sum(axis=1, keepdims=True)
    bad = s[:, 0] <= EPS
    s[bad, 0] = 1.0
    y = y / s
    if np.any(bad):
        y[bad] = 1.0 / y.shape[1]
    return y


def project_simplex_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise exact Euclidean projection onto the probability simplex.

    Vectorised algorithm of Duchi et al. (2008). This is the decoder stated
    in the paper (Eq. 4); unlike clip+normalise it is non-expansive, so the
    Theorem A.4 error bound applies.
    """
    V = np.asarray(np.real(x), dtype=np.float64)
    V[~np.isfinite(V)] = 0.0
    N, K = V.shape
    U = np.sort(V, axis=1)[:, ::-1]
    CSSV = np.cumsum(U, axis=1) - 1.0
    idx = np.arange(1, K + 1)
    active = U - CSSV / idx > 0
    rho = active.sum(axis=1)
    safe = np.maximum(rho, 1)
    theta = CSSV[np.arange(N), safe - 1] / safe
    X = np.maximum(V - theta[:, None], 0.0)
    bad = rho == 0
    if np.any(bad):
        X[bad] = 1.0 / K
    rowsum = X.sum(axis=1, keepdims=True)
    X = X / np.maximum(rowsum, 1e-12)
    return X


# ------------------------------------------------------------------
# Distributional distances
# ------------------------------------------------------------------


def compute_tv(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Total Variation distance: 0.5 * Σ|p_i - q_i|."""
    p_safe = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q_safe = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    p_norm = p_safe / p_safe.sum(axis=axis, keepdims=True)
    q_norm = q_safe / q_safe.sum(axis=axis, keepdims=True)
    return 0.5 * np.sum(np.abs(p_norm - q_norm), axis=axis)


def compute_kl(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Kullback-Leibler divergence D_KL(p || q)."""
    p_safe = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0)
    q_safe = np.clip(np.asarray(q, dtype=np.float64), EPS, 1.0)
    p_norm = p_safe / p_safe.sum(axis=axis, keepdims=True)
    q_norm = q_safe / q_safe.sum(axis=axis, keepdims=True)
    return np.sum(p_norm * np.log(p_norm / q_norm), axis=axis)


def compute_cosine(p: np.ndarray, q: np.ndarray, axis: int = -1) -> np.ndarray:
    """Cosine similarity between two vectors."""
    p_safe = np.asarray(p, dtype=np.float64)
    q_safe = np.asarray(q, dtype=np.float64)
    dot = np.sum(p_safe * q_safe, axis=axis)
    norm_p = np.linalg.norm(p_safe, axis=axis)
    norm_q = np.linalg.norm(q_safe, axis=axis)
    return dot / (norm_p * norm_q + EPS)


def compute_clone_top1_agreement(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Fraction of rows where argmax clone matches."""
    return (np.argmax(p, axis=-1) == np.argmax(q, axis=-1)).astype(float)


# ------------------------------------------------------------------
# SNR
# ------------------------------------------------------------------


def compute_snr(signal_power: float, noise_power: float) -> float:
    """SNR in decibels."""
    if noise_power <= EPS:
        return float("inf")
    return float(10.0 * np.log10(max(signal_power / noise_power, EPS)))


def compute_recovery_metrics(
    true_beliefs: np.ndarray, recovered_beliefs: np.ndarray
) -> dict:
    """Batch evaluation of all recovery metrics.

    Parameters
    ----------
    true_beliefs : (N, K) float
    recovered_beliefs : (N, K) float

    Returns
    -------
    dict with keys: tv, kl, cosine, clone_top1_agreement
    """
    return {
        "tv": float(np.mean(compute_tv(true_beliefs, recovered_beliefs))),
        "kl": float(np.mean(compute_kl(true_beliefs, recovered_beliefs))),
        "cosine": float(
            np.mean(compute_cosine(true_beliefs, recovered_beliefs))
        ),
        "clone_top1_agreement": float(
            np.mean(compute_clone_top1_agreement(true_beliefs, recovered_beliefs))
        ),
    }

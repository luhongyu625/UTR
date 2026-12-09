r"""Compression baselines for CSCG belief vectors.

Each compressor takes CSCG belief trajectories and learns a mapping from the
full O×K-dimensional belief space to a D-dimensional compressed space.

Compressors implemented
-----------------------
- :class:`PCACompressor` — PCA on the belief trajectory matrix B[T, O×K]
- :class:`SVDCompressor` — SVD on the CSCG transition tensor, using top-D
  left singular vectors as the compression basis
- :class:`GaussianProjection` — content-independent random Gaussian matrix
- :class:`SparseRandomProjection` — sparse random projection (Li et al.)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from baselines.base import BaseBaseline, BaselineResult
from utr_core.metrics import compute_recovery_metrics, normalize_vec


# ======================================================================
# PCA Compressor
# ======================================================================


class PCACompressor(BaseBaseline):
    """PCA compression on belief trajectory matrix.

    Learns the top-D principal components of CSCG belief trajectories,
    then uses these as a linear compression basis.
    """

    name = "PCA"

    def __init__(self, D: int = 64, seed: int = 0):
        super().__init__(D, seed)
        self.components_: Optional[np.ndarray] = None  # (D, N_full)
        self.mean_: Optional[np.ndarray] = None

    def fit(self, env, trajectories) -> None:
        # Collect all belief vectors into one big matrix
        # For PCA we need the full O×K belief space — we'll fit on
        # the explicit CSCG filter output (passed in by caller)
        # This is a "cheat" baseline — it has access to ground-truth beliefs.
        pass  # fit called externally with belief matrix

    def fit_on_beliefs(self, B: np.ndarray) -> None:
        """Fit PCA on belief trajectory matrix B of shape (N*T, N_full)."""
        self.mean_ = B.mean(axis=0, keepdims=True)
        B_centered = B - self.mean_
        # SVD on centered data
        U, S, Vt = np.linalg.svd(B_centered, full_matrices=False)
        self.components_ = Vt[: self.D]  # (D, N_full)

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("PCA not fitted. Call fit_on_beliefs first.")
        b_flat = np.asarray(belief, dtype=np.float64).ravel()
        if self.mean_ is not None:
            b_flat = b_flat - self.mean_.ravel()
        return b_flat @ self.components_.T  # (D,)

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.components_ is None:
            raise RuntimeError("PCA not fitted.")
        b_flat = h @ self.components_  # (N_full,)
        if self.mean_ is not None:
            b_flat = b_flat + self.mean_.ravel()
        # Reshape to (O, K) then extract the row for this observation
        # (We assume the caller knows the shape)
        return normalize_vec(np.maximum(b_flat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        # PCA doesn't have a transfer model — just return h unchanged
        # (relying on the transition being handled externally, like UTR)
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)


# ======================================================================
# SVD Compressor (spectral embedding of transition matrix)
# ======================================================================


class SVDCompressor(BaseBaseline):
    """SVD-based compression using the CSCG transition tensor.

    Flattens the transition tensor T[action, obs, clone, obs', clone'] and
    uses the top-D left singular vectors as a state embedding basis.
    """

    name = "SVD"

    def __init__(self, D: int = 64, seed: int = 0):
        super().__init__(D, seed)
        self.basis_: Optional[np.ndarray] = None  # (N_full, D)
        self.n_full_: int = 0

    def fit(self, env, trajectories) -> None:
        pass  # use fit_on_transition instead

    def fit_on_transition(self, T: np.ndarray) -> None:
        """Fit SVD on the average (over actions) transition matrix.

        Parameters
        ----------
        T : (A, O, K, O, K) float — CSCG transition tensor
        """
        A, O, K = T.shape[0], T.shape[1], T.shape[2]
        self.n_full_ = O * K
        # Average over actions, then flatten to (O*K, O*K)
        T_avg = T.mean(axis=0)  # (O, K, O, K)
        T_flat = T_avg.reshape(self.n_full_, self.n_full_)  # (O*K, O*K)
        U, S, Vt = np.linalg.svd(T_flat, full_matrices=False)
        self.basis_ = U[:, : self.D]  # (N_full, D)

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.basis_ is None:
            raise RuntimeError("SVD not fitted.")
        b_flat = np.asarray(belief, dtype=np.float64).ravel()
        return b_flat @ self.basis_  # (D,)

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.basis_ is None:
            raise RuntimeError("SVD not fitted.")
        b_flat = h @ self.basis_.T
        return normalize_vec(np.maximum(b_flat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)


# ======================================================================
# Gaussian Random Projection
# ======================================================================


class GaussianProjection(BaseBaseline):
    """Content-independent Gaussian random projection.

    h = G @ b  where G ~ N(0, 1/D) is a fixed random matrix.

    This is the key control for evaluating whether RFF's kernel-induced
    features provide value beyond generic random projection.
    """

    name = "Gaussian"

    def __init__(self, D: int = 64, seed: int = 0, n_full: int = 64):
        super().__init__(D, seed)
        self.n_full = n_full
        self.G_: Optional[np.ndarray] = None  # (D, N_full)

    def fit(self, env, trajectories) -> None:
        # Gaussian projection is data-independent
        self.G_ = self._rng.normal(0.0, 1.0 / np.sqrt(self.D),
                                   size=(self.D, self.n_full))

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.G_ is None:
            raise RuntimeError("Gaussian not fitted. Call fit first.")
        b_flat = np.asarray(belief, dtype=np.float64).ravel()
        return self.G_ @ b_flat  # (D,)

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.G_ is None:
            raise RuntimeError("Gaussian not fitted.")
        # Pseudo-inverse: G^T @ h (up to scale)
        b_flat = self.G_.T @ h
        return normalize_vec(np.maximum(b_flat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)


# ======================================================================
# Sparse Random Projection
# ======================================================================


class SparseRandomProjection(BaseBaseline):
    """Sparse random projection (Li et al., 2006).

    Each entry of the projection matrix is::

        +sqrt(s/D)  with prob 1/(2s)
        0           with prob 1 - 1/s
        -sqrt(s/D)  with prob 1/(2s)

    where s = sqrt(N_full) gives the Achlioptas sparse variant.
    """

    name = "SparseRP"

    def __init__(self, D: int = 64, seed: int = 0, n_full: int = 64):
        super().__init__(D, seed)
        self.n_full = n_full
        self.S_: Optional[np.ndarray] = None  # (D, N_full)

    def fit(self, env, trajectories) -> None:
        s = max(int(np.sqrt(self.n_full)), 1)
        # Generate sparse matrix
        self.S_ = np.zeros((self.D, self.n_full), dtype=np.float64)
        for i in range(self.D):
            for j in range(self.n_full):
                r = self._rng.random()
                if r < 1.0 / (2 * s):
                    self.S_[i, j] = np.sqrt(s / self.D)
                elif r < 1.0 / s:
                    self.S_[i, j] = -np.sqrt(s / self.D)
                # else stays 0

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.S_ is None:
            raise RuntimeError("SparseRP not fitted.")
        b_flat = np.asarray(belief, dtype=np.float64).ravel()
        return self.S_ @ b_flat

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if self.S_ is None:
            raise RuntimeError("SparseRP not fitted.")
        b_flat = self.S_.T @ h
        return normalize_vec(np.maximum(b_flat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)


# ======================================================================
# Observation-conditioned variants (fair comparison with UTR's RFF)
# ======================================================================


class ObsConditionedPCA(BaseBaseline):
    """PCA per observation — uses separate PCA basis for each symbol.

    Unlike the global PCACompressor, this variant learns D_obs-dim PCA
    bases for each observation symbol separately, matching UTR's use
    of observation-specific RFF codebooks.
    """

    name = "PCA-obs"

    def __init__(self, D: int = 64, seed: int = 0, n_obs: int = 8, K: int = 8):
        super().__init__(D, seed)
        self.n_obs = n_obs
        self.K = K
        self.components_: List[Optional[np.ndarray]] = []  # list of (D, K) per obs
        self.means_: List[Optional[np.ndarray]] = []

    def fit_on_beliefs(self, B_traj: np.ndarray, obs_traj: np.ndarray) -> None:
        """Fit per-observation PCA on belief sub-trajectories.

        Parameters
        ----------
        B_traj : (N, T, K) float — beliefs over clones (per-obs only)
        obs_traj : (N, T) int — which observation each step
        """
        self.components_ = []
        self.means_ = []
        for o in range(self.n_obs):
            # Collect all belief vectors for this observation
            mask = obs_traj == o
            if not np.any(mask):
                self.components_.append(np.eye(self.K)[: self.D])
                self.means_.append(np.zeros(self.K))
                continue
            B_o = B_traj[mask]  # (n_o, K)
            self.means_.append(B_o.mean(axis=0))
            B_centered = B_o - self.means_[-1]
            U, S, Vt = np.linalg.svd(B_centered, full_matrices=False)
            # Take min(D, K) components
            n_comp = min(self.D, self.K)
            comp = Vt[:n_comp]
            if n_comp < self.D:
                pad = np.zeros((self.D - n_comp, self.K))
                comp = np.vstack([comp, pad])
            self.components_.append(comp)

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if not self.components_:
            raise RuntimeError("PCA-obs not fitted.")
        b = np.asarray(belief, dtype=np.float64).ravel()[: self.K]
        b_centered = b - self.means_[int(observation)]
        return b_centered @ self.components_[int(observation)].T  # (D,)

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if not self.components_:
            raise RuntimeError("PCA-obs not fitted.")
        b_hat = h @ self.components_[int(observation)]  # (K,)
        b_hat = b_hat + self.means_[int(observation)]
        return normalize_vec(np.maximum(b_hat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)

    def fit(self, env, trajectories) -> None:
        pass  # use fit_on_beliefs instead


class ObsConditionedGaussian(BaseBaseline):
    """Per-observation Gaussian projection — fair control for RFF.

    Uses a separate random matrix G_o for each observation symbol,
    matching UTR's observation-specific codebook structure.
    """

    name = "Gaussian-obs"

    def __init__(self, D: int = 64, seed: int = 0, n_obs: int = 8, K: int = 8):
        super().__init__(D, seed)
        self.n_obs = n_obs
        self.K = K
        self.G_: List[Optional[np.ndarray]] = []  # list of (D, K) per obs

    def fit(self, env, trajectories) -> None:
        self.G_ = []
        for o in range(self.n_obs):
            G_o = self._rng.normal(
                0.0, 1.0 / np.sqrt(self.D), size=(self.D, self.K)
            )
            self.G_.append(G_o)

    def encode(self, belief: np.ndarray, observation: int = 0) -> np.ndarray:
        if not self.G_:
            raise RuntimeError("Gaussian-obs not fitted.")
        b = np.asarray(belief, dtype=np.float64).ravel()[: self.K]
        return self.G_[int(observation)] @ b  # (D,)

    def decode(self, h: np.ndarray, observation: int = 0) -> np.ndarray:
        if not self.G_:
            raise RuntimeError("Gaussian-obs not fitted.")
        # Pseudo-inverse via transpose
        b_hat = self.G_[int(observation)].T @ h  # (K,)
        return normalize_vec(np.maximum(b_hat, 0.0))

    def transfer(self, h: np.ndarray, action: int) -> np.ndarray:
        return h

    def evaluate(self, test_trajectories, env=None) -> BaselineResult:
        return BaselineResult(method=self.name, env_name="?", D=self.D)


# ======================================================================
# Unified compression benchmark
# ======================================================================


def benchmark_compressors(
    B_traj: np.ndarray,
    obs_traj: np.ndarray,
    D_values: List[int],
    T_tensor: Optional[np.ndarray] = None,
    seeds: List[int] = None,
) -> List[Dict]:
    """Run all compressors on a belief trajectory and return metrics.

    Parameters
    ----------
    B_traj : (N, T, N_full) float
        CSCG belief trajectories (ground truth).
    obs_traj : (N, T) int
        Observation ids at each step.
    D_values : list of int
        Compression dimensions to sweep.
    T_tensor : (A, O, K, O, K) float, optional
        CSCG transition tensor (for SVD compressor).
    seeds : list of int
        Random seeds (Gaussian/SparseRP are seed-dependent).

    Returns
    -------
    rows : list of dict
        One row per (method, D, seed).
    """
    if seeds is None:
        seeds = [0, 1, 2]

    N, T_len, N_full = B_traj.shape
    # Flatten for PCA
    B_flat = B_traj.reshape(-1, N_full)  # (N*T, N_full)

    rows = []
    for D in D_values:
        # --- PCA ---
        pca = PCACompressor(D=D)
        pca.fit_on_beliefs(B_flat)
        pca_errors = _eval_compressor(pca, B_traj, obs_traj)
        rows.append({"method": "PCA", "D": D, "seed": 0, **pca_errors})

        # --- SVD ---
        if T_tensor is not None:
            svd = SVDCompressor(D=D)
            svd.fit_on_transition(T_tensor)
            svd_errors = _eval_compressor(svd, B_traj, obs_traj)
            rows.append({"method": "SVD", "D": D, "seed": 0, **svd_errors})

        # --- Gaussian (multiple seeds) ---
        for seed in seeds:
            gp = GaussianProjection(D=D, seed=seed, n_full=N_full)
            gp.fit(None, None)
            gp_errors = _eval_compressor(gp, B_traj, obs_traj)
            rows.append({"method": "Gaussian", "D": D, "seed": seed,
                         **gp_errors})

        # --- Sparse RP (multiple seeds) ---
        for seed in seeds:
            srp = SparseRandomProjection(D=D, seed=seed, n_full=N_full)
            srp.fit(None, None)
            srp_errors = _eval_compressor(srp, B_traj, obs_traj)
            rows.append({"method": "SparseRP", "D": D, "seed": seed,
                         **srp_errors})

    return rows


def _eval_compressor(
    comp: BaseBaseline,
    B_traj: np.ndarray,
    obs_traj: np.ndarray,
) -> Dict[str, float]:
    """Evaluate one compressor on belief trajectories."""
    N, T, N_full = B_traj.shape
    all_true = []
    all_recovered = []
    for i in range(N):
        for t in range(T):
            b_true = B_traj[i, t]
            h = comp.encode(b_true, obs_traj[i, t])
            b_hat = comp.decode(h, obs_traj[i, t])
            all_true.append(b_true.ravel())
            all_recovered.append(b_hat.ravel())
    true_arr = np.array(all_true)
    rec_arr = np.array(all_recovered)
    return compute_recovery_metrics(true_arr, rec_arr)

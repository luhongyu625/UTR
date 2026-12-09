"""Random Fourier Feature (RFF) codebooks for superposition coding.

Provides :class:`RFFCodebook` which encapsulates the RFF encoding and decoding
operations used throughout UTR.

Theory (Theorem 1):
    Clone beliefs b_k are compressed into a D-dimensional complex superposition

        h = Σ_k b_k · φ(e_k)     where φ: ℝ^L → ℂ^D is the RFF map.

    Decoding via inner-product (or Gram-ridge) recovers b̂_k ≈ b_k with
    signal-to-noise ratio bounded by D / N_eff.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from utr_core.metrics import normalize_rows, project_simplex_rows


class RFFCodebook:
    """A fixed RFF codebook for one CSCG model instance.

    Parameters
    ----------
    n_obs : int
        Number of observation symbols.
    n_clones : int
        Number of clones per observation.
    D : int
        RFF output dimension (complex).
    latent_dim : int
        Dimensionality of the clone embedding space.
    lengthscale : float
        RBF kernel lengthscale (1/σ). Larger → more correlated codes.
    embedding_scale : float
        Std of the Gaussian embedding vectors.
    ridge_lambda : float
        Tikhonov regularisation for Gram-ridge decoding.
    seed : int or None
        RNG seed for reproducible codebooks.
    """

    def __init__(
        self,
        n_obs: int,
        n_clones: int,
        D: int,
        latent_dim: int = 8,
        lengthscale: float = 1.0,
        embedding_scale: float = 3.0,
        ridge_lambda: float = 1e-3,
        seed: Optional[int] = None,
    ):
        self.n_obs = n_obs
        self.n_clones = n_clones
        self.D = D
        self.latent_dim = latent_dim
        self.lengthscale = lengthscale
        self.embedding_scale = embedding_scale
        self.ridge_lambda = ridge_lambda

        rng = np.random.default_rng(seed)
        self._init_codebook(rng)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _init_codebook(self, rng: np.random.Generator) -> None:
        """Build phi, Gram matrices, and ridge operators."""
        O, K, D, L = self.n_obs, self.n_clones, self.D, self.latent_dim
        # clone embeddings
        embeddings = rng.normal(0.0, self.embedding_scale, size=(O, K, L))
        # RFF frequencies
        omega = rng.normal(0.0, 1.0 / self.lengthscale, size=(D, L))
        phase = np.einsum("okm,dm->okd", embeddings, omega)
        self.phi = np.exp(1j * phase) / math.sqrt(D)  # (O, K, D)

        # Gram matrix G_o[k,l] = φ(o,k)^H · φ(o,l)
        self.grams = np.einsum("okd,old->okl", np.conjugate(self.phi), self.phi)

        # Ridge operators: (G_o + λI)^-1
        self.ridge_ops = np.zeros_like(self.grams)
        eye = np.eye(K, dtype=self.grams.dtype)
        for o in range(O):
            lhs = self.grams[o] + self.ridge_lambda * eye
            try:
                self.ridge_ops[o] = np.linalg.inv(lhs)
            except np.linalg.LinAlgError:
                self.ridge_ops[o] = np.linalg.pinv(lhs)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, obs_ids: np.ndarray, beliefs: np.ndarray) -> np.ndarray:
        """Encode belief vectors into superposition.

        Parameters
        ----------
        obs_ids : (N,) int
            Observation id for each batch element.
        beliefs : (N, K) float
            Clone belief vector for each element.

        Returns
        -------
        h : (N, D) complex128
        """
        N = obs_ids.shape[0]
        D = self.D
        H = np.zeros((N, D), dtype=np.complex128)
        for o in np.unique(obs_ids):
            idx = np.where(obs_ids == o)[0]
            H[idx] = beliefs[idx] @ self.phi[int(o)]
        return H

    def decode(
        self,
        obs_ids: np.ndarray,
        h: np.ndarray,
        method: str = "gram_ridge",
        final: str = "proj",
    ) -> np.ndarray:
        """Decode superposition vectors back to belief distributions.

        Parameters
        ----------
        obs_ids : (N,) int
        h : (N, D) complex128
        method : {"inner_product", "gram_ridge"}
        final : {"proj", "norm"} — final mapping to the simplex:
            "proj" = exact Euclidean simplex projection (paper Eq. 4, default),
            "norm" = clipping + row normalisation (legacy code decoder).

        Returns
        -------
        Bhat : (N, K) float — belief estimates on the simplex
        """
        N = obs_ids.shape[0]
        K = self.n_clones
        Bhat = np.zeros((N, K), dtype=np.float64)
        for o in np.unique(obs_ids):
            idx = np.where(obs_ids == o)[0]
            scores = h[idx] @ np.conjugate(self.phi[int(o)]).T  # (n, K)
            if method == "inner_product":
                raw = scores
            elif method == "gram_ridge":
                raw = scores @ self.ridge_ops[int(o)].T
            else:
                raise ValueError(f"Unknown decode method: {method}")
            if final == "norm":
                Bhat[idx] = normalize_rows(raw)
            elif final == "proj":
                Bhat[idx] = project_simplex_rows(raw)
            else:
                raise ValueError(f"Unknown final step: {final}")
        return Bhat

    def get_offdiag_stats(self) -> Tuple[float, float]:
        """Return (mean_abs_offdiag, max_abs_offdiag) of the Gram matrices."""
        O, K = self.n_obs, self.n_clones
        offdiag = np.abs(self.grams - np.eye(K)[None, :, :])
        mean_val = float(
            offdiag.sum() / max(O * K * (K - 1), 1)
        )
        tri = np.triu_indices(K, k=1)
        max_val = (
            float(offdiag[:, tri[0], tri[1]].max()) if K > 1 else 0.0
        )
        return mean_val, max_val


# ------------------------------------------------------------------
# Standalone functions (compatible with existing experiment scripts)
# ------------------------------------------------------------------


def make_rff_codes(
    rng: np.random.Generator,
    O: int,
    K: int,
    D: int,
    latent_dim: int,
    lengthscale: float,
    embedding_scale: float,
    ridge_lambda: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legacy wrapper — returns (phi, grams, ridge_ops) arrays."""
    cb = RFFCodebook(
        O, K, D, latent_dim, lengthscale, embedding_scale, ridge_lambda,
        seed=None,  # caller provides rng — we re-implement inline for compat
    )
    # Rebuild using caller's rng
    embeddings = rng.normal(0.0, embedding_scale, size=(O, K, latent_dim))
    omega = rng.normal(0.0, 1.0 / lengthscale, size=(D, latent_dim))
    phase = np.einsum("okm,dm->okd", embeddings, omega)
    phi = np.exp(1j * phase) / math.sqrt(D)
    grams = np.einsum("okd,old->okl", np.conjugate(phi), phi)
    ridge_ops = np.zeros_like(grams)
    eye = np.eye(K, dtype=grams.dtype)
    for o in range(O):
        lhs = grams[o] + ridge_lambda * eye
        try:
            ridge_ops[o] = np.linalg.inv(lhs)
        except np.linalg.LinAlgError:
            ridge_ops[o] = np.linalg.pinv(lhs)
    return phi, grams, ridge_ops


def encode_by_obs(
    phi: np.ndarray, obs_t: np.ndarray, B_t: np.ndarray
) -> np.ndarray:
    """Encode beliefs → superposition (standalone version)."""
    N = obs_t.shape[0]
    D = phi.shape[2]
    H = np.zeros((N, D), dtype=np.complex128)
    for o in np.unique(obs_t):
        idx = np.where(obs_t == o)[0]
        H[idx] = B_t[idx] @ phi[int(o)]
    return H


def decode_by_obs(
    phi: np.ndarray,
    ridge_ops: np.ndarray,
    obs_t: np.ndarray,
    H: np.ndarray,
    decoder: str,
    final: str = "proj",
) -> np.ndarray:
    """Decode superposition → beliefs (standalone version).

    ``final="proj"`` uses exact Euclidean simplex projection (Eq. 4, default);
    ``final="norm"`` uses clipping + row normalisation (legacy).
    """
    N = obs_t.shape[0]
    K = phi.shape[1]
    Bhat = np.zeros((N, K), dtype=np.float64)
    for o in np.unique(obs_t):
        idx = np.where(obs_t == o)[0]
        scores = H[idx] @ np.conjugate(phi[int(o)]).T
        if decoder == "inner_product":
            raw = scores
        elif decoder == "gram_ridge":
            raw = scores @ ridge_ops[int(o)].T
        else:
            raise ValueError(decoder)
        if final == "norm":
            Bhat[idx] = normalize_rows(raw)
        elif final == "proj":
            Bhat[idx] = project_simplex_rows(raw)
        else:
            raise ValueError(f"Unknown final step: {final}")
    return Bhat

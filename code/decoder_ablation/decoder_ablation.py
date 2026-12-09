#!/usr/bin/env python3
"""
Decoder Ablation: Euclidean Projection and Simplex-Constrained Decoding.

Compares three decoders on held-out CSCG posteriors using oracle re-encoding
to isolate decoder effects from propagation error:

  1. CR-Raw  — pre-projection complex Gram ridge readout
  2. CR-Proj — exact Euclidean projection onto the probability simplex
  3. SC-Ridge — simplex-constrained ridge QP

Follows the specification in decoder_ablation_guide.md.
"""

from __future__ import annotations

import sys
import os
import json
import time
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
try:
    from scipy.optimize import minimize
except ImportError:
    raise ImportError("scipy is required: pip install scipy")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pandas as pd
except ImportError:
    raise ImportError("pandas is required: pip install pandas")

# ---------------------------------------------------------------------------
# Project path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(r".")
sys.path.insert(0, str(PROJECT_ROOT))

from utr_core.cscg import train_cscg_model
from utr_core.environment import (
    make_wall_aliased_maze,
    make_open_aliased_grid,
    generate_dataset,
)
from utr_core.rff import RFFCodebook

# Suppress SLSQP warnings (they are noisy but usually benign)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ===========================================================================
# Configuration
# ===========================================================================

OUTPUT_DIR = Path(r".\docs\decoder_ablation_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RFF_PARAMS = dict(
    D=8,
    latent_dim=8,
    lengthscale=1.0,
    embedding_scale=3.0,
    ridge_lambda=0.01,
)

NOISE_LEVELS = [0.0, 0.2, 0.5]
NOISE_LABELS = {0.0: "Clean", 0.2: "High", 0.5: "Severe"}

N_TRAJ = 120
TRAJ_LENGTH = 40
SEED = 42

ENV_CONFIGS = [
    ("wall_maze", lambda: make_wall_aliased_maze(seed=2)),
    ("open_grid", lambda: make_open_aliased_grid(seed=0)),
]

PROB_BIN_EDGES = [0.0, 1e-8, 0.01, 0.05, 0.2, 1.0]
PROB_BIN_LABELS = [
    r"$[0, 10^{-8}]$",
    r"$(10^{-8}, 0.01]$",
    r"$(0.01, 0.05]$",
    r"$(0.05, 0.2]$",
    r"$(0.2, 1.0]$",
]

DECODER_COLORS = {
    "CR-Raw": "#e74c3c",
    "CR-Proj": "#2ecc71",
    "SC-Ridge": "#3498db",
}
DECODER_MARKERS = {
    "CR-Raw": "s",
    "CR-Proj": "o",
    "SC-Ridge": "D",
}


# ===========================================================================
# 1. Exact Euclidean projection onto the probability simplex
# ===========================================================================


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {x >= 0, sum(x) = 1}.

    Uses the sorting algorithm from Duchi et al. (2008). The projection
    finds the unique point on the probability simplex closest to ``v`` in
    Euclidean distance, which is critical for ensuring the CR-Proj decoder
    outputs valid probability distributions.

    Args:
        v: Input vector of shape ``(K,)``.

    Returns:
        Projected vector of the same shape, satisfying ``x >= 0`` and
        ``sum(x) = 1``.
    """
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n == 0:
        return v
    # Sort in descending order to find the active set
    u = np.sort(v)[::-1]
    # Cumulative sum minus 1 determines the threshold theta
    cssv = np.cumsum(u) - 1.0
    idx = np.arange(1, n + 1)
    # Active set: indices where u_j > (cssv_j / j)
    active = u - cssv / idx > 0
    if not np.any(active):
        # Degenerate case: project to uniform distribution
        return np.ones(n) / n
    # rho is the largest index in the active set
    rho = np.flatnonzero(active)[-1]
    # Threshold theta shifts all entries below it to zero
    theta = cssv[rho] / (rho + 1)
    # Apply soft-thresholding: x = max(v - theta, 0)
    x = np.maximum(v - theta, 0.0)
    s = x.sum()
    if s > 0:
        x /= s
    else:
        x = np.ones(n) / n
    return x


# ===========================================================================
# 2. Three decoders
# ===========================================================================


def decode_cr_raw(phi_o: np.ndarray, h: np.ndarray, ridge: float) -> np.ndarray:
    """CR-Raw: complex Gram ridge decoder, pre-projection output.

    Solves the ridge-regularized linear system ``(G + lambda*I) z = s``
    where ``G = phi_o^H phi_o^T`` is the complex Gram matrix and
    ``s = phi_o^H h`` are the observation scores. The ridge term
    ``lambda * I`` stabilizes the inversion when ``G`` is ill-conditioned.

    Parameters
    ----------
    phi_o : (K, D) complex — local RFF codebook for observation o
    h     : (D,)   complex — activity state
    ridge : float           — ridge parameter lambda

    Returns
    -------
    z : (K,) float — real-valued pre-projection readout
    """
    K = phi_o.shape[0]
    G = phi_o.conj() @ phi_o.T  # (K, K) Gram = B^H B
    s = phi_o.conj() @ h  # (K,)   scores = B^H h
    # Solve (G + lambda*I) z = s with ridge regularization for stability
    z = np.linalg.solve(G + ridge * np.eye(K), s)
    return np.real(z)


def decode_cr_projected(phi_o: np.ndarray, h: np.ndarray, ridge: float) -> np.ndarray:
    """CR-Proj: projected complex Gram ridge decoder.

    Runs the CR-Raw decoder and then projects the output onto the
    probability simplex. This guarantees a valid distribution but may
    introduce bias because the projection is a non-linear operation
    that does not account for the decoder's error structure.

    Args:
        phi_o: (K, D) complex — local RFF codebook for observation o.
        h: (D,) complex — activity state.
        ridge: Ridge regularization parameter lambda.

    Returns:
        (K,) float — probability simplex-projected belief estimate.
    """
    z = decode_cr_raw(phi_o, h, ridge)
    return project_simplex(z)


def decode_sc_ridge(
    phi_o: np.ndarray,
    h: np.ndarray,
    ridge: float,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """SC-Ridge: simplex-constrained ridge decoder.

    Solves:
        min_{u >= 0, 1^T u = 1}  ||h - phi_o^T u||^2 + lambda * ||u||^2

    Equivalent real QP:
        min_{u in Delta}  u^T (Re(G) + lambda I) u - 2 u^T Re(B^H h)

    Parameters
    ----------
    phi_o : (K, D) complex
    h     : (D,)   complex
    ridge : float
    x0    : (K,) float or None — initial guess

    Returns
    -------
    u : (K,) float — optimal belief estimate
    meta : dict — solver metadata
    """
    K = phi_o.shape[0]
    G = phi_o.conj() @ phi_o.T  # (K, K) complex Hermitian
    s = phi_o.conj() @ h  # (K,) complex

    # Real QP formulation: minimize u^T Q u - 2 c^T u on the simplex
    Q = np.real(G) + ridge * np.eye(K)
    c = np.real(s)

    def objective(u):
        """Quadratic objective: u^T Q u - 2 c^T u."""
        return float(u @ Q @ u - 2.0 * c @ u)

    def gradient(u):
        """Analytic gradient of the quadratic objective: 2(Qu - c)."""
        return 2.0 * (Q @ u - c)

    # Initialize from the CR-Proj solution (warm start improves convergence)
    if x0 is None:
        x0 = project_simplex(c)
    else:
        x0 = np.asarray(x0, dtype=np.float64).copy()
        x0 = project_simplex(x0)  # ensure feasibility

    # Solve the constrained QP via SLSQP with simplex constraints:
    #   bounds: u >= 0,  equality constraint: sum(u) = 1
    result = minimize(
        objective,
        x0=x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, None)] * K,
        constraints={
            "type": "eq",
            "fun": lambda u: float(np.sum(u) - 1.0),
            "jac": lambda u: np.ones_like(u),
        },
        options={"ftol": 1e-12, "maxiter": 1000, "disp": False},
    )

    # Clean up numerical artifacts: clip negatives and renormalize
    u = np.asarray(result.x, dtype=np.float64)
    u = np.maximum(u, 0.0)
    s = u.sum()
    if s > 0:
        u = u / s
    else:
        u = np.ones(K) / K

    # Collect solver diagnostics for analysis
    meta = {
        "success": bool(result.success),
        "message": str(result.message),
        "n_iter": int(result.nit),
        "objective": float(objective(u)),
        "sum_residual": float(abs(u.sum() - 1.0)),
        "min_component": float(u.min()),
        "n_active_bounds": int(np.sum(u < 1e-10)),
    }
    return u, meta


# ===========================================================================
# 3. Noise generation
# ===========================================================================


def add_relative_complex_noise(
    h: np.ndarray, rho: float, rng: np.random.Generator
) -> np.ndarray:
    """Add relative complex Gaussian noise.

    The noise magnitude is scaled relative to the signal norm, so that
    ``rho`` represents the signal-to-noise ratio (SNR) in a consistent
    way across different activity vectors::

        n = rho * ||h|| / sqrt(2D) * (eps_R + i*eps_I),  eps ~ N(0, I_D)

    Args:
        h: Complex activity vector of shape ``(D,)``.
        rho: Relative noise level (0 = clean, 0.5 = severe).
        rng: NumPy random generator for reproducibility.

    Returns:
        Noisy activity vector of the same shape as ``h``.
    """
    if rho <= 0:
        return h.copy()
    d = h.size
    # Complex Gaussian: independent real and imaginary parts
    eps = rng.normal(size=d) + 1j * rng.normal(size=d)
    # Scale so that E[||n||^2] / ||h||^2 = rho^2
    scale = rho * np.linalg.norm(h) / np.sqrt(2.0 * d)
    return h + scale * eps


# ===========================================================================
# 4. Metrics
# ===========================================================================


def compute_metrics(
    estimate: np.ndarray, target: np.ndarray, is_probability: bool
) -> dict:
    """Compute recovery metrics for a single sample.

    Compares a decoder's estimate against the ground-truth posterior,
    reporting multiple error norms and probability-specific diagnostics.

    Args:
        estimate: Decoder output, shape ``(K,)``.
        target: Ground-truth posterior, shape ``(K,)``.
        is_probability: Whether ``estimate`` is constrained to the
            probability simplex (enables TV distance computation).

    Returns:
        Dict with keys: ``l1``, ``l2``, ``linf``, ``tv`` (total variation,
        ``nan`` if not a probability), ``top1`` (argmax match), ``mass_error``
        (deviation from sum=1), ``negative_mass`` (total negative mass).
    """
    diff = estimate - target
    l1 = float(np.linalg.norm(diff, ord=1))
    l2 = float(np.linalg.norm(diff, ord=2))
    linf = float(np.linalg.norm(diff, ord=np.inf))
    top1 = float(np.argmax(estimate) == np.argmax(target))
    mass_error = float(abs(estimate.sum() - 1.0))
    negative_mass = float(np.maximum(-estimate, 0.0).sum())
    # TV distance = 0.5 * L1, only valid for probability distributions
    tv = 0.5 * l1 if is_probability else float("nan")
    return {
        "l1": l1,
        "l2": l2,
        "linf": linf,
        "tv": tv,
        "top1": top1,
        "mass_error": mass_error,
        "negative_mass": negative_mass,
    }


# ===========================================================================
# 5. Data preparation
# ===========================================================================


def extract_test_posteriors(env, model, n_traj, length, seed):
    """Extract held-out CSCG posteriors from test trajectories via Baum-Welch.

    Generates fresh test trajectories, runs the CSCG E-step to obtain
    per-timestep posterior distributions over clones, and validates that
    each posterior is a proper probability distribution.

    Args:
        env: The grid environment.
        model: Trained CSCG model.
        n_traj: Number of test trajectories to generate.
        length: Steps per trajectory.
        seed: Random seed for trajectory generation.

    Returns:
        List of dicts, each containing ``env``, ``episode``, ``time_step``,
        ``obs``, ``target`` (the K-dim posterior), and ``margin`` (gap
        between the top two posterior masses).
    """
    data = generate_dataset(env, n_traj, length, seed)

    samples = []
    for ep_idx, (obs, actions, states) in enumerate(data):
        # Run the CSCG forward-backward (E-step) to get posterior beliefs
        gamma, _, _ = model.e_step_sequence(obs, actions)
        for t in range(len(obs)):
            w = gamma[t]
            # Validate: non-negative and sums to 1
            if np.any(w < -1e-8):
                continue
            w = np.clip(w, 0.0, None)
            s = w.sum()
            if s < 1e-10:
                continue
            w = w / s

            # Margin between top-1 and top-2 clones (peakedness indicator)
            sorted_w = np.sort(w)[::-1]
            margin = float(sorted_w[0] - sorted_w[1]) if len(w) > 1 else 1.0

            samples.append(
                {
                    "env": env.name,
                    "episode": ep_idx,
                    "time_step": t,
                    "obs": int(obs[t]),
                    "target": w,
                    "margin": margin,
                }
            )
    return samples


# ===========================================================================
# 6. Cluster bootstrap
# ===========================================================================


def cluster_bootstrap_ci(
    values, clusters, n_resamples=2000, ci=0.95, rng=None
):
    """Cluster bootstrap CI for the mean of *values*, clustering by *clusters*.

    Resamples clusters (not individual observations) with replacement to
    account for within-cluster correlation, then computes the percentile
    interval of the bootstrap distribution of the mean.

    Parameters
    ----------
    values : array-like
        Per-sample values to average.
    clusters : array-like
        Cluster label for each value (e.g. environment_episode).
    n_resamples : int
        Number of bootstrap resamples.
    ci : float
        Confidence interval level (e.g. 0.95 for 95% CI).
    rng : np.random.Generator or None
        Random generator for reproducibility.

    Returns:
        Tuple ``(lo, hi)`` of lower and upper CI bounds. Returns
        ``(nan, nan)`` if there are fewer than 2 clusters.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    unique_clusters, inv = np.unique(clusters, return_inverse=True)
    n_clusters = len(unique_clusters)

    if n_clusters < 2:
        return float("nan"), float("nan")

    # Precompute cluster indices for fast lookup
    cluster_indices = [np.where(inv == i)[0] for i in range(n_clusters)]
    cluster_sizes = np.array([len(idx) for idx in cluster_indices])
    cluster_sums = np.array([values[idx].sum() for idx in cluster_indices])

    obs_mean = values.mean()

    # Bootstrap: resample clusters with replacement, recompute weighted mean
    boot_means = np.empty(n_resamples)
    for b in range(n_resamples):
        # Sample cluster indices with replacement
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        sampled_sums = cluster_sums[sampled]
        sampled_sizes = cluster_sizes[sampled]
        total_size = sampled_sizes.sum()
        if total_size > 0:
            boot_means[b] = sampled_sums.sum() / total_size
        else:
            boot_means[b] = obs_mean

    # Percentile interval from the bootstrap distribution
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(boot_means, 100 * alpha))
    hi = float(np.percentile(boot_means, 100 * (1.0 - alpha)))
    return lo, hi


def paired_bootstrap_ci(
    diffs, clusters, n_resamples=2000, ci=0.95, rng=None
):
    """Cluster bootstrap CI for the paired mean difference.

    This is identical to :func:`cluster_bootstrap_ci` applied to per-sample
    differences, used for comparing two decoders on the same test samples.

    Args:
        diffs: Per-sample differences (decoder_A - decoder_B).
        clusters: Cluster label for each difference.
        n_resamples: Number of bootstrap resamples.
        ci: Confidence interval level.
        rng: Random generator for reproducibility.

    Returns:
        Tuple ``(lo, hi)`` of CI bounds for the mean difference.
    """
    return cluster_bootstrap_ci(diffs, clusters, n_resamples, ci, rng)


# ===========================================================================
# 7. Main experiment
# ===========================================================================


def run_experiment():
    """Run the full decoder ablation experiment.

    For each environment: trains a CSCG model, builds an RFF codebook,
    extracts held-out test posteriors, and evaluates all three decoders
    (CR-Raw, CR-Proj, SC-Ridge) under multiple noise levels using oracle
    re-encoding. The same noise realization is shared across decoders
    (paired design) to enable valid paired statistical comparisons.

    Returns:
        Tuple ``(all_samples, coord_records)`` where ``all_samples`` is a
        list of per-sample metric dicts and ``coord_records`` contains
        coordinate-level signed errors for boundary analysis.
    """
    print("=" * 70)
    print("Decoder Ablation: Euclidean Projection vs Simplex-Constrained Decoding")
    print("=" * 70)

    all_samples = []
    coord_records = []

    for env_name, env_fn in ENV_CONFIGS:
        print(f"\n{'=' * 50}")
        print(f"Environment: {env_name}")
        print(f"{'=' * 50}")

        env = env_fn()
        alias = env.alias_stats()
        print(
            f"  Positions: {alias['n_positions']}, "
            f"Obs: {alias['n_obs_symbols']}, Max alias: {alias['max_alias']}"
        )

        # --- Train CSCG ---
        print("  Training CSCG...")
        t0 = time.time()
        model, mapping, train_data, test_data, history, _ = train_cscg_model(
            env,
            train_n=200,
            test_n=N_TRAJ,
            length=TRAJ_LENGTH,
            n_iter=30,
            restarts=2,
            seed=SEED,
        )
        print(
            f"  CSCG trained in {time.time()-t0:.1f}s, "
            f"K={model.K}, final LL={history[-1]:.2f}"
        )

        # --- Build RFF codebook ---
        cb = RFFCodebook(
            n_obs=env.n_obs,
            n_clones=model.K,
            D=RFF_PARAMS["D"],
            latent_dim=RFF_PARAMS["latent_dim"],
            lengthscale=RFF_PARAMS["lengthscale"],
            embedding_scale=RFF_PARAMS["embedding_scale"],
            ridge_lambda=RFF_PARAMS["ridge_lambda"],
            seed=SEED,
        )

        # --- Precompute Gram stats per observation ---
        # Condition number and eigenvalue spread indicate how ill-conditioned
        # the ridge solve will be for each observation's codebook.
        gram_stats = {}
        for o in range(env.n_obs):
            G = cb.grams[o]
            eigvals = np.linalg.eigvalsh(G)
            # Condition number = max/min eigenvalue (higher = more ill-conditioned)
            cond = float(eigvals[-1] / max(eigvals[0], 1e-15))
            gram_stats[o] = {
                "cond": cond,
                "lambda_min": float(np.real(eigvals[0])),
                "lambda_max": float(np.real(eigvals[-1])),
                "mu": float(np.max(np.abs(G - np.eye(model.K)))),
            }
            print(
                f"  Gram[{o}]: cond={cond:.2f}, "
                f"lambda_min={gram_stats[o]['lambda_min']:.4f}, "
                f"mu={gram_stats[o]['mu']:.4f}"
            )

        # --- Extract test posteriors ---
        print("  Extracting test posteriors...")
        samples = extract_test_posteriors(
            env, model, N_TRAJ, TRAJ_LENGTH, SEED + 10000
        )
        print(f"  Got {len(samples)} posterior samples")

        # --- Run decoders ---
        rng = np.random.default_rng(SEED + 20000)
        t0 = time.time()

        for i, sample in enumerate(samples):
            o = sample["obs"]
            w = sample["target"]
            phi_o = cb.phi[o]  # (K, D)

            # Oracle re-encoding: reconstruct h from the true posterior.
            # This isolates decoder error from propagation error (no
            # sequential filtering involved — each sample is independent).
            h_clean = w @ phi_o  # (D,)

            for rho in NOISE_LEVELS:
                # Paired noise — same realization for all three decoders
                # so that differences are attributable to the decoder alone
                h = add_relative_complex_noise(h_clean, rho, rng)

                # --- CR-Raw (unconstrained ridge readout) ---
                z_raw = decode_cr_raw(phi_o, h, cb.ridge_lambda)
                # Measure how far the raw output is from the simplex
                proj_shift = float(
                    np.linalg.norm(project_simplex(z_raw) - z_raw)
                )
                proj_active = int(proj_shift > 1e-10)

                # --- CR-Proj (ridge readout + simplex projection) ---
                b_proj = decode_cr_projected(phi_o, h, cb.ridge_lambda)

                # --- SC-Ridge (constrained QP, warm-started from CR-Proj) ---
                b_sc, qp_meta = decode_sc_ridge(
                    phi_o, h, cb.ridge_lambda, x0=b_proj.copy()
                )
                qp_active = int(qp_meta["n_active_bounds"] > 0)

                # --- Metrics: compare each decoder against ground truth ---
                m_raw = compute_metrics(z_raw, w, is_probability=False)
                m_proj = compute_metrics(b_proj, w, is_probability=True)
                m_sc = compute_metrics(b_sc, w, is_probability=True)

                # --- Non-expansiveness check ---
                # If projection moves the estimate closer to the target
                # (delta_l2_proj < 0), the raw decoder violates non-expansiveness
                delta_l2_proj = m_proj["l2"] - m_raw["l2"]

                gs = gram_stats[o]
                cluster_id = f"{env_name}_{sample['episode']}"

                for decoder_name, metrics in [
                    ("CR-Raw", m_raw),
                    ("CR-Proj", m_proj),
                    ("SC-Ridge", m_sc),
                ]:
                    rec = {
                        "env": env_name,
                        "cluster_id": cluster_id,
                        "episode": sample["episode"],
                        "time_step": sample["time_step"],
                        "obs": o,
                        "n_clones": model.K,
                        "noise_level": rho,
                        "noise_label": NOISE_LABELS[rho],
                        "decoder": decoder_name,
                        **metrics,
                        "projection_shift": (
                            proj_shift if decoder_name == "CR-Raw" else 0.0
                        ),
                        "proj_active": (
                            proj_active if decoder_name == "CR-Raw" else 0
                        ),
                        "qp_active": (
                            qp_active if decoder_name == "SC-Ridge" else 0
                        ),
                        "qp_success": (
                            int(qp_meta["success"])
                            if decoder_name == "SC-Ridge"
                            else 1
                        ),
                        "delta_l2_proj": (
                            delta_l2_proj if decoder_name == "CR-Raw" else 0.0
                        ),
                        "posterior_margin": sample["margin"],
                        "gram_cond": gs["cond"],
                        "gram_lambda_min": gs["lambda_min"],
                        "gram_mu": gs["mu"],
                    }
                    all_samples.append(rec)

                # --- Coordinate-level signed errors for boundary analysis ---
                # Track per-component (est_j - w_j) to detect systematic
                # bias at different probability levels (e.g., tail-mass inflation)
                for decoder_name, est in [
                    ("CR-Raw", z_raw),
                    ("CR-Proj", b_proj),
                    ("SC-Ridge", b_sc),
                ]:
                    for j in range(len(w)):
                        coord_records.append(
                            {
                                "env": env_name,
                                "cluster_id": cluster_id,
                                "episode": sample["episode"],
                                "time_step": sample["time_step"],
                                "obs": o,
                                "noise_level": rho,
                                "noise_label": NOISE_LABELS[rho],
                                "decoder": decoder_name,
                                "component_idx": j,
                                "true_prob": float(w[j]),
                                "signed_error": float(est[j] - w[j]),
                                "gram_cond": gs["cond"],
                            }
                        )

            if (i + 1) % 1000 == 0:
                elapsed = time.time() - t0
                print(f"    Processed {i+1}/{len(samples)} ({elapsed:.1f}s)")

        print(f"  Done in {time.time()-t0:.1f}s")

    return all_samples, coord_records


# ===========================================================================
# 8. Analysis
# ===========================================================================


def analyze_results(samples, coord_records):
    """Compute summary statistics, paired comparisons, and stratified analyses.

    Produces six analysis tables:
      1. Main results: per-decoder, per-noise means with cluster bootstrap CIs.
      2. Paired comparison: SC-Ridge vs CR-Proj mean differences with CIs.
      3. Boundary stratification: signed error by true-probability bin.
      4. Gram conditioning: TV error stratified by condition-number tercile.
      5. Tail-mass bias: aggregate signed error on low-probability components.
      6. Non-expansiveness sanity check: projection shift statistics.

    Args:
        samples: List of per-sample metric dicts from :func:`run_experiment`.
        coord_records: List of coordinate-level signed-error dicts.

    Returns:
        Tuple of DataFrames: ``(main_df, paired_df, boundary_df, gram_df,
        tail_df, df, coord_df)``.
    """
    df = pd.DataFrame(samples)
    coord_df = pd.DataFrame(coord_records)

    print("\n" + "=" * 70)
    print("ANALYSIS")
    print("=" * 70)

    rng_boot = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # 8.1 Main results table
    # ------------------------------------------------------------------
    print("\n--- Main Results Table ---")

    main_rows = []
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        for decoder in ["CR-Raw", "CR-Proj", "SC-Ridge"]:
            mask = (df["noise_level"] == noise) & (df["decoder"] == decoder)
            sub = df[mask]
            clusters = sub["cluster_id"].values

            row = {"Noise": noise_label, "Decoder": decoder, "N": len(sub)}

            for metric in [
                "l2",
                "l1",
                "tv",
                "top1",
                "negative_mass",
                "mass_error",
            ]:
                if metric == "tv" and decoder == "CR-Raw":
                    row[f"{metric}_mean"] = float("nan")
                    row[f"{metric}_median"] = float("nan")
                    row[f"{metric}_ci_lo"] = float("nan")
                    row[f"{metric}_ci_hi"] = float("nan")
                    continue
                vals = sub[metric].values
                row[f"{metric}_mean"] = float(np.mean(vals))
                row[f"{metric}_median"] = float(np.median(vals))
                if len(vals) > 1 and len(np.unique(clusters)) > 1:
                    lo, hi = cluster_bootstrap_ci(
                        vals, clusters, rng=rng_boot
                    )
                    row[f"{metric}_ci_lo"] = lo
                    row[f"{metric}_ci_hi"] = hi
                else:
                    row[f"{metric}_ci_lo"] = float("nan")
                    row[f"{metric}_ci_hi"] = float("nan")

            # Additional diagnostics
            if decoder == "CR-Raw":
                row["proj_active_rate"] = float(np.mean(sub["proj_active"]))
                row["mean_proj_shift"] = float(
                    np.mean(sub["projection_shift"])
                )
                row["max_delta_l2_proj"] = float(
                    np.max(sub["delta_l2_proj"])
                )
                row["n_nonexp_violations"] = int(
                    np.sum(sub["delta_l2_proj"] > 1e-8)
                )
            elif decoder == "SC-Ridge":
                row["qp_active_rate"] = float(np.mean(sub["qp_active"]))
                row["qp_success_rate"] = float(np.mean(sub["qp_success"]))

            main_rows.append(row)

    main_df = pd.DataFrame(main_rows)

    display_cols = [
        "Noise",
        "Decoder",
        "N",
        "l2_mean",
        "l1_mean",
        "tv_mean",
        "top1_mean",
        "negative_mass_mean",
    ]
    print(main_df[display_cols].to_string(index=False, float_format="%.6f"))

    # ------------------------------------------------------------------
    # 8.2 Paired comparison (SC-Ridge vs CR-Proj)
    # ------------------------------------------------------------------
    print("\n--- Paired Comparison (SC-Ridge - CR-Proj) ---")

    paired_rows = []
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        mask_proj = (df["noise_level"] == noise) & (df["decoder"] == "CR-Proj")
        mask_sc = (df["noise_level"] == noise) & (df["decoder"] == "SC-Ridge")

        sub_proj = (
            df[mask_proj]
            .sort_values(["cluster_id", "time_step", "obs"])
            .reset_index(drop=True)
        )
        sub_sc = (
            df[mask_sc]
            .sort_values(["cluster_id", "time_step", "obs"])
            .reset_index(drop=True)
        )

        assert len(sub_proj) == len(sub_sc), f"Mismatch at noise={noise}"

        clusters = sub_proj["cluster_id"].values

        for metric in ["l2", "l1", "tv", "top1"]:
            diff = sub_sc[metric].values - sub_proj[metric].values
            mean_diff = float(np.mean(diff))
            if len(np.unique(clusters)) > 1:
                lo, hi = paired_bootstrap_ci(diff, clusters, rng=rng_boot)
            else:
                lo = hi = float("nan")

            paired_rows.append(
                {
                    "Noise": noise_label,
                    "Metric": metric,
                    "mean_diff": mean_diff,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "median_diff": float(np.median(diff)),
                }
            )
            print(
                f"  {noise_label:10s} {metric:5s}: "
                f"mean_diff={mean_diff:+.6f} [{lo:+.6f}, {hi:+.6f}]"
            )

    paired_df = pd.DataFrame(paired_rows)

    # ------------------------------------------------------------------
    # 8.3 Boundary stratification
    # ------------------------------------------------------------------
    print("\n--- Boundary Stratification (signed error by true probability) ---")

    boundary_rows = []
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        for decoder in ["CR-Raw", "CR-Proj", "SC-Ridge"]:
            mask = (coord_df["noise_level"] == noise) & (
                coord_df["decoder"] == decoder
            )
            sub = coord_df[mask]

            for bin_idx in range(len(PROB_BIN_EDGES) - 1):
                lo_edge, hi_edge = (
                    PROB_BIN_EDGES[bin_idx],
                    PROB_BIN_EDGES[bin_idx + 1],
                )
                if bin_idx == 0:
                    mask_bin = sub["true_prob"] <= hi_edge
                else:
                    mask_bin = (sub["true_prob"] > lo_edge) & (
                        sub["true_prob"] <= hi_edge
                    )

                bin_data = sub[mask_bin]
                if len(bin_data) == 0:
                    continue

                signed_errors = bin_data["signed_error"].values
                clusters = bin_data["cluster_id"].values

                if len(np.unique(clusters)) > 1:
                    ci_lo, ci_hi = cluster_bootstrap_ci(
                        signed_errors, clusters, rng=rng_boot
                    )
                else:
                    ci_lo = ci_hi = float("nan")

                boundary_rows.append(
                    {
                        "Noise": noise_label,
                        "Decoder": decoder,
                        "Prob_Bin": PROB_BIN_LABELS[bin_idx],
                        "N": len(bin_data),
                        "mean_signed_error": float(np.mean(signed_errors)),
                        "median_signed_error": float(
                            np.median(signed_errors)
                        ),
                        "mean_abs_error": float(
                            np.mean(np.abs(signed_errors))
                        ),
                        "ci_lo": ci_lo,
                        "ci_hi": ci_hi,
                    }
                )

    boundary_df = pd.DataFrame(boundary_rows)

    # Print a compact view
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        print(f"\n  {noise_label} noise:")
        for decoder in ["CR-Raw", "CR-Proj", "SC-Ridge"]:
            sub = boundary_df[
                (boundary_df["Noise"] == noise_label)
                & (boundary_df["Decoder"] == decoder)
            ]
            vals = sub["mean_signed_error"].values
            print(
                f"    {decoder:10s}: "
                + "  ".join(f"{v:+.6f}" for v in vals)
            )

    # ------------------------------------------------------------------
    # 8.4 Gram conditioning analysis
    # ------------------------------------------------------------------
    print("\n--- Gram Conditioning Analysis ---")

    gram_conds = df[df["decoder"] == "CR-Proj"]["gram_cond"].values
    tercile_edges = np.percentile(gram_conds, [33.33, 66.67])
    print(
        f"  Tercile edges: {tercile_edges[0]:.2f}, {tercile_edges[1]:.2f}"
    )

    def gram_group(cond):
        if cond <= tercile_edges[0]:
            return "Low"
        elif cond <= tercile_edges[1]:
            return "Medium"
        else:
            return "High"

    df["gram_group"] = df["gram_cond"].apply(gram_group)

    gram_rows = []
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        for group in ["Low", "Medium", "High"]:
            for decoder in ["CR-Proj", "SC-Ridge"]:
                mask = (
                    (df["noise_level"] == noise)
                    & (df["decoder"] == decoder)
                    & (df["gram_group"] == group)
                )
                sub = df[mask]
                if len(sub) == 0:
                    continue
                clusters = sub["cluster_id"].values
                tv_vals = sub["tv"].values
                if len(np.unique(clusters)) > 1:
                    lo, hi = cluster_bootstrap_ci(
                        tv_vals, clusters, rng=rng_boot
                    )
                else:
                    lo = hi = float("nan")

                gram_rows.append(
                    {
                        "Noise": noise_label,
                        "Gram_Group": group,
                        "Decoder": decoder,
                        "N": len(sub),
                        "tv_mean": float(np.mean(tv_vals)),
                        "tv_ci_lo": lo,
                        "tv_ci_hi": hi,
                        "l2_mean": float(np.mean(sub["l2"].values)),
                        "top1_mean": float(np.mean(sub["top1"].values)),
                    }
                )

            # Paired difference
            mask_p = (
                (df["noise_level"] == noise)
                & (df["decoder"] == "CR-Proj")
                & (df["gram_group"] == group)
            )
            mask_s = (
                (df["noise_level"] == noise)
                & (df["decoder"] == "SC-Ridge")
                & (df["gram_group"] == group)
            )
            sub_p = (
                df[mask_p]
                .sort_values(["cluster_id", "time_step", "obs"])
                .reset_index(drop=True)
            )
            sub_s = (
                df[mask_s]
                .sort_values(["cluster_id", "time_step", "obs"])
                .reset_index(drop=True)
            )
            if len(sub_p) > 0 and len(sub_s) > 0:
                diff = sub_s["tv"].values - sub_p["tv"].values
                clusters = sub_p["cluster_id"].values
                if len(np.unique(clusters)) > 1:
                    lo, hi = paired_bootstrap_ci(diff, clusters, rng=rng_boot)
                else:
                    lo = hi = float("nan")
                gram_rows.append(
                    {
                        "Noise": noise_label,
                        "Gram_Group": group,
                        "Decoder": "Paired (SC-CR)",
                        "N": len(sub_p),
                        "tv_mean": float(np.mean(diff)),
                        "tv_ci_lo": lo,
                        "tv_ci_hi": hi,
                        "l2_mean": float("nan"),
                        "top1_mean": float("nan"),
                    }
                )

    gram_df = pd.DataFrame(gram_rows)
    print(
        gram_df[
            ["Noise", "Gram_Group", "Decoder", "N", "tv_mean", "top1_mean"]
        ].to_string(index=False, float_format="%.6f")
    )

    # ------------------------------------------------------------------
    # 8.5 Tail-mass bias
    # ------------------------------------------------------------------
    print("\n--- Tail-Mass Bias ---")

    tail_rows = []
    for tau in [0.01, 0.05]:
        for noise in NOISE_LEVELS:
            noise_label = NOISE_LABELS[noise]
            for decoder in ["CR-Raw", "CR-Proj", "SC-Ridge"]:
                mask = (coord_df["noise_level"] == noise) & (
                    coord_df["decoder"] == decoder
                )
                sub = coord_df[mask]

                grouped = sub.groupby(["env", "cluster_id", "obs", "time_step"])
                tail_biases = []
                tail_clusters = []
                for (env_n, cid, o, ts), group in grouped:
                    tail_mask = group["true_prob"] <= tau
                    if tail_mask.sum() == 0:
                        continue
                    tb = group[tail_mask]["signed_error"].sum()
                    tail_biases.append(tb)
                    tail_clusters.append(cid)

                if len(tail_biases) == 0:
                    continue

                tail_biases = np.array(tail_biases)
                tail_clusters = np.array(tail_clusters)
                if len(np.unique(tail_clusters)) > 1:
                    lo, hi = cluster_bootstrap_ci(
                        tail_biases,
                        tail_clusters,
                        rng=rng_boot,
                    )
                else:
                    lo = hi = float("nan")

                tail_rows.append(
                    {
                        "tau": tau,
                        "Noise": noise_label,
                        "Decoder": decoder,
                        "N": len(tail_biases),
                        "mean_tail_bias": float(np.mean(tail_biases)),
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )
                print(
                    f"  tau={tau}, {noise_label:10s}, {decoder:10s}: "
                    f"tail_bias={np.mean(tail_biases):+.6f} "
                    f"[{lo:+.6f}, {hi:+.6f}]"
                )

    tail_df = pd.DataFrame(tail_rows)

    # ------------------------------------------------------------------
    # 8.6 Non-expansiveness sanity check
    # ------------------------------------------------------------------
    print("\n--- Non-expansiveness Sanity Check ---")
    raw_mask = df["decoder"] == "CR-Raw"
    for noise in NOISE_LEVELS:
        noise_label = NOISE_LABELS[noise]
        mask = raw_mask & (df["noise_level"] == noise)
        sub = df[mask]
        deltas = sub["delta_l2_proj"].values
        max_d = float(np.max(deltas))
        n_viol = int(np.sum(deltas > 1e-8))
        print(
            f"  {noise_label:10s}: max(delta_l2)={max_d:.2e}, "
            f"violations={n_viol}/{len(deltas)}"
        )

    return main_df, paired_df, boundary_df, gram_df, tail_df, df, coord_df


# ===========================================================================
# 9. Plotting
# ===========================================================================


def plot_boundary_bias(boundary_df, output_dir):
    """Plot boundary bias: signed error by probability bin.

    Creates a two-panel figure (Clean and Severe noise) showing the mean
    signed error ``(est_j - w_j)`` for each decoder across probability bins.
    Error bars represent cluster bootstrap 95% CIs. A dashed line at zero
    indicates no bias.

    Args:
        boundary_df: DataFrame from :func:`analyze_results` section 8.3.
        output_dir: Directory to save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    noise_panels = ["Clean", "Severe"]

    # Enforce correct numeric bin order (not string lexicographic order)
    bin_order = {label: i for i, label in enumerate(PROB_BIN_LABELS)}

    for ax_idx, noise_label in enumerate(noise_panels):
        ax = axes[ax_idx]

        for decoder in ["CR-Raw", "CR-Proj", "SC-Ridge"]:
            sub = boundary_df[
                (boundary_df["Noise"] == noise_label)
                & (boundary_df["Decoder"] == decoder)
            ].copy()
            sub["_bin_order"] = sub["Prob_Bin"].map(bin_order)
            sub = sub.sort_values("_bin_order")

            if len(sub) == 0:
                continue

            x = range(len(sub))
            y = sub["mean_signed_error"].values
            lo = sub["ci_lo"].values
            hi = sub["ci_hi"].values
            yerr = np.vstack(
                [np.where(y - lo < 0, 0, y - lo), np.where(hi - y < 0, 0, hi - y)]
            )

            ax.errorbar(
                x,
                y,
                yerr=yerr,
                marker=DECODER_MARKERS[decoder],
                color=DECODER_COLORS[decoder],
                label=decoder,
                capsize=3,
                markersize=7,
                linewidth=1.5,
            )

        ax.axhline(y=0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(PROB_BIN_LABELS)))
        ax.set_xticklabels(PROB_BIN_LABELS, fontsize=9, rotation=15)
        ax.set_xlabel("True posterior probability bin", fontsize=11)
        if ax_idx == 0:
            ax.set_ylabel(
                r"Mean signed error $\hat{w}_j - w_j$", fontsize=11
            )
        ax.set_title(f"{noise_label} noise", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        output_dir / "boundary_bias_plot.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  Saved boundary_bias_plot.png")


def plot_gram_conditioning(df, output_dir):
    """Plot TV error vs Gram condition number.

    Creates a two-panel figure (Clean and Severe noise) showing the median
    TV error (with 25th-75th percentile bands) as a function of the
    log10 Gram condition number, for CR-Proj and SC-Ridge decoders.
    This reveals whether ill-conditioned Gram matrices disproportionately
    harm one decoder over the other.

    Args:
        df: Per-sample DataFrame from :func:`analyze_results`.
        output_dir: Directory to save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    noise_panels = [(0.0, "Clean"), (0.5, "Severe")]

    for ax_idx, (noise, noise_label) in enumerate(noise_panels):
        ax = axes[ax_idx]

        for decoder in ["CR-Proj", "SC-Ridge"]:
            sub = df[(df["noise_level"] == noise) & (df["decoder"] == decoder)]
            if len(sub) == 0:
                continue

            x = np.log10(sub["gram_cond"].values)
            y = sub["tv"].values

            # Bin by x and compute median
            n_bins = 20
            x_bins = np.linspace(x.min(), x.max(), n_bins + 1)
            x_centers = 0.5 * (x_bins[:-1] + x_bins[1:])
            y_medians = np.zeros(n_bins)
            y_25 = np.zeros(n_bins)
            y_75 = np.zeros(n_bins)
            for b in range(n_bins):
                mask = (x >= x_bins[b]) & (x < x_bins[b + 1])
                if b == n_bins - 1:
                    mask = (x >= x_bins[b]) & (x <= x_bins[b + 1])
                if mask.sum() > 0:
                    y_medians[b] = np.median(y[mask])
                    y_25[b] = np.percentile(y[mask], 25)
                    y_75[b] = np.percentile(y[mask], 75)
                else:
                    y_medians[b] = np.nan
                    y_25[b] = np.nan
                    y_75[b] = np.nan

            valid = ~np.isnan(y_medians)
            ax.plot(
                x_centers[valid],
                y_medians[valid],
                marker=DECODER_MARKERS[decoder],
                color=DECODER_COLORS[decoder],
                label=decoder,
                markersize=4,
                linewidth=1,
            )
            ax.fill_between(
                x_centers[valid],
                y_25[valid],
                y_75[valid],
                color=DECODER_COLORS[decoder],
                alpha=0.15,
            )

        ax.set_xlabel(
            r"$\log_{10}$ Gram condition number", fontsize=11
        )
        ax.set_ylabel("TV error", fontsize=11)
        ax.set_title(f"{noise_label} noise", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        output_dir / "gram_conditioning_plot.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  Saved gram_conditioning_plot.png")


def plot_main_results(main_df, output_dir):
    """Plot grouped bar chart of main metrics.

    Creates a 2x2 grid of bar charts showing L2, L1, TV errors and Top-1
    accuracy for each decoder across noise levels. Error bars represent
    the cluster bootstrap CI half-width. The Top-1 panel y-axis is zoomed
    to make cross-decoder differences visible.

    Args:
        main_df: Main results DataFrame from :func:`analyze_results`.
        output_dir: Directory to save the figure.
    """
    metrics = [
        ("l2", r"$\ell_2$ error"),
        ("l1", r"$\ell_1$ error"),
        ("tv", "TV error"),
        ("top1", "Top-1 accuracy"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    noise_labels = [NOISE_LABELS[n] for n in NOISE_LEVELS]
    decoders = ["CR-Raw", "CR-Proj", "SC-Ridge"]
    x = np.arange(len(noise_labels))
    width = 0.25

    for ax_idx, (metric, label) in enumerate(metrics):
        ax = axes[ax_idx]

        for d_idx, decoder in enumerate(decoders):
            means = []
            stds = []
            for noise in NOISE_LEVELS:
                noise_label = NOISE_LABELS[noise]
                row = main_df[
                    (main_df["Noise"] == noise_label)
                    & (main_df["Decoder"] == decoder)
                ]
                if len(row) > 0:
                    means.append(row[f"{metric}_mean"].values[0])
                    ci_lo = row[f"{metric}_ci_lo"].values[0]
                    ci_hi = row[f"{metric}_ci_hi"].values[0]
                    if not np.isnan(ci_lo) and not np.isnan(ci_hi):
                        stds.append(max(ci_hi - means[-1], means[-1] - ci_lo))
                    else:
                        stds.append(0)
                else:
                    means.append(0)
                    stds.append(0)

            ax.bar(
                x + d_idx * width,
                means,
                width,
                yerr=stds,
                label=decoder,
                color=DECODER_COLORS[decoder],
                capsize=3,
                alpha=0.8,
            )

        ax.set_xticks(x + width)
        ax.set_xticklabels(noise_labels, fontsize=10)
        ax.set_ylabel(label, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")

        # Zoom y-axis for top1 to make differences visible
        if metric == "top1":
            all_vals = []
            for decoder in decoders:
                for noise in NOISE_LEVELS:
                    noise_label = NOISE_LABELS[noise]
                    row = main_df[
                        (main_df["Noise"] == noise_label)
                        & (main_df["Decoder"] == decoder)
                    ]
                    if len(row) > 0:
                        ci_lo = row[f"{metric}_ci_lo"].values[0]
                        ci_hi = row[f"{metric}_ci_hi"].values[0]
                        if not np.isnan(ci_lo):
                            all_vals.append(ci_lo)
                        if not np.isnan(ci_hi):
                            all_vals.append(ci_hi)
            if all_vals:
                ymin = max(0.0, min(all_vals) - 0.03)
                ymax = min(1.0, max(all_vals) + 0.02)
                ax.set_ylim(ymin, ymax)

    plt.tight_layout()
    plt.savefig(
        output_dir / "main_results_plot.png", dpi=150, bbox_inches="tight"
    )
    plt.close()
    print("  Saved main_results_plot.png")


# ===========================================================================
# 10. Main
# ===========================================================================


def main():
    # --- Run experiment ---
    samples, coord_records = run_experiment()

    # --- Analyze ---
    (
        main_df,
        paired_df,
        boundary_df,
        gram_df,
        tail_df,
        df,
        coord_df,
    ) = analyze_results(samples, coord_records)

    # --- Save outputs ---
    print("\n" + "=" * 70)
    print("SAVING OUTPUTS")
    print("=" * 70)

    main_df.to_csv(OUTPUT_DIR / "main_results_table.csv", index=False)
    paired_df.to_csv(OUTPUT_DIR / "paired_comparison.csv", index=False)
    boundary_df.to_csv(OUTPUT_DIR / "boundary_analysis.csv", index=False)
    gram_df.to_csv(OUTPUT_DIR / "gram_conditioning_table.csv", index=False)
    tail_df.to_csv(OUTPUT_DIR / "tail_mass_bias.csv", index=False)
    df.to_csv(OUTPUT_DIR / "per_sample_results.csv", index=False)
    coord_df.to_csv(OUTPUT_DIR / "coordinate_level_results.csv", index=False)

    # --- Plots ---
    plot_boundary_bias(boundary_df, OUTPUT_DIR)
    plot_gram_conditioning(df, OUTPUT_DIR)
    plot_main_results(main_df, OUTPUT_DIR)

    # --- JSON summary ---
    summary = {
        "experiment": "Decoder Ablation: Euclidean Projection and Simplex-Constrained Decoding",
        "config": {
            "rff_params": RFF_PARAMS,
            "noise_levels": NOISE_LEVELS,
            "n_traj": N_TRAJ,
            "traj_length": TRAJ_LENGTH,
            "seed": SEED,
            "environments": [name for name, _ in ENV_CONFIGS],
        },
        "n_total_samples": len(df) // 3,
        "main_results": main_df.to_dict("records"),
        "paired_comparison": paired_df.to_dict("records"),
        "tail_mass_bias": tail_df.to_dict("records"),
    }

    with open(OUTPUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")
    print("  - main_results_table.csv")
    print("  - paired_comparison.csv")
    print("  - boundary_analysis.csv")
    print("  - gram_conditioning_table.csv")
    print("  - tail_mass_bias.csv")
    print("  - per_sample_results.csv")
    print("  - coordinate_level_results.csv")
    print("  - boundary_bias_plot.png")
    print("  - gram_conditioning_plot.png")
    print("  - main_results_plot.png")
    print("  - summary.json")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()

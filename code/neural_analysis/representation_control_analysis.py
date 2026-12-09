#!/usr/bin/env python3
"""
Representation Format Control Analysis
=======================================
Tests whether UTR's higher RSA with neural activity is due to
representation format (dense vs sparse, dimensionality) or
computational principle correspondence.

Controls:
  1. PCA-reduced CSCG beliefs (format control — advisor's suggestion)
  2. CKA (Centered Kernel Alignment — representation-invariant)
  3. CCA (Canonical Correlation Analysis — shared subspace)
  4. Dimensionality-matched RSA (neural PCA to match model dims)
  5. Random projection controls (dimensionality without information)
  6. Shuffled temporal controls (null validation)
  7. One-hot observation encoding (information-only baseline)
"""

import json, time, sys, os
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.random_projection import GaussianRandomProjection

# ═══════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════

NPZ_PATH = Path(r".\experiment_x_outputs\results\pipeline_output_bon_v3.npz")
OUT_DIR  = Path(r".\docs\representation_control_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SUBSAMPLE = 1000      # for RDM-based metrics
N_BOOT      = 100       # bootstrap resamples
N_PERM      = 100       # permutation tests
N_SUB_CKA   = 500       # subsample for RBF CKA (kernel matrix is O(n^2))
SEED        = 42
EPS         = 1e-12

np.random.seed(SEED)


# ═══════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════

def load_data():
    """Load pipeline output and construct all representation variants."""
    npz = np.load(str(NPZ_PATH))
    r_t      = npz["r_t"].astype(np.float64)
    b_t      = npz["b_t"].astype(np.float64)
    h_real   = npz["h_t_real"].astype(np.float64)
    h_imag   = npz["h_t_imag"].astype(np.float64)
    obs_t    = npz["obs_t"].astype(np.int64)
    K        = int(npz["K"])
    n_obs    = int(obs_t.max() + 1)

    h_complex = h_real + 1j * h_imag
    h_t_64    = np.column_stack([h_real, h_imag])  # 64-dim real

    # Full CSCG belief (sparse, high-dim)
    N_full = n_obs * K
    b_full = np.zeros((len(b_t), N_full), dtype=np.float32)
    for t in range(len(b_t)):
        o = obs_t[t]
        b_full[t, o * K:(o + 1) * K] = b_t[t]

    # Remove all-zero columns for PCA efficiency
    nonzero_cols = np.where(b_full.std(0) > 1e-10)[0]
    b_full_nz = b_full[:, nonzero_cols]  # effective dim

    print(f"  r_t:        {r_t.shape}")
    print(f"  b_t (local):{b_t.shape}  (K={K})")
    print(f"  b_full:     {b_full.shape} -> nonzero cols: {len(nonzero_cols)}")
    print(f"  h_t (real): {h_real.shape}")
    print(f"  h_t (64d):  {h_t_64.shape}")
    print(f"  obs_t:      {len(np.unique(obs_t))} unique / {n_obs} total")

    return {
        "r_t": r_t,
        "b_t": b_t,                  # 8-dim local belief
        "b_full": b_full_nz,         # effective full belief (nonzero cols only)
        "h_t_real": h_real,          # 32-dim real part
        "h_t_64": h_t_64,            # 64-dim real+imag
        "h_t_complex": h_complex,    # 32-dim complex
        "obs_t": obs_t,
        "K": K,
        "n_obs": n_obs,
    }


# ═══════════════════════════════════════════════════════════════════
# REPRESENTATION CONSTRUCTION
# ═══════════════════════════════════════════════════════════════════

def build_representations(data):
    """Build all representation variants for comparison."""
    r_t       = data["r_t"]
    b_t       = data["b_t"]
    b_full    = data["b_full"]
    h_real    = data["h_t_real"]
    h_64      = data["h_t_64"]
    obs_t     = data["obs_t"]
    n_unique  = len(np.unique(obs_t))

    # PCA-reduced CSCG (advisor's suggestion)
    pca32 = PCA(n_components=32, random_state=SEED).fit_transform(b_full)
    pca64 = PCA(n_components=min(64, b_full.shape[1]), random_state=SEED).fit_transform(b_full)

    # PCA b_t local to 32 (dimensionality expansion without new info)
    if b_t.shape[1] < 32:
        pca_b_local_32 = PCA(n_components=b_t.shape[1], random_state=SEED).fit_transform(b_t)
        # Pad with zeros to 32
        pad = np.zeros((len(b_t), 32 - b_t.shape[1]))
        b_local_padded = np.column_stack([pca_b_local_32, pad])
    else:
        b_local_padded = PCA(n_components=32, random_state=SEED).fit_transform(b_t)

    # Random projection of b_full to 32 and 64
    rp32 = GaussianRandomProjection(n_components=32, random_state=SEED).fit_transform(b_full)
    rp64 = GaussianRandomProjection(n_components=64, random_state=SEED).fit_transform(b_full)

    # One-hot encoding of observations
    onehot = np.zeros((len(obs_t), data["n_obs"]), dtype=np.float32)
    onehot[np.arange(len(obs_t)), obs_t] = 1.0
    nonzero_oh = onehot[:, np.where(onehot.std(0) > 0)[0]]  # only visited obs

    # Random vectors (null control, same dim as UTR)
    rng = np.random.default_rng(SEED)
    rand32 = rng.standard_normal((len(r_t), 32))
    rand64 = rng.standard_normal((len(r_t), 64))

    # Sparsified UTR (threshold to mimic sparse format)
    h_sparse = h_real.copy()
    threshold = np.percentile(np.abs(h_sparse), 80, axis=1, keepdims=True)
    h_sparse[np.abs(h_sparse) < threshold] = 0  # keep top 20%

    # PCA neural to various dims (dimensionality-matched RSA)
    neural_pca = {}
    for d in [8, 16, 32, 64, 128, 256]:
        if d <= r_t.shape[1]:
            neural_pca[d] = PCA(n_components=d, random_state=SEED).fit_transform(r_t)

    reps = {
        # Model representations
        "CSCG b_t (8d)":         b_t,
        "CSCG b_full (PCA-32)":  pca32,
        "CSCG b_full (PCA-64)":  pca64,
        "CSCG b_local (PCA-32)": b_local_padded,
        "CSCG b_full (RP-32)":   rp32,
        "CSCG b_full (RP-64)":   rp64,
        "UTR h_t (32d real)":    h_real,
        "UTR h_t (64d)":         h_64,
        "UTR h_t (sparse)":      h_sparse,
        # Baselines
        "One-hot obs":           nonzero_oh.astype(np.float64),
        "Random (32d)":          rand32,
        "Random (64d)":          rand64,
    }

    print(f"\n  Built {len(reps)} representations:")
    for name, R in reps.items():
        sparsity = (np.abs(R) < 1e-10).mean()
        print(f"    {name:28s}: {R.shape}, sparsity={sparsity:.2%}")

    return reps, neural_pca


# ═══════════════════════════════════════════════════════════════════
# METRIC 1: RSA (Representational Similarity Analysis)
# ═══════════════════════════════════════════════════════════════════

def compute_rdm(X, metric="correlation"):
    """Compute Representational Dissimilarity Matrix."""
    if np.iscomplexobj(X):
        n = np.linalg.norm(X, axis=1) + EPS
        Xn = X / n[:, None]
        return 1.0 - np.abs(Xn @ Xn.conj().T)

    if metric == "correlation":
        # Handle constant rows
        std = X.std(axis=1)
        valid = std > 1e-10
        if valid.sum() < 2:
            return np.zeros((len(X), len(X)))
        Xv = X[valid]
        R = 1.0 - np.corrcoef(Xv)
        # Expand back
        full = np.zeros((len(X), len(X)))
        vi = np.where(valid)[0]
        for i, gi in enumerate(vi):
            for j, gj in enumerate(vi):
                full[gi, gj] = R[i, j]
        return full

    if metric == "cosine":
        n = np.linalg.norm(X, axis=1) + EPS
        Xn = X / n[:, None]
        return 1.0 - Xn @ Xn.T

    return squareform(pdist(X, metric))


def rsa_score(X, Y, n_sub=N_SUBSAMPLE, seed=SEED):
    """RSA: Spearman correlation between RDMs of X and Y."""
    rng = np.random.default_rng(seed)
    n = min(n_sub, len(X))
    idx = rng.choice(len(X), n, replace=False)

    Rx = compute_rdm(X[idx])
    Ry = compute_rdm(Y[idx])

    iu = np.triu_indices(n, k=1)
    rho, p = spearmanr(Rx[iu], Ry[iu])
    return float(rho), float(p)


def rsa_bootstrap(X, Y, n_boot=N_BOOT, n_sub=N_SUBSAMPLE):
    """Bootstrap CI for RSA score."""
    scores = []
    for i in range(n_boot):
        rho, _ = rsa_score(X, Y, n_sub=n_sub, seed=SEED + i + 1)
        scores.append(rho)
    scores = np.array(scores)
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "ci_low": float(np.percentile(scores, 2.5)),
        "ci_high": float(np.percentile(scores, 97.5)),
        "scores": scores.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════
# METRIC 2: CKA (Centered Kernel Alignment)
# ═══════════════════════════════════════════════════════════════════

def cka_linear(X, Y):
    """Linear CKA (Kornblith et al., 2019).

    Invariant to orthogonal transformations and isotropic scaling.
    Uses full data (computation is O(n * dx * dy)).
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)

    # Cross-Gram
    cross = Xc.T @ Yc           # (dx, dy)
    xgram = Xc.T @ Xc            # (dx, dx)
    ygram = Yc.T @ Yc            # (dy, dy)

    num = np.sum(cross ** 2)
    den = np.sqrt(np.sum(xgram ** 2)) * np.sqrt(np.sum(ygram ** 2))

    return float(num / (den + EPS))


def cka_rbf(X, Y, n_sub=N_SUB_CKA, sigma=None):
    """RBF kernel CKA with median heuristic.

    Captures nonlinear similarity structure.
    Subsamples for tractability (kernel matrix is n×n).
    """
    rng = np.random.default_rng(SEED)
    n = min(n_sub, len(X))
    idx = rng.choice(len(X), n, replace=False)
    Xs, Ys = X[idx], Y[idx]

    # Median heuristic for bandwidth
    from scipy.spatial.distance import cdist
    dx = cdist(Xs, Xs, 'euclidean')
    dy = cdist(Ys, Ys, 'euclidean')

    if sigma is None:
        all_dist = np.concatenate([dx[np.triu_indices(n, 1)],
                                    dy[np.triu_indices(n, 1)]])
        sigma = np.median(all_dist[all_dist > 0])
        if sigma < EPS:
            sigma = 1.0

    Kx = np.exp(-dx ** 2 / (2 * sigma ** 2))
    Ky = np.exp(-dy ** 2 / (2 * sigma ** 2))

    # Center kernels
    H = np.eye(n) - np.ones((n, n)) / n
    Kxc = Kx @ H
    Kyc = Ky @ H

    hsic_xy = np.trace(Kxc @ Kyc) / (n - 1) ** 2
    hsic_xx = np.trace(Kxc @ Kxc) / (n - 1) ** 2
    hsic_yy = np.trace(Kyc @ Kyc) / (n - 1) ** 2

    return float(hsic_xy / (np.sqrt(hsic_xx * hsic_yy) + EPS))


def cka_rbf_bootstrap(X, Y, n_boot=N_BOOT, n_sub=N_SUB_CKA):
    """Bootstrap CI for RBF CKA."""
    scores = []
    for i in range(n_boot):
        # Use different subsample each time
        rng = np.random.default_rng(SEED + i + 1000)
        n = min(n_sub, len(X))
        idx = rng.choice(len(X), n, replace=False)
        Xs, Ys = X[idx], Y[idx]
        from scipy.spatial.distance import cdist
        dx = cdist(Xs, Xs, 'euclidean')
        dy = cdist(Ys, Ys, 'euclidean')
        all_dist = np.concatenate([dx[np.triu_indices(n, 1)],
                                    dy[np.triu_indices(n, 1)]])
        sigma = np.median(all_dist[all_dist > 0]) if np.any(all_dist > 0) else 1.0
        Kx = np.exp(-dx ** 2 / (2 * sigma ** 2))
        Ky = np.exp(-dy ** 2 / (2 * sigma ** 2))
        H = np.eye(n) - np.ones((n, n)) / n
        Kxc, Kyc = Kx @ H, Ky @ H
        hxy = np.trace(Kxc @ Kyc) / (n - 1) ** 2
        hxx = np.trace(Kxc @ Kxc) / (n - 1) ** 2
        hyy = np.trace(Kyc @ Kyc) / (n - 1) ** 2
        scores.append(hxy / (np.sqrt(hxx * hyy) + EPS))

    scores = np.array(scores)
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "ci_low": float(np.percentile(scores, 2.5)),
        "ci_high": float(np.percentile(scores, 97.5)),
    }


# ═══════════════════════════════════════════════════════════════════
# METRIC 3: CCA (Canonical Correlation Analysis)
# ═══════════════════════════════════════════════════════════════════

def cca_score(X, Y, n_components=5, n_sub=N_SUBSAMPLE):
    """Proper CCA via QR + SVD.

    Finds max correlation between linear combinations of X and Y.
    Returns top canonical correlations.
    """
    rng = np.random.default_rng(SEED)
    n = min(n_sub, len(X))
    idx = rng.choice(len(X), n, replace=False)
    Xs, Ys = X[idx], Y[idx]

    # Center
    Xc = Xs - Xs.mean(0, keepdims=True)
    Yc = Ys - Ys.mean(0, keepdims=True)

    # Regularize for stability
    reg = 1e-4
    n_comp = min(n_components, Xc.shape[1], Yc.shape[1], n - 1)

    # QR decomposition for stability
    try:
        Qx, Rx = np.linalg.qr(Xc)
        Qy, Ry = np.linalg.qr(Yc)
    except np.linalg.LinAlgError:
        return np.zeros(n_comp)

    # SVD of Qx^T Qy
    M = Qx.T @ Qy
    U, s, Vt = np.linalg.svd(M, full_matrices=False)

    # Canonical correlations are singular values (clipped to [0, 1])
    cc = np.clip(s[:n_comp], 0, 1)
    if len(cc) < n_comp:
        cc = np.pad(cc, (0, n_comp - len(cc)))

    return cc


def cca_bootstrap(X, Y, n_boot=N_BOOT, n_sub=N_SUBSAMPLE):
    """Bootstrap CI for CCA (max canonical correlation)."""
    scores = []
    for i in range(n_boot):
        rng = np.random.default_rng(SEED + i + 500)
        n = min(n_sub, len(X))
        idx = rng.choice(len(X), n, replace=False)
        Xs, Ys = X[idx], Y[idx]
        Xc = Xs - Xs.mean(0, keepdims=True)
        Yc = Ys - Ys.mean(0, keepdims=True)
        try:
            Qx, _ = np.linalg.qr(Xc)
            Qy, _ = np.linalg.qr(Yc)
            M = Qx.T @ Qy
            _, s, _ = np.linalg.svd(M, full_matrices=False)
            scores.append(float(np.clip(s[0], 0, 1)))
        except:
            scores.append(0.0)

    scores = np.array(scores)
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "ci_low": float(np.percentile(scores, 2.5)),
        "ci_high": float(np.percentile(scores, 97.5)),
    }


# ═══════════════════════════════════════════════════════════════════
# METRIC 4: Permutation Test
# ═══════════════════════════════════════════════════════════════════

def permutation_test_metric(metric_fn, X, Y, n_perm=N_PERM):
    """Permutation test: shuffle Y's rows, recompute metric.

    Returns p-value for observed metric being higher than chance.
    """
    observed = metric_fn(X, Y)
    null_dist = []
    rng = np.random.default_rng(SEED)

    for i in range(n_perm):
        perm = rng.permutation(len(Y))
        Y_perm = Y[perm]
        null_dist.append(metric_fn(X, Y_perm))

    null_dist = np.array(null_dist)
    p_value = float(np.mean(null_dist >= observed))

    return {
        "observed": float(observed),
        "null_mean": float(np.mean(null_dist)),
        "null_std": float(np.std(null_dist)),
        "p_value": p_value,
        "z_score": float((observed - np.mean(null_dist)) /
                          (np.std(null_dist) + EPS)),
    }


# ═══════════════════════════════════════════════════════════════════
# SHUFFLED CONTROL
# ═══════════════════════════════════════════════════════════════════

def shuffled_control(X, Y, metric="rsa", n_sub=N_SUBSAMPLE):
    """Compute metric with shuffled Y (breaks temporal correspondence)."""
    rng = np.random.default_rng(SEED + 999)
    perm = rng.permutation(len(Y))
    Y_shuf = Y[perm]

    if metric == "rsa":
        return rsa_score(X, Y_shuf, n_sub=n_sub)[0]
    elif metric == "cka_linear":
        return cka_linear(X, Y_shuf)
    elif metric == "cca":
        cc = cca_score(X, Y_shuf, n_sub=n_sub)
        return float(cc[0])


# ═══════════════════════════════════════════════════════════════════
# MAIN ANALYSIS
# ═══════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 70)
    print("Representation Format Control Analysis")
    print("Testing: RSA difference due to format vs computational principle")
    print("=" * 70)

    # 1. Load data
    print("\n[1] Loading data...")
    data = load_data()
    r_t = data["r_t"]

    # 2. Build representations
    print("\n[2] Building representations...")
    reps, neural_pca = build_representations(data)

    # 3. Standard RSA (baseline)
    print("\n[3] Standard RSA (baseline)...")
    rsa_results = {}
    for name, R in reps.items():
        rho, p = rsa_score(r_t, R)
        rsa_results[name] = {"rho": rho, "p": p}
        print(f"  RSA(neural, {name:28s}): rho={rho:+.4f}, p={p:.2e}")

    # 4. RSA with dimensionality-matched neural
    print("\n[4] Dimensionality-matched RSA (neural PCA)...")
    dimmatched_results = {}
    for d, r_pca in neural_pca.items():
        print(f"\n  --- Neural PCA to {d} dims ---")
        for name in ["CSCG b_t (8d)", "CSCG b_full (PCA-32)",
                      "UTR h_t (32d real)", "UTR h_t (64d)"]:
            R = reps[name]
            rho, p = rsa_score(r_pca, R)
            key = f"neural_{d}d"
            if key not in dimmatched_results:
                dimmatched_results[key] = {}
            dimmatched_results[key][name] = {"rho": rho, "p": p}
            print(f"    RSA(r_{d}d, {name:28s}): rho={rho:+.4f}")

    # 5. CKA (linear + RBF)
    print("\n[5] CKA analysis...")
    cka_results = {}
    for name, R in reps.items():
        lin = cka_linear(r_t, R)
        rbf = cka_rbf(r_t, R)
        cka_results[name] = {"linear": lin, "rbf": rbf}
        print(f"  CKA(neural, {name:28s}): linear={lin:.4f}, rbf={rbf:.4f}")

    # 6. CCA
    print("\n[6] CCA analysis...")
    cca_results = {}
    for name, R in reps.items():
        cc = cca_score(r_t, R, n_components=5)
        cca_results[name] = {
            "max_cc": float(cc[0]),
            "top5_mean": float(np.mean(cc)),
            "top5": cc.tolist(),
        }
        print(f"  CCA(neural, {name:28s}): max_cc={cc[0]:.4f}, top5_mean={np.mean(cc):.4f}")

    # 7. Bootstrap CIs for key comparisons
    print("\n[7] Bootstrap CIs for key representations...")
    key_reps = ["CSCG b_t (8d)", "CSCG b_full (PCA-32)",
                "CSCG b_full (RP-32)", "UTR h_t (32d real)", "UTR h_t (64d)",
                "Random (32d)"]

    boot_results = {}
    for name in key_reps:
        if name not in reps:
            continue
        R = reps[name]
        print(f"  Bootstrapping {name}...")
        boot_results[name] = {
            "rsa": rsa_bootstrap(r_t, R),
            "cka_linear": {"mean": cka_linear(r_t, R)},  # deterministic, no boot needed
            "cka_rbf": cka_rbf_bootstrap(r_t, R),
            "cca_max": cca_bootstrap(r_t, R),
        }
        br = boot_results[name]
        print(f"    RSA: {br['rsa']['mean']:.4f} [{br['rsa']['ci_low']:.4f}, {br['rsa']['ci_high']:.4f}]")
        print(f"    CKA-RBF: {br['cka_rbf']['mean']:.4f} [{br['cka_rbf']['ci_low']:.4f}, {br['cka_rbf']['ci_high']:.4f}]")
        print(f"    CCA-max: {br['cca_max']['mean']:.4f} [{br['cca_max']['ci_low']:.4f}, {br['cca_max']['ci_high']:.4f}]")

    # 8. Shuffled controls
    print("\n[8] Shuffled temporal controls...")
    shuffled_results = {}
    for name in key_reps:
        if name not in reps:
            continue
        R = reps[name]
        s_rsa = shuffled_control(r_t, R, "rsa")
        s_cka = shuffled_control(r_t, R, "cka_linear")
        s_cca = shuffled_control(r_t, R, "cca")
        shuffled_results[name] = {"rsa": s_rsa, "cka_linear": s_cka, "cca_max": s_cca}
        print(f"  Shuffled {name:28s}: RSA={s_rsa:+.4f}, CKA={s_cka:.4f}, CCA={s_cca:.4f}")

    # 9. Permutation tests for RSA
    print("\n[9] Permutation tests (RSA)...")
    perm_results = {}
    for name in key_reps:
        if name not in reps:
            continue
        R = reps[name]
        print(f"  Permuting {name}...")
        perm = permutation_test_metric(
            lambda X, Y: rsa_score(X, Y)[0], r_t, R, n_perm=N_PERM)
        perm_results[name] = perm
        print(f"    observed={perm['observed']:.4f}, null={perm['null_mean']:.4f}±{perm['null_std']:.4f}, "
              f"z={perm['z_score']:.2f}, p={perm['p_value']:.4f}")

    # 10. Save all results
    print("\n[10] Saving results...")
    all_results = {
        "metadata": {
            "n_bins": int(len(r_t)),
            "n_neurons": int(r_t.shape[1]),
            "n_unique_obs": int(len(np.unique(data["obs_t"]))),
            "K": data["K"],
            "D": 32,
            "n_subsample": N_SUBSAMPLE,
            "n_bootstrap": N_BOOT,
            "n_permutation": N_PERM,
        },
        "rsa_standard": rsa_results,
        "rsa_dimensionality_matched": dimmatched_results,
        "cka": cka_results,
        "cca": cca_results,
        "bootstrap_ci": boot_results,
        "shuffled_controls": shuffled_results,
        "permutation_tests": perm_results,
    }

    out_json = OUT_DIR / "control_analysis_results.json"
    with open(str(out_json), "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
    print(f"  Saved: {out_json}")

    # 11. Summary table
    print("\n" + "=" * 70)
    print("SUMMARY: Representation Format Control Analysis")
    print("=" * 70)
    print(f"\n{'Representation':<30s} {'RSA':>8s} {'CKA-lin':>8s} {'CKA-rbf':>8s} "
          f"{'CCA-max':>8s} {'Shuf-RSA':>9s} {'Perm-p':>8s}")
    print("-" * 80)
    for name in key_reps:
        if name not in reps:
            continue
        rsa_v = rsa_results.get(name, {}).get("rho", 0)
        cka_l = cka_results.get(name, {}).get("linear", 0)
        cka_r = cka_results.get(name, {}).get("rbf", 0)
        cca_v = cca_results.get(name, {}).get("max_cc", 0)
        shuf = shuffled_results.get(name, {}).get("rsa", 0)
        perm_p = perm_results.get(name, {}).get("p_value", 1)
        print(f"{name:<30s} {rsa_v:+8.4f} {cka_l:8.4f} {cka_r:8.4f} "
              f"{cca_v:8.4f} {shuf:+9.4f} {perm_p:8.4f}")
    print("-" * 80)

    # Key conclusion
    utr_rsa = rsa_results.get("UTR h_t (32d real)", {}).get("rho", 0)
    cscg_rsa = rsa_results.get("CSCG b_t (8d)", {}).get("rho", 0)
    cscg_pca32_rsa = rsa_results.get("CSCG b_full (PCA-32)", {}).get("rho", 0)
    utr_cka = cka_results.get("UTR h_t (32d real)", {}).get("linear", 0)
    cscg_cka = cka_results.get("CSCG b_t (8d)", {}).get("linear", 0)
    cscg_pca32_cka = cka_results.get("CSCG b_full (PCA-32)", {}).get("linear", 0)
    utr_cca = cca_results.get("UTR h_t (32d real)", {}).get("max_cc", 0)
    cscg_cca = cca_results.get("CSCG b_t (8d)", {}).get("max_cc", 0)
    cscg_pca32_cca = cca_results.get("CSCG b_full (PCA-32)", {}).get("max_cc", 0)

    print(f"\nKEY COMPARISONS:")
    print(f"  RSA:  UTR={utr_rsa:+.4f} vs CSCG_local={cscg_rsa:+.4f} vs CSCG_PCA32={cscg_pca32_rsa:+.4f}")
    print(f"  CKA:  UTR={utr_cka:.4f} vs CSCG_local={cscg_cka:.4f} vs CSCG_PCA32={cscg_pca32_cka:.4f}")
    print(f"  CCA:  UTR={utr_cca:.4f} vs CSCG_local={cscg_cca:.4f} vs CSCG_PCA32={cscg_pca32_cca:.4f}")

    if cscg_pca32_cka < utr_cka * 0.5:
        print(f"\n  >> CKA advantage PERSISTS after PCA control (UTR > 2x CSCG_PCA32)")
        print(f"     → Difference is NOT merely representation format")
    else:
        print(f"\n  >> CKA advantage REDUCED after PCA control")
        print(f"     → Representation format contributes to the difference")

    elapsed = time.time() - t0
    print(f"\n  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print("=" * 70)


if __name__ == "__main__":
    main()

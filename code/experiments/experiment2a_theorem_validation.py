#!/usr/bin/env python3
"""
Experiment 2A: Theorem 1 — SNR Capacity Bound Validation.

Theorem 1 (UTR superposition coding):
  h = sum_k w_k * phi(e_k),   phi: R^L -> C^D (RFF map)

  Decoded SNR is bounded by D / N_eff, where N_eff = 1 / sum_k w_k^2
  is the effective number of superposed clones.

This script:
  1. Generates RFF codebooks with controlled clone embedding geometry
  2. Computes three SNR columns per (N_s, D, distribution):
     - Conservative lower bound (Theorem 1 formula)
     - Gram-based tight estimate (using actual codebook statistics)
     - Measured SNR (numerical simulation)
  3. Produces the SNR vs D figure showing theoretical predictions matched
     by numerical measurements.

Key upgrade over previous version:
  - N_s extended to 64 (per revised plan)
  - Peaked Dirichlet weights added (beyond uniform)
  - Output integrated into outputs/experiment2_theorem/
  - Pub-quality figure with Nature-style formatting
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

# ── Constants ────────────────────────────────────────────────────
EPS = 1e-12

PAL = {
    "blue_main": "#0F4D92",
    "red_strong": "#B64342",
    "green": "#2E7D32",
    "orange": "#E67E22",
    "neutral_dark": "#4D4D4D",
    "neutral_mid": "#767676",
    "neutral_light": "#D8D8D8",
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})


@dataclass
class Config:
    seed: int = 42
    latent_dim: int = 8
    lengthscale: float = 1.0
    embedding_scale: float = 3.0
    ridge_lambda: float = 1e-3
    n_codebooks: int = 10
    n_beliefs_per_codebook: int = 50
    n_eff_values: Tuple[int, ...] = (4, 8, 16, 32, 64)
    d_values: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
    embed_conditions: Tuple[Tuple[str, float], ...] = (
        ("near_orthogonal", 3.0),
        ("correlated", 1.0),
    )


# ══════════════════════════════════════════════════════════════════
# RFF generation
# ══════════════════════════════════════════════════════════════════

def make_rff(rng, n_s, D, latent_dim, lengthscale, embedding_scale):
    """Generate RFF codes for N_s clone vectors."""
    emb = rng.normal(0.0, embedding_scale, size=(n_s, latent_dim))
    omega = rng.normal(0.0, 1.0 / lengthscale, size=(D, latent_dim))
    phase = emb @ omega.T
    phi = np.exp(1j * phase) / math.sqrt(D)
    gram = phi.conj() @ phi.T
    return phi, gram, emb


def min_pairwise_dist(embeddings):
    """Minimum L2 distance among embedding vectors."""
    n = len(embeddings)
    d_min = np.inf
    for i in range(n - 1):
        diff = embeddings[i] - embeddings[i+1:]
        if len(diff) == 0:
            continue
        d = np.sqrt(np.sum(diff**2, axis=1)).min()
        if d < d_min:
            d_min = d
    return float(d_min) if np.isfinite(d_min) else 0.0


# ══════════════════════════════════════════════════════════════════
# SNR computation
# ══════════════════════════════════════════════════════════════════

def compute_snr(gram, phi, weights, D, sigma, delta):
    """Three SNR estimates for a single codebook + weight vector.

    Theory
    ------
    Encoding:  h = Σ_k w_k · φ_k      (D-dim complex superposition)
    Decoding:  s_j = φ_j^H · h = w_j + Σ_{k≠j} w_k · G[j,k]
               where G[j,k] = φ_j^H · φ_k  (Gram off-diagonal)

    Signal power:     |w_j|²            (φ_j^H · φ_j = 1)
    Interference:     s_j − w_j = Σ_{k≠j} w_k · G[j,k]

    Three estimates form a gradient from conservative → tight:
      1. Conservative bound (Theorem 1): replaces G[j,k] by exp(-σ²δ²) upper bound
      2. Gram estimate:                  replaces G[j,k] by √ρ²_avg (mean power)
      3. Measured:                       uses actual G[j,k] values (includes cross-terms)

    Returns (snr_conservative_db, snr_gram_db, snr_measured_db, rho2_avg)
    """
    K = gram.shape[0]
    off_mask = ~np.eye(K, dtype=bool)
    gram_re = np.real(gram)
    rho2 = float(np.mean(gram_re[off_mask] ** 2))

    j_star = np.argmax(weights)
    w_j_sq = float(weights[j_star] ** 2)
    sum_other_sq = float(np.sum(weights ** 2)) - w_j_sq

    if sum_other_sq < EPS:
        return (60.0, 60.0, 60.0, rho2)  # effectively infinite SNR

    # ── 1. Conservative bound (Theorem 1) ──
    # Uses exp(-σ²δ²) as worst-case off-diagonal magnitude
    corr_factor = 1.0 + (D - 1) * math.exp(-sigma**2 * delta**2)
    snr_conserv = D * w_j_sq / (sum_other_sq * max(corr_factor, 1.0))

    # ── 2. Gram estimate (mean off-diagonal power) ──
    # Replaces exp(-σ²δ²) with actual average ρ²_avg
    # SNR_j ≈ |w_j|² / (Σ_{k≠j} |w_k|² · ρ²_avg)
    snr_gram_est = w_j_sq / max(sum_other_sq * rho2, EPS)

    # ── 3. Measured (exact encode → decode simulation) ──
    # Full encode-decode cycle using actual Gram matrix entries
    # s_j = w_j + Σ_{k≠j} w_k · G[j,k]   (complex)
    # noise_j = s_j - w_j = Σ_{k≠j} w_k · G[j,k]
    # SNR_j = |w_j|² / |noise_j|²
    # Weighted average: SNR = Σ_j w_j · SNR_j
    #
    # This captures cross-terms (Σ_{k≠l} w_k w_l G[j,k] G*[j,l])
    # that the Gram estimate misses, giving the truest SNR.

    # Compute decoded scores via actual RFF vectors
    h = weights @ phi                       # (D,) complex superposition
    scores = phi.conj() @ h                 # (K,) complex: s_j = φ_j^H · h

    snr_meas_weighted = 0.0
    for j in range(K):
        interference = scores[j] - weights[j]   # s_j - w_j (complex)
        noise_power = float(np.abs(interference) ** 2)
        if noise_power > EPS:
            snr_j = float(weights[j] ** 2) / noise_power
            snr_meas_weighted += float(weights[j]) * snr_j

    snr_meas = snr_meas_weighted

    snr_c_db = 10 * math.log10(max(snr_conserv, EPS))
    snr_g_db = 10 * math.log10(max(snr_gram_est, EPS))
    snr_m_db = 10 * math.log10(max(snr_meas, EPS))

    return snr_c_db, snr_g_db, snr_m_db, rho2


def generate_weights(N_s, alpha, rng):
    """Generate belief weight vectors.
    
    alpha='uniform': w_k = 1/N_s
    alpha='peaked': Dirichlet(alpha_vec) where alpha_vec = {1, 1, ..., 10} 
                   creating one dominant component.
    """
    if alpha == "uniform":
        return np.ones(N_s) / N_s
    elif alpha == "peaked":
        # One component 10x more concentrated
        a_vec = np.ones(N_s); a_vec[-1] = 10.0
        return rng.dirichlet(a_vec)
    else:
        raise ValueError(alpha)


# ══════════════════════════════════════════════════════════════════
# Main experiment
# ══════════════════════════════════════════════════════════════════

def run(cfg: Config, outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    sigma = 1.0 / cfg.lengthscale
    rows = []

    print("\n" + "=" * 70)
    print("Experiment 2A: Theorem 1 SNR Validation")
    print("=" * 70)
    print(f"  N_s: {cfg.n_eff_values}")
    print(f"  D:   {cfg.d_values}")
    print(f"  Codebooks: {cfg.n_codebooks} × {len(cfg.embed_conditions)} conditions")
    print(f"  Weight distributions: uniform, peaked_dirichlet")

    weight_types = ["uniform", "peaked"]

    for cond_name, emb_scale in cfg.embed_conditions:
        print(f"\n  Condition: {cond_name} (emb_scale={emb_scale})")
        for cb_idx in range(cfg.n_codebooks):
            seed = cfg.seed * 1000 + cb_idx * 97
            rng = np.random.default_rng(seed)

            for N_s in cfg.n_eff_values:
                # Generate ONE codebook per (condition, cb, N_s) combo
                # (phi depends on all 3)
                for D in cfg.d_values:
                    if D < N_s:
                        continue

                    phi, gram, emb = make_rff(
                        rng, N_s, D, cfg.latent_dim,
                        cfg.lengthscale, emb_scale
                    )
                    delta = min_pairwise_dist(emb)

                    for wt_type in weight_types:
                        if wt_type == "peaked" and N_s == 1:
                            continue

                        # Average over multiple belief samples
                        snr_c_vals = []; snr_g_vals = []; snr_m_vals = []
                        rho2_vals = []

                        for _ in range(cfg.n_beliefs_per_codebook):
                            w = generate_weights(N_s, wt_type, rng)
                            snr_c, snr_g, snr_m, rho2 = compute_snr(
                                gram, phi, w, D, sigma, delta
                            )
                            if math.isfinite(snr_c):
                                snr_c_vals.append(snr_c)
                                snr_g_vals.append(snr_g)
                                snr_m_vals.append(snr_m)
                                rho2_vals.append(rho2)

                        if not snr_c_vals:
                            continue

                        rows.append({
                            "condition": cond_name,
                            "weight_type": wt_type,
                            "N_s": N_s,
                            "D": D,
                            "D_over_N_s": D / N_s,
                            "sigma": sigma,
                            "delta": delta,
                            "sigma2_delta2": sigma**2 * delta**2,
                            "rho2_avg_mean": np.mean(rho2_vals),
                            "rho2_avg_std": np.std(rho2_vals),
                            "snr_conservative_db": np.mean(snr_c_vals),
                            "snr_conservative_std": np.std(snr_c_vals),
                            "snr_gram_db": np.mean(snr_g_vals),
                            "snr_gram_std": np.std(snr_g_vals),
                            "snr_measured_db": np.mean(snr_m_vals),
                            "snr_measured_std": np.std(snr_m_vals),
                            "dev_gram_db": np.mean(np.array(snr_m_vals) - np.array(snr_g_vals)),
                        })

    results = pd.DataFrame(rows)
    results.to_csv(outdir / "theorem1_results.csv", index=False)
    print(f"\n  {len(results)} data points saved")

    # ── Summary groupby ──
    summary = results.groupby(
        ["condition", "weight_type", "N_s", "D"], as_index=False
    ).agg({
        "snr_conservative_db": "mean",
        "snr_gram_db": "mean",
        "snr_measured_db": "mean",
        "dev_gram_db": "mean",
        "rho2_avg_mean": "mean",
        "D_over_N_s": "first",
    })

    # Print headline table
    print("\n" + "-" * 90)
    print(f"{'Condition':<18} {'Wt':<8} {'N_s':>4} {'D':>5} {'D/Ns':>7} "
          f"{'bound(dB)':>9} {'gram(dB)':>9} {'meas(dB)':>9} {'dev(dB)':>8}")
    print("-" * 90)

    for _, r in summary.iterrows():
        print(f"{r['condition']:<18} {r['weight_type']:<8} {int(r['N_s']):>4} {int(r['D']):>5} "
              f"{r['D_over_N_s']:>7.2f} {r['snr_conservative_db']:>9.2f} "
              f"{r['snr_gram_db']:>9.2f} {r['snr_measured_db']:>9.2f} "
              f"{r['dev_gram_db']:>8.3f}")

    # ── Figure ──
    print("\n  Generating figure...")
    make_figure(summary, results, outdir, cfg)

    # ── Metadata ──
    with open(outdir / "theorem1_metadata.json", "w") as f:
        json.dump({"config": {k: list(v) if isinstance(v, tuple) else v
                               for k, v in asdict(cfg).items()},
                    "n_data_points": len(results),
                    "n_summary_rows": len(summary)}, f, indent=2)

    print(f"\n  Done. Outputs in {outdir}")


# ══════════════════════════════════════════════════════════════════
# Figure
# ══════════════════════════════════════════════════════════════════

def make_figure(summary, results, outdir, cfg):
    """Nature-optimized 3-panel figure for Theorem 1 validation."""
    sub = summary[summary["weight_type"] == "uniform"].copy()

    # Nature palette: colourblind-safe, high contrast
    ns_colors = {
        4:  "#0072B2",   # blue
        8:  "#009E73",   # bluish-green
        16: "#E69F00",   # orange
        32: "#D55E00",   # vermillion
        64: "#CC79A7",   # reddish-purple
    }
    ns_markers = {4: "o", 8: "s", 16: "D", 32: "^", 64: "v"}

    # Nature single-column: 89 mm ≈ 3.5 in per panel region
    # We use 3 panels → full-page width 180 mm ≈ 7.1 in
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6),
                              gridspec_kw={"wspace": 0.42, "left": 0.07, "right": 0.97,
                                           "top": 0.85, "bottom": 0.22})

    # --- Panel A: near_orthogonal ---
    ax = axes[0]
    sub_no = sub[sub["condition"] == "near_orthogonal"]
    for N_s in sorted(sub_no["N_s"].unique()):
        ss = sub_no[sub_no["N_s"] == N_s].sort_values("D")
        ax.plot(ss["D"], ss["snr_measured_db"], marker=ns_markers[N_s], color=ns_colors[N_s],
                markersize=4.2, lw=1.2, markeredgewidth=0.5, markeredgecolor="white")
        ax.plot(ss["D"], ss["snr_gram_db"], "--", color=ns_colors[N_s], lw=0.6, alpha=0.45)
    # D/N_s=1 reference
    d_ref = np.array(cfg.d_values, dtype=float)
    ax.plot(d_ref, 10*np.log10(d_ref / 4), ":", color="#666666", lw=0.7, alpha=0.5)
    ax.set_xlabel("RFF dimension D", fontsize=8, labelpad=2)
    ax.set_ylabel("Decoded SNR (dB)", fontsize=8, labelpad=2)
    ax.set_title("a  Near-orthogonal clones", fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax.set_xscale("log", base=2); ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(bottom=-2, top=32); ax.set_yticks([0, 10, 20, 30])
    ax.tick_params(labelsize=7, pad=2); ax.grid(True, alpha=0.15, lw=0.4)
    # Compact legend
    handles = [mlines.Line2D([], [], color=ns_colors[ns], marker=ns_markers[ns],
                              markersize=4, lw=1.2, label=f"N_s={ns}")
               for ns in sorted(sub_no["N_s"].unique())]
    handles += [mlines.Line2D([], [], color="gray", linestyle="--", lw=1, label="Gram est."),
                mlines.Line2D([], [], color="gray", linestyle=":", lw=1, label="D/N_s=1")]
    ax.legend(handles=handles, fontsize=5.5, ncol=2, loc="upper left",
              handlelength=1.2, columnspacing=0.6, handletextpad=0.4)

    # --- Panel B: correlated ---
    ax = axes[1]
    sub_corr = sub[sub["condition"] == "correlated"]
    for N_s in sorted(sub_corr["N_s"].unique()):
        ss = sub_corr[sub_corr["N_s"] == N_s].sort_values("D")
        ax.plot(ss["D"], ss["snr_measured_db"], marker=ns_markers[N_s], color=ns_colors[N_s],
                markersize=4.2, lw=1.2, markeredgewidth=0.5, markeredgecolor="white")
        ax.plot(ss["D"], ss["snr_gram_db"], "--", color=ns_colors[N_s], lw=0.6, alpha=0.45)
    ax.plot(d_ref, 10*np.log10(d_ref / 4), ":", color="#666666", lw=0.7, alpha=0.5)
    ax.set_xlabel("RFF dimension D", fontsize=8, labelpad=2)
    ax.set_ylabel("Decoded SNR (dB)", fontsize=8, labelpad=2)
    ax.set_title("b  Correlated clones", fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax.set_xscale("log", base=2); ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(bottom=-2, top=32); ax.set_yticks([0, 10, 20, 30])
    ax.tick_params(labelsize=7, pad=2); ax.grid(True, alpha=0.15, lw=0.4)

    # --- Panel C: Gram deviation ---
    ax = axes[2]
    dev_data = results["dev_gram_db"].values
    dev_ok = dev_data[np.isfinite(dev_data)]
    ax.hist(dev_ok, bins=35, color=PAL["blue_main"], alpha=0.75, edgecolor="white", lw=0.3)
    ax.axvline(0, color=PAL["red_strong"], linestyle="--", lw=0.9, alpha=0.7)
    ax.axvline(np.mean(dev_ok), color=PAL["neutral_dark"], linestyle="-", lw=0.9,
               label=f"Mean = {np.mean(dev_ok):+.2f} dB")
    ax.set_xlabel("SNR deviation (meas. − Gram) [dB]", fontsize=8, labelpad=2)
    ax.set_ylabel("Count", fontsize=8, labelpad=2)
    ax.set_title(f"c  Gram estimate accuracy  (σ = {np.std(dev_ok):.2f} dB)",
                 fontsize=8.5, fontweight="bold", loc="left", pad=4)
    ax.legend(fontsize=6, loc="upper right", handlelength=1.2)
    ax.tick_params(labelsize=7, pad=2)
    ax.axvspan(-0.3, 0.3, color=PAL["green"], alpha=0.06)

    # Suptitle + footer
    fig.suptitle("Theorem 1 — SNR capacity of RFF superposition coding",
                 fontsize=9.5, fontweight="bold", x=0.5, y=0.98)
    fig.text(0.5, 0.005,
             f"L = {cfg.latent_dim}  |  σ = {1/cfg.lengthscale}  |  "
             f"embed σ = {cfg.embedding_scale}  |  "
             f"{cfg.n_codebooks} codebooks × {cfg.n_beliefs_per_codebook} beliefs  |  "
             f"solid = measured  ·  dashed = Gram estimate",
             ha="center", fontsize=5.5, color=PAL["neutral_mid"], style="italic")

    for fmt, dpi in [("png", 600), ("pdf", None), ("svg", None)]:
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if dpi: kwargs["dpi"] = dpi
        fig.savefig(outdir / f"fig_theorem1_snr.{fmt}", **kwargs)

    plt.close(fig)
    print(f"    Figure saved to: {outdir}")


# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Experiment 2A: Theorem 1 Validation")
    ap.add_argument("--outdir", default="outputs/experiment2_theorem")
    ap.add_argument("--n-codebooks", type=int, default=10)
    ap.add_argument("--n-beliefs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config(
        n_codebooks=args.n_codebooks,
        n_beliefs_per_codebook=args.n_beliefs,
        seed=args.seed,
    )
    run(cfg, Path(args.outdir))

#!/usr/bin/env python3
"""Experiment 2B: Compression baseline comparison.

Compares all compression methods on CSCG belief recovery:
  UTR (static), PCA-obs, Gaussian-obs, PCA (global), Gaussian (global),
  SparseRP, SVD, and SR.

Runs on Wall Maze, Open Grid, and Two Corridors (K=8) and sweeps D ∈ {4,8,16,32,64,128}.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utr_core.environment import (
    GridEnv,
    generate_dataset,
    make_wall_aliased_maze,
    make_open_aliased_grid,
    make_two_corridor_maze,
)
from utr_core.cscg import (
    ActionClonedHMM,
    clone_position_map,
    evaluate_cscg,
    train_cscg_model,
)
from utr_core.rff import RFFCodebook
from utr_core.metrics import compute_recovery_metrics, normalize_rows, normalize_vec
from utr_core.utr_loop import explicit_filter_batch

from baselines.compressors import (
    GaussianProjection,
    ObsConditionedGaussian,
    ObsConditionedPCA,
    PCACompressor,
    SparseRandomProjection,
    SVDCompressor,
)
from baselines.sr_baseline import SRBaseline


# ------------------------------------------------------------------
# Config
# ------------------------------------------------------------------

D_VALUES = [4, 8, 16, 32, 64, 128]
CODEBOOK_SEEDS = [101, 202, 303]
COMPRESSOR_SEEDS = [0, 1, 2]


# ------------------------------------------------------------------
# Eval helpers
# ------------------------------------------------------------------


def eval_rff(
    cb: RFFCodebook,
    obs: np.ndarray,
    B_ref: np.ndarray,
) -> dict:
    """Evaluate RFF codebook on belief recovery."""
    N, T, K = B_ref.shape
    all_true = []
    all_rec = []
    for t in range(T):
        h = cb.encode(obs[:, t], B_ref[:, t])
        b_hat = cb.decode(obs[:, t], h, method="gram_ridge")
        all_true.append(B_ref[:, t])
        all_rec.append(b_hat)
    true_arr = np.concatenate(all_true, axis=0)
    rec_arr = np.concatenate(all_rec, axis=0)
    return compute_recovery_metrics(true_arr, rec_arr)


def eval_compressor_obs(
    comp,
    obs: np.ndarray,
    B_ref: np.ndarray,
) -> dict:
    """Evaluate an observation-conditioned compressor."""
    N, T, K = B_ref.shape
    all_true = []
    all_rec = []
    for t in range(T):
        b_hat = np.zeros((N, K), dtype=np.float64)
        for i in range(N):
            h = comp.encode(B_ref[i, t], obs[i, t])
            b_hat[i] = comp.decode(h, obs[i, t])
        all_true.append(B_ref[:, t])
        all_rec.append(b_hat)
    true_arr = np.concatenate(all_true, axis=0)
    rec_arr = np.concatenate(all_rec, axis=0)
    return compute_recovery_metrics(true_arr, rec_arr)


def eval_compressor_global(
    comp,
    obs: np.ndarray,
    B_ref: np.ndarray,
    O: int = 8,
) -> dict:
    """Evaluate a global (non-obs-conditioned) compressor on flat beliefs.

    Constructs the full O×K belief vector per step and evaluates
    encode→decode fidelity.  Global methods do NOT receive observation id,
    making this a harder task than observation-conditioned methods.
    """
    N, T, K = B_ref.shape
    N_full = O * K

    all_true_full = []
    all_rec_full = []
    for i in range(N):
        for t in range(T):
            b_full = np.zeros(N_full, dtype=np.float64)
            start = int(obs[i, t]) * K
            b_full[start : start + K] = B_ref[i, t]

            h = comp.encode(b_full)
            b_hat_full = comp.decode(h)
            all_true_full.append(b_full)
            all_rec_full.append(b_hat_full)

    true_arr = np.array(all_true_full)
    rec_arr = np.array(all_rec_full)
    return compute_recovery_metrics(true_arr, rec_arr)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="outputs/experiment2b")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--env", default="all",
                        choices=["wall", "open", "corridor", "all"])
    parser.add_argument("--train-n", type=int, default=180)
    parser.add_argument("--test-n", type=int, default=50)
    parser.add_argument("--length", type=int, default=90)
    parser.add_argument("--n-iter", type=int, default=45)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ENV_BUILDERS = {
        "wall": ("wall_aliased_maze", make_wall_aliased_maze),
        "open": ("open_aliased_grid", lambda: make_open_aliased_grid(seed=0)),
        "corridor": ("two_corridor_alias", make_two_corridor_maze),
    }
    env_keys = list(ENV_BUILDERS) if args.env == "all" else [args.env]

    all_rows = []

    for env_key in env_keys:
        env_name, env_builder = ENV_BUILDERS[env_key]
        print(f"\n{'='*70}")
        print(f"Training CSCG ({env_name}, K=8)...")
        print(f"{'='*70}")

        env = env_builder()
        model, mapping, train_data, test_data, history, _ = train_cscg_model(
            env, train_n=args.train_n, test_n=args.test_n,
            length=args.length, n_iter=args.n_iter, restarts=1,
            seed=args.seed, clone_override=8,
        )

        obs = np.stack([d[0] for d in test_data], axis=0)
        actions = np.stack([d[1] for d in test_data], axis=0)
        states = np.stack([d[2] for d in test_data], axis=0)
        B_ref = explicit_filter_batch(model, obs, actions)

        train_eval = evaluate_cscg(model, train_data, mapping, env)
        test_eval = evaluate_cscg(model, test_data, mapping, env)
        print(f"CSCG baseline: train={train_eval['position_accuracy']:.3f}, "
              f"test={test_eval['position_accuracy']:.3f}")

        O, K = env.n_obs, model.K
        N_full = O * K
        print(f"  O={O}, K={K}, N_full={N_full}")

        # ---- Run all methods for this env ----
        for D in D_VALUES:
            print(f"  D={D}: ", end="", flush=True)

            # UTR static (multiple codebook seeds)
            for cb_seed in CODEBOOK_SEEDS:
                cb = RFFCodebook(O, K, D=D, seed=cb_seed)
                metrics = eval_rff(cb, obs, B_ref)
                mean_off, max_off = cb.get_offdiag_stats()
                row = {"env": env_name, "method": "UTR (static)", "D": D,
                       "seed": cb_seed,
                       "mean_offdiag": mean_off, "max_offdiag": max_off}
                row.update({k: float(v) for k, v in metrics.items()})
                all_rows.append(row)

            # PCA-obs
            pca_obs = ObsConditionedPCA(D=D, n_obs=O, K=K)
            pca_obs.fit_on_beliefs(B_ref, obs)
            metrics = eval_compressor_obs(pca_obs, obs, B_ref)
            row = {"env": env_name, "method": "PCA-obs", "D": D, "seed": 0}
            row.update({k: float(v) for k, v in metrics.items()})
            all_rows.append(row)

            # Gaussian-obs (multiple seeds)
            for seed in COMPRESSOR_SEEDS:
                gauss_obs = ObsConditionedGaussian(D=D, seed=seed, n_obs=O, K=K)
                gauss_obs.fit(None, None)
                metrics = eval_compressor_obs(gauss_obs, obs, B_ref)
                row = {"env": env_name, "method": "Gaussian-obs", "D": D, "seed": seed}
                row.update({k: float(v) for k, v in metrics.items()})
                all_rows.append(row)

            # PCA (global) – flatten beliefs to O×K
            B_global = np.zeros((B_ref.shape[0] * B_ref.shape[1], N_full), dtype=np.float64)
            idx = 0
            for i in range(B_ref.shape[0]):
                for t in range(B_ref.shape[1]):
                    B_global[idx, int(obs[i, t]) * K : int(obs[i, t]) * K + K] = B_ref[i, t]
                    idx += 1

            pca = PCACompressor(D=D)
            pca.fit_on_beliefs(B_global)
            metrics = eval_compressor_global(pca, obs, B_ref, O=O)
            row = {"env": env_name, "method": "PCA", "D": D, "seed": 0}
            row.update({k: float(v) for k, v in metrics.items()})
            all_rows.append(row)

            # Gaussian (global, multiple seeds)
            for seed in COMPRESSOR_SEEDS:
                gauss = GaussianProjection(D=D, seed=seed, n_full=N_full)
                gauss.fit(None, None)
                metrics = eval_compressor_global(gauss, obs, B_ref, O=O)
                row = {"env": env_name, "method": "Gaussian", "D": D, "seed": seed}
                row.update({k: float(v) for k, v in metrics.items()})
                all_rows.append(row)

            # SparseRP (multiple seeds)
            for seed in COMPRESSOR_SEEDS:
                srp = SparseRandomProjection(D=D, seed=seed, n_full=N_full)
                srp.fit(None, None)
                metrics = eval_compressor_global(srp, obs, B_ref, O=O)
                row = {"env": env_name, "method": "SparseRP", "D": D, "seed": seed}
                row.update({k: float(v) for k, v in metrics.items()})
                all_rows.append(row)

            # SVD
            svd = SVDCompressor(D=D)
            svd.fit_on_transition(model.T)
            metrics = eval_compressor_global(svd, obs, B_ref, O=O)
            row = {"env": env_name, "method": "SVD", "D": D, "seed": 0}
            row.update({k: float(v) for k, v in metrics.items()})
            all_rows.append(row)

            print(f"UTR-TV={all_rows[-7]['tv']:.4f}", flush=True)

        # SR (trained on same data, evaluated at multiple D)
        print(f"  SR baseline...", end="", flush=True)
        sr = SRBaseline(D=128, gamma=0.9, seed=args.seed)
        sr.fit_with_cscg(model, train_data)
        U_full, S_full, _ = np.linalg.svd(sr.M_, full_matrices=False)
        for D in D_VALUES:
            sr.D = D
            sr.U_ = U_full[:, :D]
            sr.S_ = S_full[:D]
            all_true_sr, all_rec_sr = [], []
            N_seq, T = obs.shape
            for i in range(N_seq):
                for t in range(T):
                    h = sr.encode(B_ref[i, t], obs[i, t])
                    b_hat = sr.decode(h, obs[i, t])
                    all_true_sr.append(B_ref[i, t])
                    all_rec_sr.append(b_hat)
            true_sr = np.concatenate(all_true_sr, axis=0)
            rec_sr = np.concatenate(all_rec_sr, axis=0)
            metrics = compute_recovery_metrics(true_sr, rec_sr)
            row = {"env": env_name, "method": "SR", "D": D, "seed": 0}
            row.update({k: float(v) for k, v in metrics.items()})
            all_rows.append(row)
        print(f" done")

    # ---- Save & summarize ----
    df = pd.DataFrame(all_rows)
    df.to_csv(outdir / "experiment2b_results.csv", index=False)

    summary = df.groupby(["env", "method", "D"])[
        ["tv", "kl", "cosine", "clone_top1_agreement"]
    ].mean().reset_index()
    summary.to_csv(outdir / "experiment2b_summary.csv", index=False)

    for env_name in sorted(df["env"].unique()):
        env_rows = df[df["env"] == env_name]
        print(f"\n{'='*80}")
        print(f"HEADLINE: {env_name}")
        print(f"{'='*80}")
        for D in [16, 32, 64]:
            print(f"\n  D={D}:")
            dv = env_rows[env_rows["D"] == D].groupby("method")[
                ["tv", "cosine", "clone_top1_agreement"]
            ].mean().sort_values("cosine", ascending=False)
            for method, row in dv.iterrows():
                bar = "█" * int(row["cosine"] * 40)
                print(f"    {method:<15s}  cos={row['cosine']:.4f}  "
                      f"TV={row['tv']:.4f}  top1={row['clone_top1_agreement']:.3f}  {bar}")

    print(f"\nResults saved to: {outdir}")


if __name__ == "__main__":
    main()

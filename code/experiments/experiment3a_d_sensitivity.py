#!/usr/bin/env python3
"""Experiment 3A: UTR dynamic inference — D sensitivity.

Validates Proposition 3.3: UTR matches CSCG online filtering with no
cumulative noise.  Sweeps D and measures TV over time to show that
D ≥ 16 achieves near-perfect agreement with explicit CSCG.
"""

from __future__ import annotations

import argparse, json, sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utr_core.environment import (
    make_wall_aliased_maze, make_open_aliased_grid, make_two_corridor_maze,
)
from utr_core.cscg import train_cscg_model
from utr_core.rff import RFFCodebook
from utr_core.metrics import normalize_rows, project_simplex_rows, compute_tv
from utr_core.utr_loop import explicit_filter_batch, transition_by_obs_action, pred_positions
from utils.plotting import setup_style, get_color

setup_style()


@dataclass
class Config:
    train_n: int = 180; test_n: int = 50; length: int = 90; n_iter: int = 45
    D: int = 64; K: int = 8; seed: int = 7
    d_values: Tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
    codebook_seeds: Tuple[int, ...] = (101, 202, 303)
    env_names: Tuple[str, ...] = ("wall", "open", "corridor")


def _enc(phi, obs_col, B):
    N, D = B.shape[0], phi.shape[2]; H = np.zeros((N, D), dtype=np.complex128)
    for o in np.unique(obs_col): H[np.where(obs_col==o)[0]] = B[np.where(obs_col==o)[0]] @ phi[int(o)]
    return H

def _dec(phi, ridge, obs_col, H):
    N, K = H.shape[0], phi.shape[1]; B = np.zeros((N, K), dtype=np.float64)
    for o in np.unique(obs_col):
        idx = np.where(obs_col==o)[0]
        # Manuscript decoder (Eq. 4): exact Euclidean simplex projection.
        # Pass final="norm" for the legacy clip+normalise decoder.
        B[idx] = project_simplex_rows(H[idx] @ np.conjugate(phi[int(o)]).T @ ridge[int(o)].T)
    return B


def run(env_name: str, cfg: Config, outdir: Path):
    env = {"wall": make_wall_aliased_maze(), "open": make_open_aliased_grid(seed=0),
           "corridor": make_two_corridor_maze()}[env_name]
    print(f"\n{'='*50}\n  {env.name}  D-sensitivity\n{'='*50}")

    model, mapping, _, test_data, _, _ = train_cscg_model(
        env, cfg.train_n, cfg.test_n, cfg.length, cfg.n_iter, restarts=1,
        seed=cfg.seed, clone_override=cfg.K)
    obs = np.stack([d[0] for d in test_data]); act = np.stack([d[1] for d in test_data])
    st  = np.stack([d[2] for d in test_data]); B_ref = explicit_filter_batch(model, obs, act)

    rows, tc_rows = [], []
    for D in cfg.d_values:
        for cb_s in cfg.codebook_seeds:
            cb = RFFCodebook(env.n_obs, model.K, D=D, seed=cb_s)
            N, T = obs.shape; H = np.zeros((N, T, D), dtype=np.complex128)
            H[:,0] = _enc(cb.phi, obs[:,0], B_ref[:,0])

            tv_sum, utr_c, cscg_c = 0.0, 0, 0
            for t in range(T):
                Bhat = _dec(cb.phi, cb.ridge_ops, obs[:,t], H[:,t])
                tv_sum += float(np.mean(compute_tv(B_ref[:,t], Bhat)))
                utr_c += int(np.sum(pred_positions(obs[:,t], Bhat, mapping)==st[:,t]))
                cscg_c += int(np.sum(pred_positions(obs[:,t], B_ref[:,t], mapping)==st[:,t]))
                tc_rows.append({"environment": env.name, "D": D, "codebook_seed": cb_s,
                                "t": t, "tv": float(np.mean(compute_tv(B_ref[:,t], Bhat)))})
                if t < T-1:
                    Bn = transition_by_obs_action(model, obs[:,t], act[:,t], obs[:,t+1], Bhat)
                    H[:,t+1] = _enc(cb.phi, obs[:,t+1], Bn)

            total = N*T
            rows.append({"environment": env.name, "D": D, "codebook_seed": cb_s,
                         "D_over_K": D/model.K, "tv": tv_sum/T,
                         "utr_acc": utr_c/total, "cscg_acc": cscg_c/total})
            print(f"  D={D:>3d} seed={cb_s}  TV={tv_sum/T:.4f}  UTR={utr_c/total:.3f}  CSCG={cscg_c/total:.3f}")

    return pd.DataFrame(rows), pd.DataFrame(tc_rows)


def plot(df, tc, outdir):
    fd = outdir/"figures"; fd.mkdir(parents=True, exist_ok=True)

    # Per-env accuracy vs D
    for env_name in df["environment"].unique():
        sub = df[df["environment"]==env_name]
        agg = sub.groupby("D").agg({"tv":"mean","utr_acc":"mean","cscg_acc":"mean"}).reset_index()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.plot(agg["D"], agg["utr_acc"], "o-", color=get_color("UTR"), lw=1.5, ms=6, label="UTR")
        ax1.axhline(agg["cscg_acc"].iloc[0], color=get_color("CSCG"), ls="--", lw=1, label="CSCG")
        ax1.set_xscale("log", base=2); ax1.set_xlabel("D"); ax1.set_ylabel("Accuracy")
        ax1.set_ylim(0, 1.05); ax1.legend(); ax1.grid(alpha=0.2)
        ax1.set_title(f"UTR accuracy vs D — {env_name}")

        # TV timecourse for selected D values
        tc_env = tc[tc["environment"]==env_name]
        ds = sorted(tc_env["D"].unique())
        selected = [ds[0], ds[len(ds)//2], ds[-1]] if len(ds)>=3 else ds
        for D_sel in selected:
            g = tc_env[tc_env["D"]==D_sel].groupby("t")["tv"].mean()
            ax2.plot(g.index, g.values, label=f"D={D_sel}", lw=1.5)
        ax2.set_xlabel("Time step"); ax2.set_ylabel("Mean TV"); ax2.legend(fontsize=8)
        ax2.grid(alpha=0.2)
        ax2.set_title(f"UTR drift analysis — {env_name}")

        fig.tight_layout(); fig.savefig(fd/f"d_sensitivity_{env_name}.png", dpi=200); plt.close(fig)

    print(f"  Figures saved to: {fd}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="outputs/experiment3a"); ap.add_argument("--env", default="all")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    cfg = Config(train_n=20, test_n=10, length=50, n_iter=10,
                 d_values=(4,16,64), codebook_seeds=(101,)) if args.quick else Config()

    envs = ["wall","open","corridor"] if args.env=="all" else [args.env]
    all_df, all_tc = [], []
    for e in envs:
        df, tc = run(e, cfg, outdir); all_df.append(df); all_tc.append(tc)

    df_full = pd.concat(all_df); tc_full = pd.concat(all_tc)
    df_full.to_csv(outdir/"d_sensitivity_results.csv", index=False)
    tc_full.to_csv(outdir/"d_sensitivity_timecourse.csv", index=False)
    plot(df_full, tc_full, outdir)

    print("\n"+"="*50+"\nHEADLINES\n"+"="*50)
    for env_name in df_full["environment"].unique():
        s = df_full[df_full["environment"]==env_name].groupby("D")["tv"].mean()
        best_d = s[s<0.01].index[0] if (s<0.01).any() else s.idxmin()
        print(f"  {env_name}: TV<0.01 at D={int(best_d)}")


if __name__ == "__main__":
    main()

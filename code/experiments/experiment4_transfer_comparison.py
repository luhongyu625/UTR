#!/usr/bin/env python3
"""Experiment 4: Global transfer infeasibility + all baselines.

Tests Proposition 3.1': a single global matrix cannot faithfully represent
CSCG block transition dynamics when D < N_states.

Methods:
  1. CSCG (explicit)       — oracle upper bound
  2. UTR                    — Unbind → CSCG block transfer → Rebind
  3. global_linear          — unconstrained D×D complex matrix
  4. global_unitary         — polar-projected unitary (validates Prop 3.1')
  5. elementwise            — per-dimension complex scaling
  6. SR (independent)       — SR over grid positions, no CSCG dependency
  7. Gaussian-obs           — obs-conditioned random projection
"""

from __future__ import annotations

import argparse, json, sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utr_core.environment import (
    GridEnv, generate_dataset,
    make_wall_aliased_maze, make_open_aliased_grid, make_two_corridor_maze,
)
from utr_core.cscg import ActionClonedHMM, clone_position_map, train_cscg_model
from utr_core.rff import RFFCodebook
from utr_core.metrics import normalize_rows, compute_tv
from utr_core.utr_loop import explicit_filter_batch, transition_by_obs_action, pred_positions
from baselines.compressors import ObsConditionedGaussian
from baselines.sr_baseline import SRBaseline
from utils.plotting import setup_style, get_color
from utils.seed_manager import CSCG_SEEDS

setup_style()

# ── Config ─────────────────────────────────────────────────

@dataclass
class Config:
    train_n: int = 180; test_n: int = 50; length: int = 90; n_iter: int = 45
    D: int = 64; K: int = 8
    seeds: Tuple[int, ...] = (7, 29, 71)


# ── Helpers ─────────────────────────────────────────────────

def _enc(phi, obs_col, beliefs):
    N, D = beliefs.shape[0], phi.shape[2]
    H = np.zeros((N, D), dtype=np.complex128)
    for o in np.unique(obs_col): H[np.where(obs_col == o)[0]] = beliefs[np.where(obs_col == o)[0]] @ phi[int(o)]
    return H

def _dec(phi, ridge, obs_col, H):
    N, K = H.shape[0], phi.shape[1]
    Bhat = np.zeros((N, K), dtype=np.float64)
    for o in np.unique(obs_col):
        idx = np.where(obs_col == o)[0]
        Bhat[idx] = normalize_rows(H[idx] @ np.conjugate(phi[int(o)]).T @ ridge[int(o)].T)
    return Bhat


# ── Transfer operators ─────────────────────────────────────

def learn_global_linear(obs, actions, phi, B_ref):
    N, T = obs.shape; D = phi.shape[2]; n_a = 4
    W = np.zeros((n_a, D, D), dtype=np.complex128)
    for a in range(n_a):
        X, Y = [], []
        for i in range(N):
            for t in range(T-1):
                if actions[i,t] != a: continue
                X.append(B_ref[i,t] @ phi[int(obs[i,t])])
                Y.append(B_ref[i,t+1] @ phi[int(obs[i,t+1])])
        W[a] = np.eye(D, dtype=np.complex128) if len(X) < D else np.linalg.lstsq(np.stack(X), np.stack(Y), rcond=None)[0]
    return W

def learn_global_unitary(W_lin):
    W_u = np.zeros_like(W_lin)
    for a in range(len(W_lin)): U, _, Vh = np.linalg.svd(W_lin[a], full_matrices=False); W_u[a] = U @ Vh
    return W_u

def learn_elementwise(obs, actions, phi, B_ref):
    N, T = obs.shape; D = phi.shape[2]; n_a = 4
    U = np.ones((n_a, D), dtype=np.complex128)
    for a in range(n_a):
        num = np.zeros(D, dtype=np.complex128); den = np.zeros(D, dtype=np.float64) + 1e-12
        for i in range(N):
            for t in range(T-1):
                if actions[i,t] != a: continue
                hc = B_ref[i,t] @ phi[int(obs[i,t])]; hn = B_ref[i,t+1] @ phi[int(obs[i,t+1])]
                num += np.conjugate(hc)*hn; den += np.abs(hc)**2
        U[a] = num/den
    return U


# ── Rollout evaluation ─────────────────────────────────────

def rollout_utr(model, obs, actions, states, B_ref, mapping, phi, ridge):
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128); H[:,0] = _enc(phi, obs[:,0], B_ref[:,0])
    tv_sum = 0.0; corr = 0
    for t in range(T):
        Bhat = _dec(phi, ridge, obs[:,t], H[:,t])
        tv_sum += float(np.mean(compute_tv(B_ref[:,t], Bhat)))
        corr += int(np.sum(pred_positions(obs[:,t], Bhat, mapping) == states[:,t]))
        if t < T-1: H[:,t+1] = _enc(phi, obs[:,t+1], transition_by_obs_action(model, obs[:,t], actions[:,t], obs[:,t+1], Bhat))
    return {"position_accuracy": corr/(N*T), "mean_tv": tv_sum/T}

def rollout_linear(name, W, obs, actions, states, B_ref, mapping, phi, ridge):
    """Rollout with linear W (matrix) or elementwise U (vector)."""
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128); H[:,0] = _enc(phi, obs[:,0], B_ref[:,0])
    corr = 0
    is_elem = (W.ndim == 2)  # (n_actions, D) → elementwise; (n_actions, D, D) → matrix
    for t in range(T):
        Bhat = _dec(phi, ridge, obs[:,t], H[:,t])
        corr += int(np.sum(pred_positions(obs[:,t], Bhat, mapping) == states[:,t]))
        if t < T-1:
            for a in np.unique(actions[:,t]):
                m = actions[:,t]==a
                H[m,t+1] = H[m,t] * W[int(a)] if is_elem else H[m,t] @ W[int(a)]
    return {"position_accuracy": corr/(N*T)}

def rollout_gaussian(go, model, obs, actions, states, B_ref, mapping):
    N, T = obs.shape
    h = np.array([go.encode(B_ref[i,0], int(obs[i,0])) for i in range(N)])
    corr = 0
    for t in range(T):
        for i in range(N):
            bh = go.decode(h[i], int(obs[i,t]))
            corr += int(pred_positions(np.array([obs[i,t]]), np.array([bh]), mapping)[0] == states[i,t])
        if t < T-1:
            for i in range(N):
                bn = normalize_rows(np.array([go.decode(h[i], int(obs[i,t]))]) @ model.T[actions[i,t], obs[i,t], :, obs[i,t+1], :])[0]
                h[i] = go.encode(bn, int(obs[i,t+1]))
    return {"position_accuracy": corr/(N*T)}

def rollout_sr(sr, test_data, env):
    r = sr.evaluate_independent(test_data, env)
    return {"position_accuracy": r.position_accuracy}


# ── Main ───────────────────────────────────────────────────

def run(env: GridEnv, cfg: Config):
    name = env.name; print(f"\n{'='*60}\nTransfer: {name}\n{'='*60}")
    rows = []

    for seed in cfg.seeds:
        print(f"\n  Seed {seed}:")
        model, mapping, train_data, test_data, _, _ = train_cscg_model(
            env, train_n=cfg.train_n, test_n=cfg.test_n, length=cfg.length,
            n_iter=cfg.n_iter, restarts=1, seed=seed, clone_override=cfg.K)
        obs = np.stack([d[0] for d in test_data]); act = np.stack([d[1] for d in test_data])
        stt = np.stack([d[2] for d in test_data]); B_ref = explicit_filter_batch(model, obs, act)
        cb = RFFCodebook(env.n_obs, model.K, D=cfg.D, seed=seed); phi, ridge = cb.phi, cb.ridge_ops

        # Learn operators
        W_lin = learn_global_linear(obs, act, phi, B_ref)
        W_uni = learn_global_unitary(W_lin)
        U_elem = learn_elementwise(obs, act, phi, B_ref)

        # SR (independent)
        sr = SRBaseline(D=cfg.D, gamma=0.9, seed=seed)
        sr.fit_independent(env, train_data)

        # Gaussian-obs
        go = ObsConditionedGaussian(D=cfg.D, seed=seed, n_obs=env.n_obs, K=model.K)
        go.fit(None, None)

        # CSCG oracle
        cscg_c = sum(int(np.sum(pred_positions(obs[:,t], B_ref[:,t], mapping)==stt[:,t])) for t in range(len(obs[0])))
        cscg_acc = cscg_c/(len(obs)*len(obs[0]))

        methods = {
            "CSCG": {"position_accuracy": cscg_acc, "mean_tv": 0.0},
            "UTR": rollout_utr(model, obs, act, stt, B_ref, mapping, phi, ridge),
            "global_linear": rollout_linear("global_linear", W_lin, obs, act, stt, B_ref, mapping, phi, ridge),
            "global_unitary": rollout_linear("global_unitary", W_uni, obs, act, stt, B_ref, mapping, phi, ridge),
            "elementwise": rollout_linear("elementwise", U_elem, obs, act, stt, B_ref, mapping, phi, ridge),
            "SR (indep)": rollout_sr(sr, test_data, env),
            "Gaussian-obs": rollout_gaussian(go, model, obs, act, stt, B_ref, mapping),
        }

        for m, r in methods.items():
            tv = r.get("mean_tv", 0.0)
            rows.append({"environment": name, "seed": seed, "method": m,
                         "position_accuracy": r["position_accuracy"], "mean_tv": tv})
            print(f"    {m:<18s} acc={r['position_accuracy']:.3f}" + (f"  TV={tv:.4f}" if tv else ""))

    return pd.DataFrame(rows)


# ── Plot ───────────────────────────────────────────────────

def plot(df: pd.DataFrame, outdir: Path, D: int):
    figdir = outdir / "figures"; figdir.mkdir(parents=True, exist_ok=True)
    agg = df.groupby(["environment", "method"])["position_accuracy"].agg(["mean", "std"]).reset_index()

    for env_name in agg["environment"].unique():
        sub = agg[agg["environment"] == env_name]
        order = ["CSCG", "UTR", "global_linear", "Gaussian-obs", "global_unitary", "elementwise", "SR (indep)"]
        order = [m for m in order if m in sub["method"].values]
        accs = [float(sub[sub["method"]==m]["mean"].iloc[0]) for m in order]
        errs = [float(sub[sub["method"]==m]["std"].iloc[0]) if m in sub["method"].values else 0 for m in order]
        colors = [get_color(m.split()[0]) for m in order]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(range(len(order)), accs, xerr=errs, color=colors, edgecolor="white", height=0.6)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        for i, v in enumerate(accs): ax.text(v+0.01, i, f"{v:.3f}", va="center", fontsize=9)
        ax.set_xlabel("Position accuracy"); ax.set_xlim(0, 1.1)
        ax.set_title(f"Transfer comparison — {env_name} (D={D})")
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout(); fig.savefig(figdir/f"transfer_{env_name}.png", dpi=200); plt.close(fig)
    print(f"Figures saved to: {figdir}")


# ── Entry ──────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default="outputs/experiment4")
    p.add_argument("--env", default="all", choices=["wall","open","corridor","all"])
    p.add_argument("--train-n", type=int, default=180); p.add_argument("--test-n", type=int, default=50)
    p.add_argument("--length", type=int, default=90); p.add_argument("--n-iter", type=int, default=45)
    p.add_argument("--D", type=int, default=64); p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    cfg = Config(train_n=20 if args.quick else args.train_n, test_n=10 if args.quick else args.test_n,
                 length=50 if args.quick else args.length, n_iter=10 if args.quick else args.n_iter,
                 D=args.D, seeds=(7,) if args.quick else (7, 29, 71))
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    envs = {"wall": make_wall_aliased_maze(), "open": make_open_aliased_grid(seed=0),
            "corridor": make_two_corridor_maze()}
    targets = [envs[e] for e in (["wall","open","corridor"] if args.env=="all" else [args.env])]

    dfs = [run(env, cfg) for env in targets]
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(outdir/"transfer_results.csv", index=False)
    agg = df.groupby(["environment","method"])[["position_accuracy","mean_tv"]].agg(["mean","std"]).reset_index()
    agg.to_csv(outdir/"transfer_summary.csv", index=False)
    plot(df, outdir, cfg.D)

    print("\n"+"="*70+"\nTRANSFER HEADLINES\n"+"="*70)
    for env_name in agg["environment"].unique():
        s = agg[agg["environment"]==env_name].sort_values(("position_accuracy","mean"), ascending=False)
        print(f"\n  {env_name}:")
        for _,r in s.iterrows():
            m=str(r["method"]); a=float(r[("position_accuracy","mean")]); t=float(r[("mean_tv","mean")])
            print(f"    {m:<18s} acc={a:.3f}  TV={t:.4f}")
    print(f"\nSaved: {outdir}")


if __name__ == "__main__":
    main()

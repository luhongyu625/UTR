#!/usr/bin/env python3
"""Experiment 3B: UTR component ablation study (v2 — corrected naming + Transfer ablation).

True component ablation:
  1. Full UTR        — Unbind (RFF) → Transfer (CSCG block) → Rebind (RFF)
  2. No-Rebind       — Unbind (RFF) → Transfer (CSCG block) → re-encode from GT belief
                       (teacher-forced reference; the never-re-bind ablation is No-Loop)
  3. Global-Unitary  — Unbind (RFF) → Transfer (global unitary W_u) → Rebind (RFF)
  4. No-Loop         — Remove entire loop; learned linear W_a in RFF space
  5. Periodic-K      — Full UTR reset every K steps, linear W_a in between

Plus storage compression metric: (O×K) / D

Key questions:
  - Does Rebind introduce error?            (Full UTR vs No-Rebind)
  - Is CSCG block transfer necessary?       (Full UTR vs Global-Unitary)
  - Does the loop matter?                   (Full UTR vs No-Loop)
  - How much Rebind is enough?              (Periodic sweep)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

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
from utr_core.metrics import project_simplex_rows, normalize_rows, normalize_vec, compute_tv
from utr_core.utr_loop import (
    explicit_filter_batch, transition_by_obs_action, pred_positions,
)
from utils.plotting import setup_style, get_color
from utils.seed_manager import CSCG_SEEDS, CODEBOOK_SEEDS

setup_style()


# ── Config ─────────────────────────────────────────────────
@dataclass
class AblationConfig:
    train_n: int = 180
    test_n: int = 50
    length: int = 90
    n_iter: int = 45
    D: int = 64
    K: int = 8
    seeds: Tuple[int, ...] = CSCG_SEEDS
    codebook_seeds: Tuple[int, ...] = CODEBOOK_SEEDS
    periodic_steps: Tuple[int, ...] = (5, 10, 20)
    env_names: Tuple[str, ...] = ("wall", "open", "corridor")


# ── Helpers ─────────────────────────────────────────────────

def _encode_batch(phi, obs_col, beliefs):
    N, D = beliefs.shape[0], phi.shape[2]
    H = np.zeros((N, D), dtype=np.complex128)
    for o in np.unique(obs_col):
        idx = np.where(obs_col == o)[0]
        H[idx] = beliefs[idx] @ phi[int(o)]
    return H

def _decode_batch(phi, ridge_ops, obs_col, H, decoder):
    N, K = H.shape[0], phi.shape[1]
    Bhat = np.zeros((N, K), dtype=np.float64)
    for o in np.unique(obs_col):
        idx = np.where(obs_col == o)[0]
        scores = H[idx] @ np.conjugate(phi[int(o)]).T
        if decoder == "gram_ridge":
            scores = scores @ ridge_ops[int(o)].T
        # Manuscript decoder (Eq. 4): exact Euclidean simplex projection.
        Bhat[idx] = project_simplex_rows(scores)
    return Bhat


class ComplexLeastSquares:
    """Learn linear transition W_a in superposition space (for No-Loop / Periodic)."""
    def __init__(self, D: int, n_actions: int):
        self.D = D; self.n_actions = n_actions
        self.W = np.zeros((n_actions, D, D), dtype=np.complex128)

    def fit(self, obs, actions, phi, B_ref):
        N, T = obs.shape; D = self.D
        for a in range(self.n_actions):
            X_list, Y_list = [], []
            for i in range(N):
                for t in range(T - 1):
                    if actions[i, t] != a: continue
                    hc = _encode_batch(phi, obs[i, t:i+1], B_ref[i, t:i+1])
                    hn = _encode_batch(phi, obs[i, t+1:i+2], B_ref[i, t+1:i+2])
                    if hc.shape[0] == 0 or hn.shape[0] == 0: continue
                    X_list.append(hc[0]); Y_list.append(hn[0])
            if len(X_list) < max(D, 2):
                self.W[a] = np.eye(D, dtype=np.complex128); continue
            X = np.stack(X_list, axis=0); Y = np.stack(Y_list, axis=0)
            self.W[a] = np.linalg.lstsq(X, Y, rcond=None)[0]


class ComplexUnitaryLearner:
    """Learn global unitary transition W_u^a with ||W_u^a||_F constraint.

    Uses polar decomposition: W_u = UV* where X^+Y = USV*.
    """

    def __init__(self, D: int, n_actions: int):
        self.D = D; self.n_actions = n_actions
        self.W_u = np.zeros((n_actions, D, D), dtype=np.complex128)

    def fit(self, obs, actions, phi, B_ref):
        N, T = obs.shape; D = self.D
        for a in range(self.n_actions):
            X_list, Y_list = [], []
            for i in range(N):
                for t in range(T - 1):
                    if actions[i, t] != a: continue
                    hc = _encode_batch(phi, obs[i, t:i+1], B_ref[i, t:i+1])
                    hn = _encode_batch(phi, obs[i, t+1:i+2], B_ref[i, t+1:i+2])
                    if hc.shape[0] == 0 or hn.shape[0] == 0: continue
                    X_list.append(hc[0]); Y_list.append(hn[0])
            if len(X_list) < max(D, 2):
                self.W_u[a] = np.eye(D, dtype=np.complex128); continue
            X = np.stack(X_list, axis=0); Y = np.stack(Y_list, axis=0)
            # Least squares → polar decomposition for unitary
            W_ls = np.linalg.lstsq(X, Y, rcond=None)[0]  # (D, D)
            U, _, Vh = np.linalg.svd(W_ls, full_matrices=False)
            self.W_u[a] = U @ Vh  # nearest unitary


# ── Ablation conditions ─────────────────────────────────────

def _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder):
    """Compute position accuracy from H tensor."""
    p_cscg = np.array([pred_positions(obs[:, t], B_ref[:, t], mapping) for t in range(obs.shape[1])])
    p_utr  = np.array([pred_positions(obs[:, t],
        _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder), mapping)
        for t in range(obs.shape[1])])
    return float(np.mean(p_cscg.T == states)), float(np.mean(p_utr.T == states))


def run_full_utr(model, env, obs, actions, states, B_ref, mapping,
                 phi, ridge_ops, decoder="gram_ridge"):
    """Full UTR: Unbind → CSCG Transfer → Rebind every step."""
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)
    for t in range(T):
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))
        if t < T - 1:
            Bn = transition_by_obs_action(model, obs[:, t], actions[:, t], obs[:, t+1], Bhat)
            H[:, t+1] = _encode_batch(phi, obs[:, t+1], Bn)
    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "Full UTR"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


def run_no_rebind(model, env, obs, actions, states, B_ref, mapping,
                  phi, ridge_ops, decoder="gram_ridge"):
    """No-Rebind: Unbind + CSCG Transfer, but re-encode from GT belief (bypass Rebind error).

    NOTE: Uses ground-truth CSCG belief B_ref for re-encoding — equivalent to
    storing O×K floats externally. This isolates Rebind ERROR but NOT Rebind's
    STORAGE contribution. See run_no_rebind_store for the storage-aware variant.
    (The never-re-bind ablation plotted as the high error-accumulation curve is
    the No-Loop condition: without re-binding, the CSCG block cannot be applied
    and only the learned linear W_a transfer remains.)
    """
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)
    for t in range(T):
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))
        if t < T - 1:
            Bn = transition_by_obs_action(model, obs[:, t], actions[:, t], obs[:, t+1], Bhat)
            H[:, t+1] = _encode_batch(phi, obs[:, t+1], B_ref[:, t+1])
    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "No-Rebind"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


def run_no_rebind_store(model, env, obs, actions, states, B_ref, mapping,
                        phi, ridge_ops, decoder="gram_ridge"):
    """No-Rebind (storage-constrained): Unbind + CSCG Transfer, store beliefs internally.

    WITHOUT access to GT beliefs. At each step:
      1. Unbind h_t → b̃_t
      2. Transfer b̃_t → b̂_{t+1} (CSCG block)
      3. Store b̂_{t+1} as the persistent state (O×K floats: K per active obs)
      4. Next step: re-encode from STORED (not GT) belief → h_{t+1}

    Peak storage: O×K real floats (full belief vector, zero-padded for non-active obs).
    This is the storage-cost of avoiding Rebind: you pay O×K instead of D.
    """
    N, T = obs.shape; O = model.O; K = model.K; D = phi.shape[2]
    # Persistent belief storage: (N, O, K) — one belief per observation per trajectory
    stored_belief = np.zeros((N, O, K), dtype=np.float64)
    # Initialise from GT (only at t=0)
    for o in range(O):
        mask = obs[:, 0] == o
        stored_belief[mask, o] = B_ref[mask, 0]

    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)

    for t in range(T):
        # Decode from current h_t (for TV measurement)
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))

        if t < T - 1:
            # Transfer: CSCG block transition on recovered belief
            Bn = transition_by_obs_action(model, obs[:, t], actions[:, t], obs[:, t+1], Bhat)
            # Store transferred belief INTERNALLY (no GT access)
            next_obs = obs[:, t+1].astype(int)
            for o in range(O):
                mask = next_obs == o
                if mask.any():
                    stored_belief[mask, o] = Bn[mask]
            # Re-encode from STORED belief (not GT) — this is the key difference from No-Rebind
            H[:, t+1] = _encode_batch(phi, obs[:, t+1], stored_belief[np.arange(N), next_obs])

    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "No-Rebind-Store"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


def run_explicit_cscg(model, env, obs, actions, states, B_ref, mapping):
    """Explicit CSCG: store full O×K belief vector, apply CSCG block transfer directly.

    No RFF codebook, no unbind/rebind. Stores b_t ∈ R^{O×K} and updates via
    b_{t+1} = T(action) @ b_t (CSCG's exact belief propagation).

    Peak storage: O×K real floats (= 64 for wall). Performance upper bound.
    This is what UTR must match at lower D.
    """
    N, T = obs.shape; O = model.O; K = model.K
    B_stored = np.zeros((N, O, K), dtype=np.float64)
    for o in range(O):
        mask = obs[:, 0] == o
        B_stored[mask, o] = B_ref[mask, 0]

    tv_series = np.zeros(T)
    correct = 0; total = 0

    for t in range(T):
        # Current belief for each trajectory's active observation
        b_cur = B_stored[np.arange(N), obs[:, t].astype(int)]
        # Position accuracy (compute in-loop to avoid stale belief)
        p_pred = pred_positions(obs[:, t], b_cur, mapping)
        p_true = states[:, t]
        correct += np.sum(p_pred == p_true)
        total += N

        if t < T - 1:
            Bn = transition_by_obs_action(model, obs[:, t], actions[:, t], obs[:, t+1], b_cur)
            next_obs = obs[:, t+1].astype(int)
            for o in range(O):
                mask = next_obs == o
                if mask.any():
                    B_stored[mask, o] = Bn[mask]

    acc_cscg = float(np.mean(np.array([pred_positions(obs[:, t], B_ref[:, t], mapping) for t in range(T)]).T == states))
    acc_exp  = correct / total if total > 0 else 0.0

    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "Explicit-CSCG"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_exp}


def run_global_unitary(model, env, obs, actions, states, B_ref, mapping,
                       phi, ridge_ops, W_u, decoder="gram_ridge"):
    """Global-Unitary: Unbind (for TV) → Transfer via W_u^a in RFF space → Rebind.

    Replaces CSCG's observation-conditioned block transfer with a global unitary
    matrix W_u^a ∈ C^{D×D}. If W_u can't capture the observation-conditioned
    transfer structure, TV will grow.
    """
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)
    for t in range(T):
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))
        if t < T - 1:
            a_idx = actions[:, t]
            for a in np.unique(a_idx):
                mask = a_idx == a
                H[mask, t+1] = H[mask, t] @ W_u[int(a)]
    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "Global-Unitary"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


def run_no_loop(model, env, obs, actions, states, B_ref, mapping,
                phi, ridge_ops, W_linear, decoder="gram_ridge"):
    """No-Loop: Remove entire UTR loop. Encode once at t=0, then linear W_a for all steps."""
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)
    for t in range(T):
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))
        if t < T - 1:
            a_idx = actions[:, t]
            for a in np.unique(a_idx):
                mask = a_idx == a
                H[mask, t+1] = H[mask, t] @ W_linear[int(a)]
    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": "No-Loop"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


def run_periodic(model, env, obs, actions, states, B_ref, mapping,
                 phi, ridge_ops, W_linear, period: int, decoder="gram_ridge"):
    """Full UTR reset every `period` steps via GT belief, linear W_a in between."""
    N, T = obs.shape; D = phi.shape[2]
    H = np.zeros((N, T, D), dtype=np.complex128)
    H[:, 0] = _encode_batch(phi, obs[:, 0], B_ref[:, 0])
    tv_series = np.zeros(T)
    for t in range(T):
        Bhat = _decode_batch(phi, ridge_ops, obs[:, t], H[:, t], decoder)
        tv_series[t] = float(np.mean(compute_tv(B_ref[:, t], Bhat)))
        if t < T - 1:
            if (t + 1) % period == 0:
                Bn = transition_by_obs_action(model, obs[:, t], actions[:, t], obs[:, t+1], Bhat)
                H[:, t+1] = _encode_batch(phi, obs[:, t+1], Bn)
            else:
                a_idx = actions[:, t]
                for a in np.unique(a_idx):
                    mask = a_idx == a
                    H[mask, t+1] = H[mask, t] @ W_linear[int(a)]
    acc_cscg, acc_utr = _acc_from_h(obs, B_ref, H, phi, ridge_ops, states, mapping, decoder)
    return pd.DataFrame({"t": range(T), "tv": tv_series, "condition": f"Periodic-{period}"}), \
           {"acc_cscg": acc_cscg, "acc_utr": acc_utr}


# ── Storage compression metric ──────────────────────────────

def compute_storage_ratio(O: int, K: int, D: int) -> float:
    """Compute storage compression ratio.

    CSCG stores O×K floats per timestep.
    UTR stores D complex floats (= 2D real floats) per timestep.
    Ratio = (O×K) / D  (in terms of vector dimension).
    """
    return (O * K) / D


# ── Main ────────────────────────────────────────────────────

def run_ablation(env: GridEnv, cfg: AblationConfig, outdir: Path, seed: int = None):
    if seed is None:
        seed = cfg.seeds[0]
    env_name = env.name
    print(f"\n  Seed {seed}:")

    # Train CSCG
    print("    Training CSCG...", end=" ", flush=True)
    model, mapping, train_data, test_data, history, _ = train_cscg_model(
        env, train_n=cfg.train_n, test_n=cfg.test_n,
        length=cfg.length, n_iter=cfg.n_iter, restarts=1,
        seed=seed, clone_override=cfg.K,
    )
    from utr_core.cscg import evaluate_cscg
    train_acc = evaluate_cscg(model, train_data, mapping, env)["position_accuracy"]
    print(f"done (acc={train_acc:.3f})")

    # Stack test data
    obs = np.stack([d[0] for d in test_data], axis=0)
    actions = np.stack([d[1] for d in test_data], axis=0)
    states = np.stack([d[2] for d in test_data], axis=0)
    B_ref = explicit_filter_batch(model, obs, actions)

    # RFF codebook
    cb = RFFCodebook(env.n_obs, model.K, D=cfg.D, seed=seed)
    phi, ridge_ops = cb.phi, cb.ridge_ops

    # Storage metric
    O, K, D = env.n_obs, model.K, cfg.D
    storage_ratio = compute_storage_ratio(O, K, D)
    print(f"    Storage: CSCG={O*K}-dim, UTR={D}-dim, ratio={storage_ratio:.1f}×")

    # Learn linear W_a (for No-Loop / Periodic)
    print("    Learning W_a...", end=" ", flush=True)
    cls = ComplexLeastSquares(cfg.D, env.n_actions)
    cls.fit(obs, actions, phi, B_ref)
    print("done")

    # Learn global unitary W_u (for Global-Unitary)
    print("    Learning W_u (unitary)...", end=" ", flush=True)
    ul = ComplexUnitaryLearner(cfg.D, env.n_actions)
    ul.fit(obs, actions, phi, B_ref)
    print("done")

    all_tc = []; all_acc = []; env_meta = {"environment": env_name, "seed": seed,
                                             "O": O, "K": K, "D": D, "storage_ratio": storage_ratio,
                                             "storage_ok": O*K, "storage_2d": 2*D}

    # 1. Full UTR
    tc, acc = run_full_utr(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "Full UTR", "storage_floats": 2*D, **acc})
    print(f"    Full UTR:        TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={2*D}f")

    # 2. No-Rebind (isolates Rebind error, USES GT => O×K storage)
    tc, acc = run_no_rebind(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "No-Rebind", "storage_floats": O*K, **acc})
    print(f"    No-Rebind:       TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={O*K}f")

    # 3. Global-Unitary (isolates Transfer: CSCG block → global unitary)
    tc, acc = run_global_unitary(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops, ul.W_u)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "Global-Unitary", "storage_floats": 2*D, **acc})
    print(f"    Global-Unitary:  TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={2*D}f")

    # 4. No-Rebind-Store (isolates Rebind's STORAGE benefit: no GT, self-store beliefs)
    tc, acc = run_no_rebind_store(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "No-Rebind-Store", "storage_floats": O*K, **acc})
    print(f"    No-Rebind-Store:  TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={O*K}f")

    # 5. Explicit-CSCG (no RFF, stores full O×K belief)
    tc, acc = run_explicit_cscg(model, env, obs, actions, states, B_ref, mapping)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "Explicit-CSCG", "storage_floats": O*K, **acc})
    print(f"    Explicit-CSCG:   TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={O*K}f")

    # 6. No-Loop (remove entire UTR loop)
    tc, acc = run_no_loop(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops, cls.W)
    tc["environment"] = env_name; all_tc.append(tc)
    all_acc.append({**env_meta, "condition": "No-Loop", **acc})
    print(f"    No-Loop:         TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}")

    # 7. Periodic-K
    for period in cfg.periodic_steps:
        tc, acc = run_periodic(model, env, obs, actions, states, B_ref, mapping, phi, ridge_ops, cls.W, period)
        tc["environment"] = env_name; all_tc.append(tc)
        all_acc.append({**env_meta, "condition": f"Periodic-{period}", "storage_floats": 2*D, **acc})
        print(f"    Periodic-{period}:     TV_final={tc['tv'].iloc[-1]:.4f}, acc={acc['acc_utr']:.3f}, store={2*D}f")

    return pd.concat(all_tc, ignore_index=True), pd.DataFrame(all_acc)


# ── Plotting ────────────────────────────────────────────────

def plot_ablation(timecourse, acc_df, outdir):
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    for env_name, tc in timecourse.groupby("environment"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        conditions = tc["condition"].unique()
        for cond in sorted(conditions):
            grp = tc[tc["condition"] == cond].sort_values("t")
            if "Full" in cond:
                ls, lw, alpha = "-", 2.5, 1.0
            elif "No-Rebind" in cond:
                ls, lw, alpha = "-.", 1.8, 1.0
            elif "Global-Unitary" in cond:
                ls, lw, alpha = "--", 1.8, 1.0
            elif "Periodic" in cond:
                ls, lw, alpha = "--", 1.5, 0.7
            else:
                ls, lw, alpha = ":", 1.5, 0.7
            ax1.plot(grp["t"], grp["tv"], label=cond,
                     linestyle=ls, linewidth=lw, alpha=alpha)
        ax1.set_xlabel("Time step"); ax1.set_ylabel("TV distance to CSCG belief")
        ax1.set_title(f"UTR ablation: TV over time — {env_name}")
        ax1.legend(fontsize=7); ax1.grid(alpha=0.2)

        env_acc = acc_df[acc_df["environment"] == env_name]
        conds = env_acc["condition"].tolist()
        accs = env_acc["acc_utr"].tolist()
        cscg_acc = env_acc["acc_cscg"].iloc[0]
        ax2.axhline(y=cscg_acc, color=get_color("CSCG"), linestyle="--",
                    linewidth=1.2, label=f"CSCG ({cscg_acc:.3f})")
        colors = []
        for c in conds:
            if "Full" in c: colors.append("#0F4D92")
            elif "No-Rebind" in c: colors.append("#2E9E44")
            elif "Global-Unitary" in c: colors.append("#FF7F0E")
            elif "Periodic" in c: colors.append("#3775BA")
            else: colors.append("#B64342")
        ax2.bar(range(len(conds)), accs, color=colors, edgecolor="white")
        ax2.set_xticks(range(len(conds)))
        ax2.set_xticklabels([c.replace("Periodic-", "P-") for c in conds], fontsize=7)
        ax2.set_ylabel("Position accuracy")
        ax2.set_title(f"UTR ablation: accuracy — {env_name}")
        ax2.legend(fontsize=7); ax2.grid(axis="y", alpha=0.2)
        ax2.set_ylim(0, max(1.0, max(accs) * 1.1))

        fig.suptitle(f"UTR Component Ablation: {env_name} (D={cfg.D})",
                     fontsize=13, fontweight="bold")
        fig.tight_layout()
        fig.savefig(figdir / f"ablation_{env_name}.png", dpi=200)
        plt.close(fig)
    print(f"\nAblation figures saved to: {figdir}")


# ── Entry ───────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="outputs/experiment3b")
    parser.add_argument("--env", default="all", choices=["wall", "open", "corridor", "all"])
    parser.add_argument("--train-n", type=int, default=180)
    parser.add_argument("--test-n", type=int, default=50)
    parser.add_argument("--length", type=int, default=90)
    parser.add_argument("--n-iter", type=int, default=45)
    parser.add_argument("--D", type=int, default=64)
    parser.add_argument("--D-sweep", nargs="*", type=int, default=None,
                        help="Sweep multiple D values (overrides --D)")
    parser.add_argument("--K", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    D_values = args.D_sweep if args.D_sweep else [args.D]

    base_cfg = dict(
        train_n=20 if args.quick else args.train_n,
        test_n=10 if args.quick else args.test_n,
        length=50 if args.quick else args.length,
        n_iter=10 if args.quick else args.n_iter,
        K=args.K,
        seeds=CSCG_SEEDS[:1] if args.quick else CSCG_SEEDS,
        codebook_seeds=CODEBOOK_SEEDS[:1] if args.quick else CODEBOOK_SEEDS,
        periodic_steps=(2, 5) if args.quick else (5, 10, 20),
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    env_map = {
        "wall": make_wall_aliased_maze(),
        "open": make_open_aliased_grid(seed=0),
        "corridor": make_two_corridor_maze(),
    }
    envs = [env_map[e] for e in (["wall", "open", "corridor"] if args.env == "all" else [args.env])]

    all_tc, all_acc = [], []
    for D_val in D_values:
        cfg = AblationConfig(D=D_val, **base_cfg)
        for env in envs:
            print(f"\n{'='*60}\nAblation: {env.name} (D={D_val})\n{'='*60}")
            for seed in cfg.seeds:
                tc, acc = run_ablation(env, cfg, outdir, seed)
                all_tc.append(tc); all_acc.append(acc)

    tc_full = pd.concat(all_tc, ignore_index=True)
    acc_full = pd.concat(all_acc, ignore_index=True)
    tc_full.to_csv(outdir / "ablation_timecourse.csv", index=False)
    acc_full.to_csv(outdir / "ablation_accuracy.csv", index=False)

    plot_ablation(tc_full, acc_full, outdir)

    with open(outdir / "config.json", "w") as f:
        json.dump({"D_values": D_values, "K": cfg.K, "periodic_steps": list(cfg.periodic_steps),
                   "train_n": cfg.train_n, "test_n": cfg.test_n, "n_iter": cfg.n_iter,
                   "conditions": ["Full UTR", "No-Rebind", "Global-Unitary",
                                  "No-Rebind-Store", "Explicit-CSCG", "No-Loop",
                                  "Periodic-5", "Periodic-10", "Periodic-20"]}, f, indent=2)

    print(f"\nResults saved to: {outdir}")
    acc_full = pd.concat(all_acc, ignore_index=True)
    tc_full.to_csv(outdir / "ablation_timecourse.csv", index=False)
    acc_full.to_csv(outdir / "ablation_accuracy.csv", index=False)

    plot_ablation(tc_full, acc_full, outdir)

    with open(outdir / "config.json", "w") as f:
        json.dump({"D": cfg.D, "K": cfg.K, "periodic_steps": list(cfg.periodic_steps),
                   "train_n": cfg.train_n, "test_n": cfg.test_n, "n_iter": cfg.n_iter,
                   "conditions": ["Full UTR", "No-Rebind", "Global-Unitary",
                                  "No-Rebind-Store", "Explicit-CSCG", "No-Loop",
                                  "Periodic-5", "Periodic-10", "Periodic-20"]}, f, indent=2)

    print(f"\nResults saved to: {outdir}")


if __name__ == "__main__":
    cfg = AblationConfig()
    main()

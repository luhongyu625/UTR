"""UTR (Unbind-Transfer-Rebind) online filtering loop.

Implements the three-step cycle:

    1. Unbind  — h_t → b̂_t       (decode superposition)
    2. Transfer — b̂_t → b̃_{t+1}  (propagate through CSCG block transition)
    3. Rebind  — b̃_{t+1} → h_{t+1} (encode back to superposition)

Proposition 3.3 guarantees no cumulative noise: the rebind step produces a
"clean" superposition whose noise is bounded by Theorem 1 alone.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utr_core.cscg import ActionClonedHMM
from utr_core.environment import GridEnv
from utr_core.metrics import (
    EPS,
    compute_clone_top1_agreement,
    compute_cosine,
    compute_kl,
    compute_tv,
    normalize_rows,
    normalize_vec,
)
from utr_core.rff import decode_by_obs, encode_by_obs


# ------------------------------------------------------------------
# CSCG reference filter
# ------------------------------------------------------------------


def explicit_filter_batch(
    model: ActionClonedHMM, obs: np.ndarray, actions: np.ndarray
) -> np.ndarray:
    """Run CSCG forward filtering on a batch of sequences.

    Parameters
    ----------
    model : ActionClonedHMM
    obs : (N, T) int
    actions : (N, T-1) int

    Returns
    -------
    B : (N, T, K) float
        Posterior belief over clones at each time step (ground truth).
    """
    N, T = obs.shape
    K = model.K
    B = np.zeros((N, T, K), dtype=np.float64)
    for i in range(N):
        B[i, 0] = normalize_vec(model.pi[obs[i, 0]])
    for t in range(T - 1):
        for a in range(model.A):
            mask_a = actions[:, t] == a
            if not np.any(mask_a):
                continue
            for o in range(model.O):
                mask_o = mask_a & (obs[:, t] == o)
                if not np.any(mask_o):
                    continue
                for op in range(model.O):
                    idx = np.where(mask_o & (obs[:, t + 1] == op))[0]
                    if idx.size == 0:
                        continue
                    M = model.T[a, o, :, op, :]
                    B[idx, t + 1] = normalize_rows(B[idx, t] @ M)
    return B


# ------------------------------------------------------------------
# CSCG block transition (Transfer step)
# ------------------------------------------------------------------


def transition_by_obs_action(
    model: ActionClonedHMM,
    obs_t: np.ndarray,
    act_t: np.ndarray,
    obs_next: np.ndarray,
    Bhat_t: np.ndarray,
) -> np.ndarray:
    """Apply CSCG block transition: b̂_t → b̃_{t+1}.

    Uses the *exact* CSCG transition tensor T[a, o, :, o', :].
    """
    N, K = Bhat_t.shape
    Bn = np.zeros((N, K), dtype=np.float64)
    for a in np.unique(act_t):
        mask_a = act_t == a
        for o in np.unique(obs_t[mask_a]):
            mask_o = mask_a & (obs_t == o)
            for op in np.unique(obs_next[mask_o]):
                idx = np.where(mask_o & (obs_next == op))[0]
                if idx.size == 0:
                    continue
                M = model.T[int(a), int(o), :, int(op), :]
                Bn[idx] = normalize_rows(Bhat_t[idx] @ M)
    return Bn


# ------------------------------------------------------------------
# Position prediction
# ------------------------------------------------------------------


def pred_positions(
    obs_t: np.ndarray,
    B_t: np.ndarray,
    mapping: Dict[Tuple[int, int], int],
) -> np.ndarray:
    """Predict grid position from clone beliefs via the clone→position mapping."""
    ks = np.argmax(B_t, axis=1)
    return np.asarray(
        [mapping[(int(o), int(k))] for o, k in zip(obs_t, ks)], dtype=np.int64
    )


# ------------------------------------------------------------------
# UTR batch loop
# ------------------------------------------------------------------


def run_utr_batch(
    model: ActionClonedHMM,
    env: GridEnv,
    obs: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    B_ref: np.ndarray,
    mapping: Dict[Tuple[int, int], int],
    phi: np.ndarray,
    ridge_ops: np.ndarray,
    decoder: str,
) -> Tuple[dict, pd.DataFrame]:
    """Run UTR over a batch of test trajectories.

    Parameters
    ----------
    model : ActionClonedHMM
        Pre-trained CSCG providing block transition matrices.
    env : GridEnv
    obs, actions, states : (N, T) arrays
    B_ref : (N, T, K)
        CSCG explicit filter posteriors (ground truth).
    mapping : dict
        (obs, clone) → grid position.
    phi : (O, K, D) complex
        RFF codebook.
    ridge_ops : (O, K, K) complex
        Pre-computed (G_o + λI)^-1 operators.
    decoder : str
        ``"inner_product"`` or ``"gram_ridge"``.

    Returns
    -------
    agg : dict
        Aggregate metrics over the full batch.
    timecourse : pd.DataFrame
        Per-step metrics for drift analysis.
    """
    N, T = obs.shape
    aliased = env.get_aliased_obs()
    alias_mask_all = np.isin(obs, list(aliased))
    n_alias = int(alias_mask_all.sum())

    # t=0: encode from ground-truth belief (isolates capacity loss)
    H = encode_by_obs(phi, obs[:, 0], B_ref[:, 0])

    sums = {
        "tv": 0.0, "kl": 0.0, "cosine": 0.0, "clone_top1_agreement": 0.0,
    }
    alias_sums = {
        "alias_tv": 0.0, "alias_kl": 0.0,
        "alias_cosine": 0.0, "alias_clone_top1_agreement": 0.0,
    }
    time_rows = []
    cscg_correct = utr_correct = 0
    cscg_alias_correct = utr_alias_correct = 0
    pos_agree = alias_pos_agree = 0

    for t in range(T):
        # --- Unbind ---
        Bhat = decode_by_obs(phi, ridge_ops, obs[:, t], H, decoder)
        Btrue = B_ref[:, t]

        # --- Evaluate ---
        Bhat_safe = np.clip(Bhat, EPS, 1.0)
        Bhat_safe = Bhat_safe / Bhat_safe.sum(axis=1, keepdims=True)
        Btrue_safe = np.clip(Btrue, EPS, 1.0)
        Btrue_safe = Btrue_safe / Btrue_safe.sum(axis=1, keepdims=True)

        tv_vec = compute_tv(Btrue_safe, Bhat_safe)
        kl_vec = compute_kl(Btrue_safe, Bhat_safe)
        cos_vec = compute_cosine(Btrue_safe, Bhat_safe)
        top1_vec = compute_clone_top1_agreement(Btrue_safe, Bhat_safe)

        sums["tv"] += float(tv_vec.sum())
        sums["kl"] += float(kl_vec.sum())
        sums["cosine"] += float(cos_vec.sum())
        sums["clone_top1_agreement"] += float(top1_vec.sum())

        alias_mask = np.isin(obs[:, t], list(aliased))
        if np.any(alias_mask):
            alias_sums["alias_tv"] += float(tv_vec[alias_mask].sum())
            alias_sums["alias_kl"] += float(kl_vec[alias_mask].sum())
            alias_sums["alias_cosine"] += float(cos_vec[alias_mask].sum())
            alias_sums["alias_clone_top1_agreement"] += float(
                top1_vec[alias_mask].sum()
            )

        time_rows.append({
            "t": t, "count": N,
            "tv": float(tv_vec.mean()),
            "kl": float(kl_vec.mean()),
            "cosine": float(cos_vec.mean()),
            "clone_top1_agreement": float(top1_vec.mean()),
        })

        p_cscg = pred_positions(obs[:, t], Btrue, mapping)
        p_utr = pred_positions(obs[:, t], Bhat, mapping)
        st = states[:, t]
        cscg_correct += int(np.sum(p_cscg == st))
        utr_correct += int(np.sum(p_utr == st))
        pos_agree += int(np.sum(p_cscg == p_utr))
        if np.any(alias_mask):
            cscg_alias_correct += int(
                np.sum(p_cscg[alias_mask] == st[alias_mask])
            )
            utr_alias_correct += int(
                np.sum(p_utr[alias_mask] == st[alias_mask])
            )
            alias_pos_agree += int(
                np.sum(p_cscg[alias_mask] == p_utr[alias_mask])
            )

        # --- Transfer → Rebind (for t+1) ---
        if t < T - 1:
            Bn = transition_by_obs_action(
                model, obs[:, t], actions[:, t], obs[:, t + 1], Bhat
            )
            H = encode_by_obs(phi, obs[:, t + 1], Bn)

    total = N * T
    out = {
        "n_steps": total,
        "n_alias_steps": n_alias,
        "cscg_position_acc": cscg_correct / total,
        "utr_position_acc": utr_correct / total,
        "cscg_alias_acc": (
            cscg_alias_correct / n_alias if n_alias else float("nan")
        ),
        "utr_alias_acc": (
            utr_alias_correct / n_alias if n_alias else float("nan")
        ),
        "cscg_utr_position_agreement": pos_agree / total,
        "alias_cscg_utr_position_agreement": (
            alias_pos_agree / n_alias if n_alias else float("nan")
        ),
    }
    for k, v in sums.items():
        out[k] = v / total
    for k, v in alias_sums.items():
        out[k] = v / n_alias if n_alias else float("nan")
    return out, pd.DataFrame(time_rows)

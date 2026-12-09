"""Evaluation metrics for WBU-Belief.

Computes position-belief TV, top-1 position accuracy, state NLL,
Brier score, and calibration metrics for comparison with UTR and
other baselines.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from utr_core.metrics import compute_tv


def cscg_position_belief(
    clone_beliefs: np.ndarray,
    obs: np.ndarray,
    mapping: Dict[Tuple[int, int], int],
    n_states: int,
) -> np.ndarray:
    """Convert CSCG clone beliefs to position beliefs.

    p_CSCG(x_t) = sum_{c: loc(c)=x_t} b_t(c)

    Parameters
    ----------
    clone_beliefs : (N, T, K) — CSCG clone posteriors
    obs : (N, T) — observation ids
    mapping : dict (obs, clone) -> position index
    n_states : int — total number of positions

    Returns
    -------
    position_belief : (N, T, n_states) — position probability distribution
    """
    N, T, K = clone_beliefs.shape
    pos_belief = np.zeros((N, T, n_states), dtype=np.float64)
    for n in range(N):
        for t in range(T):
            o = int(obs[n, t])
            for k in range(K):
                x = mapping.get((o, k), 0)
                pos_belief[n, t, x] += clone_beliefs[n, t, k]
    return pos_belief


def evaluate_wbu_belief(
    model,
    test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cscg_model,
    cscg_mapping: Dict[Tuple[int, int], int],
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
) -> dict:
    """Evaluate WBU-Belief on test trajectories.

    Computes:
    - Position-belief TV (vs CSCG oracle position belief)
    - Top-1 position accuracy
    - State NLL
    - Brier score
    - Inference time per step
    - Parameter count

    Parameters
    ----------
    model : trained WBUBelief
    test_trajectories : list of (obs, actions, states)
    cscg_model : trained ActionClonedHMM (for oracle comparison)
    cscg_mapping : clone-to-position mapping
    env : GridEnv
    device : torch device
    max_traj_length : truncate long trajectories for efficiency

    Returns
    -------
    dict with all metrics
    """
    from utr_core.utr_loop import explicit_filter_batch

    n_states = len(env.free)
    n_obs = env.n_obs
    K = cscg_model.K

    all_tv = []
    all_accuracy = []
    all_nll = []
    all_brier = []
    all_cscg_accuracy = []

    for obs_arr, act_arr, state_arr in test_trajectories:
        T = min(len(obs_arr), max_traj_length)
        obs_t = torch.LongTensor(obs_arr[:T]).unsqueeze(0).to(device)
        act_t = torch.LongTensor(act_arr[:T-1]).unsqueeze(0).to(device)
        state_t = torch.LongTensor(state_arr[:T]).unsqueeze(0).to(device)

        # WBU-Belief predictions
        wbu_result = model.predict_positions(obs_t, act_t, state_t)
        wbu_pos_probs = wbu_result["position_probs"][0].cpu().numpy()  # (T, n_states)

        # CSCG oracle: run forward filter
        obs_batch = obs_t.cpu().numpy()
        act_batch = act_t.cpu().numpy()
        cscg_beliefs = explicit_filter_batch(
            cscg_model, obs_batch, act_batch
        )  # (1, T, K)
        cscg_pos = cscg_position_belief(
            cscg_beliefs, obs_batch, cscg_mapping, n_states
        )[0]  # (T, n_states)

        true_states = state_arr[:T]

        # Position-belief TV (WBU vs CSCG oracle)
        for t in range(T):
            tv = compute_tv(
                cscg_pos[t].reshape(1, -1),
                wbu_pos_probs[t].reshape(1, -1),
            )[0]
            all_tv.append(tv)

        # Top-1 position accuracy
        wbu_pred = np.argmax(wbu_pos_probs, axis=1)
        cscg_pred = np.argmax(cscg_pos, axis=1)
        all_accuracy.extend((wbu_pred == true_states).tolist())
        all_cscg_accuracy.extend((cscg_pred == true_states).tolist())

        # State NLL
        for t in range(T):
            p = max(wbu_pos_probs[t, true_states[t]], 1e-12)
            all_nll.append(-np.log(p))

        # Brier score (for each time step, sum of squared errors)
        for t in range(T):
            onehot = np.zeros(n_states)
            onehot[true_states[t]] = 1.0
            brier = np.sum((wbu_pos_probs[t] - onehot) ** 2) / n_states
            all_brier.append(brier)

    # Inference time
    obs_sample = torch.LongTensor(obs_arr[:100]).unsqueeze(0).to(device)
    act_sample = torch.LongTensor(act_arr[:99]).unsqueeze(0).to(device)
    inference_time_ms = model.measure_inference_time(obs_sample, act_sample)

    # Parameter count
    param_info = model.count_parameters()

    return {
        "position_tv": float(np.mean(all_tv)),
        "position_tv_std": float(np.std(all_tv)),
        "position_accuracy": float(np.mean(all_accuracy)),
        "cscg_position_accuracy": float(np.mean(all_cscg_accuracy)),
        "state_nll": float(np.mean(all_nll)),
        "brier_score": float(np.mean(all_brier)),
        "inference_time_ms": float(inference_time_ms),
        "total_params": param_info["total"],
        "latent_model_params": param_info["latent_model"],
        "updater_params": param_info["belief_updater"],
        "sub_belief_dim": model.sub_belief_dim,
        "k_lat": model.k_lat,
        "n_test_steps": len(all_tv),
    }


def evaluate_ablation_obs_only(
    test_trajectories,
    env,
    n_obs: int,
    n_states: int,
    obs_to_state_probs: np.ndarray,
) -> dict:
    """Observation-only MLP ablation: o_t -> p(x_t).

    Uses pre-computed observation-to-state mapping (maximum likelihood
    assignment from training data). This baseline checks whether the
    environment can be solved by current observation alone.
    """
    all_accuracy = []
    all_nll = []
    all_tv = []

    # Uniform CSCG baseline for TV
    uniform_pos = np.ones(n_states) / n_states

    for obs_arr, act_arr, state_arr in test_trajectories:
        T = min(len(obs_arr), 500)
        for t in range(T):
            o = int(obs_arr[t])
            pred_probs = obs_to_state_probs[o]
            true_state = int(state_arr[t])

            pred_state = np.argmax(pred_probs)
            all_accuracy.append(int(pred_state == true_state))

            p = max(pred_probs[true_state], 1e-12)
            all_nll.append(-np.log(p))

            tv = compute_tv(uniform_pos.reshape(1, -1), pred_probs.reshape(1, -1))[0]
            all_tv.append(tv)

    return {
        "position_accuracy": float(np.mean(all_accuracy)),
        "state_nll": float(np.mean(all_nll)),
        "position_tv_vs_uniform": float(np.mean(all_tv)),
        "total_params": n_obs * n_states,
    }


def evaluate_ablation_gru_state_predictor(
    test_trajectories,
    gru_model,
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
) -> dict:
    """GRU state predictor ablation: recurrent updater without latent-model loss.

    beta_{t+1} = f(beta_t, a_t, o_{t+1}), trained with position supervision only.
    """
    all_accuracy = []
    all_nll = []

    gru_model.eval()
    with torch.no_grad():
        for obs_arr, act_arr, state_arr in test_trajectories:
            T = min(len(obs_arr), max_traj_length)
            obs_t = torch.LongTensor(obs_arr[:T]).unsqueeze(0).to(device)
            act_t = torch.LongTensor(act_arr[:T-1]).unsqueeze(0).to(device)
            state_t = torch.LongTensor(state_arr[:T]).to(device)

            pos_probs = gru_model.predict_positions(obs_t, act_t)
            pred = pos_probs[0].argmax(dim=-1).cpu().numpy()

            all_accuracy.extend((pred == state_arr[:T]).tolist())
            for t in range(T):
                p = max(pos_probs[0, t, state_t[t]].item(), 1e-12)
                all_nll.append(-np.log(p))

    return {
        "position_accuracy": float(np.mean(all_accuracy)),
        "state_nll": float(np.mean(all_nll)),
    }


def evaluate_wbu_belief_cscg(
    model,
    test_trajectories,
    cscg_model,
    cscg_mapping,
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
) -> dict:
    """Evaluate WBUBeliefCSCG on test trajectories.

    Computes:
    - Position-belief TV (vs CSCG oracle position belief)
    - Top-1 position accuracy
    - State NLL
    - Brier score
    - Inference time per step
    - Parameter count

    Parameters
    ----------
    model : trained WBUBeliefCSCG
    test_trajectories : list of (obs, actions, states)
    cscg_model : trained ActionClonedHMM (for oracle comparison)
    cscg_mapping : clone-to-position mapping
    env : GridEnv
    device : torch device
    max_traj_length : truncate long trajectories for efficiency

    Returns
    -------
    dict with all metrics
    """
    from utr_core.utr_loop import explicit_filter_batch

    n_states = len(env.free)
    K = cscg_model.K

    all_tv = []
    all_accuracy = []
    all_nll = []
    all_brier = []
    all_cscg_accuracy = []

    for obs_arr, act_arr, state_arr in test_trajectories:
        T = min(len(obs_arr), max_traj_length)
        obs_t = torch.LongTensor(obs_arr[:T]).unsqueeze(0).to(device)
        act_t = torch.LongTensor(act_arr[:T - 1]).unsqueeze(0).to(device)
        state_t = torch.LongTensor(state_arr[:T]).unsqueeze(0).to(device)

        # WBU-Belief predictions (clone beliefs -> position beliefs)
        wbu_pos_probs = model.predict_positions(
            obs_t, act_t, cscg_mapping, n_states
        )[0].cpu().numpy()  # (T, n_states)

        # CSCG oracle: run forward filter
        obs_batch = obs_t.cpu().numpy()
        act_batch = act_t.cpu().numpy()
        cscg_beliefs = explicit_filter_batch(cscg_model, obs_batch, act_batch)
        cscg_pos = cscg_position_belief(
            cscg_beliefs, obs_batch, cscg_mapping, n_states
        )[0]  # (T, n_states)

        true_states = state_arr[:T]

        # Position-belief TV (WBU vs CSCG oracle)
        for t in range(T):
            tv = compute_tv(
                cscg_pos[t].reshape(1, -1),
                wbu_pos_probs[t].reshape(1, -1),
            )[0]
            all_tv.append(tv)

        # Top-1 position accuracy
        wbu_pred = np.argmax(wbu_pos_probs, axis=1)
        cscg_pred = np.argmax(cscg_pos, axis=1)
        all_accuracy.extend((wbu_pred == true_states).tolist())
        all_cscg_accuracy.extend((cscg_pred == true_states).tolist())

        # State NLL
        for t in range(T):
            p = max(wbu_pos_probs[t, true_states[t]], 1e-12)
            all_nll.append(-np.log(p))

        # Brier score
        for t in range(T):
            onehot = np.zeros(n_states)
            onehot[true_states[t]] = 1.0
            brier = np.sum((wbu_pos_probs[t] - onehot) ** 2) / n_states
            all_brier.append(brier)

    # Inference time
    obs_sample = torch.LongTensor(obs_arr[:100]).unsqueeze(0).to(device)
    act_sample = torch.LongTensor(act_arr[:99]).unsqueeze(0).to(device)
    inference_time_ms = model.measure_inference_time(obs_sample, act_sample)

    # Parameter count
    param_info = model.count_parameters()

    return {
        "position_tv": float(np.mean(all_tv)),
        "position_tv_std": float(np.std(all_tv)),
        "position_accuracy": float(np.mean(all_accuracy)),
        "cscg_position_accuracy": float(np.mean(all_cscg_accuracy)),
        "state_nll": float(np.mean(all_nll)),
        "brier_score": float(np.mean(all_brier)),
        "inference_time_ms": float(inference_time_ms),
        "total_params": param_info["total"],
        "latent_model_params": param_info["latent_model"],
        "updater_params": param_info["belief_updater"],
        "sub_belief_dim": model.sub_belief_dim,
        "k_lat": model.K,
        "n_test_steps": len(all_tv),
    }

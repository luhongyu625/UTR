r"""Training and evaluation for the Deep Successor Representation (DSR) baseline.

This module provides the two entry points used by the unified baseline
harness:

* :func:`train_deep_sr` — generate CSCG forward-filter beliefs from
  training trajectories, fit a :class:`DeepSR` (DSR-Static) model with a
  reconstruction loss plus an auxiliary successor TD loss, and return the
  trained model together with training diagnostics.

* :func:`evaluate_deep_sr` — evaluate a trained DSR-Static model on test
  trajectories, computing position TV, position accuracy and state NLL
  against the CSCG oracle, following the exact pattern used by the PCA / SR
  evaluation in ``baselines/wbu_belief/run_experiment.py``.

The return formats mirror those of ``evaluate_beta_vae`` /
``train_beta_vae``: a metrics dict with keys ``position_tv``,
``position_accuracy``, ``state_nll``, ``total_params`` and ``online_dim``.

DSR-Static is a *belief-compression* baseline: like PCA and SR it reads the
CSCG clone posterior at each step, compresses it to a D-dimensional
successor feature vector and decodes it back.  It is therefore directly
comparable to those baselines and to UTR.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim

# Make the project root importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from utr_core.utr_loop import explicit_filter_batch
from utr_core.metrics import compute_tv

from baselines.wbu_belief.dataset import make_trajectory_splits
from baselines.wbu_belief.evaluate import cscg_position_belief
from baselines.deep_sr.dsr_model import DeepSR, DeepSRDynamic


# ======================================================================
# Belief-transition dataset construction
# ======================================================================


def _build_belief_transitions(
    beliefs: np.ndarray,
    obs: np.ndarray,
    actions: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Flatten belief trajectories into (b_t, o_t, b_{t+1}, o_{t+1}, a_t).

    Parameters
    ----------
    beliefs : (N, T, K) — CSCG forward-filter clone posteriors.
    obs : (N, T) — observation ids.
    actions : (N, T-1) — action ids.

    Returns
    -------
    dict of flat (M, ...) arrays with keys
        belief, obs, next_belief, next_obs, actions
    where M = N * (T - 1).
    """
    N, T, K = beliefs.shape
    b_t = beliefs[:, :-1, :].reshape(-1, K)
    b_next = beliefs[:, 1:, :].reshape(-1, K)
    o_t = obs[:, :-1].reshape(-1)
    o_next = obs[:, 1:].reshape(-1)
    a_t = actions.reshape(-1)
    return {
        "belief": b_t.astype(np.float32),
        "obs": o_t.astype(np.int64),
        "next_belief": b_next.astype(np.float32),
        "next_obs": o_next.astype(np.int64),
        "actions": a_t.astype(np.int64),
    }


def _compute_cscg_beliefs(
    cscg_model,
    trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_length: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the CSCG forward filter on a list of trajectories.

    Returns
    -------
    obs, actions, states, beliefs : arrays of shape (N, T), (N, T-1),
        (N, T), (N, T, K) respectively.
    """
    N = len(trajectories)
    T = min(len(trajectories[0][0]), max_length)
    K = cscg_model.K

    obs = np.zeros((N, T), dtype=np.int64)
    actions = np.zeros((N, T - 1), dtype=np.int64)
    states = np.zeros((N, T), dtype=np.int64)
    for i, (o, a, s) in enumerate(trajectories):
        obs[i, :T] = o[:T]
        actions[i, : T - 1] = a[: T - 1]
        states[i, :T] = s[:T]

    beliefs = explicit_filter_batch(cscg_model, obs, actions)  # (N, T, K)
    return obs, actions, states, beliefs


# ======================================================================
# Training (DSR-Static)
# ======================================================================


def train_deep_sr(
    env,
    cscg_model,
    d_complex: int = 16,
    seed: int = 42,
    n_train_traj: int = 20,
    n_val_traj: int = 3,
    n_test_traj: int = 5,
    traj_length: int = 500,
    epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 256,
    patience: int = 15,
    hidden_dim: int = 128,
    gamma: float = 0.95,
    td_weight: float = 0.1,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> Tuple[DeepSR, "TrajectorySplit", dict]:
    """Train a DSR-Static model on CSCG forward-filter beliefs.

    The pipeline mirrors :func:`train_wbu_belief_cscg`:
    1. Generate trajectory-level train/val/test splits.
    2. Run the CSCG forward filter to obtain clone-belief targets.
    3. Flatten to belief transitions and train the DeepSR autoencoder with
       a reconstruction loss (main) + successor TD loss (auxiliary).
    4. Early-stop on validation reconstruction loss.

    For a fair comparison with UTR (D complex coordinates == 2D real
    channels), the successor feature dimension is set to ``2 * d_complex``.

    Returns
    -------
    model : trained :class:`DeepSR`
    split : :class:`TrajectorySplit` with train/val/test
    training_info : dict with training history, timings and param counts
    """
    from baselines.wbu_belief.dataset import TrajectorySplit

    torch.manual_seed(seed)
    np.random.seed(seed)

    K = cscg_model.K
    n_obs = env.n_obs
    n_actions = env.n_actions
    feature_dim = 2 * d_complex  # match UTR's 2D real channels

    # 1. Trajectory splits
    split = make_trajectory_splits(
        env, n_train_traj, n_val_traj, n_test_traj, traj_length, seed
    )

    # 2. CSCG forward-filter beliefs
    if verbose:
        print("--- Pre-computing CSCG beliefs (train) ---")
    train_obs, train_act, _, train_beliefs = _compute_cscg_beliefs(
        cscg_model, split.train, traj_length
    )
    if verbose:
        print("--- Pre-computing CSCG beliefs (val) ---")
    val_obs, val_act, _, val_beliefs = _compute_cscg_beliefs(
        cscg_model, split.val, traj_length
    )

    # 3. Flatten to belief transitions
    train_trans = _build_belief_transitions(train_beliefs, train_obs, train_act)
    val_trans = _build_belief_transitions(val_beliefs, val_obs, val_act)

    def to_tensors(trans, device):
        return {
            "belief": torch.FloatTensor(trans["belief"]).to(device),
            "obs": torch.LongTensor(trans["obs"]).to(device),
            "next_belief": torch.FloatTensor(trans["next_belief"]).to(device),
            "next_obs": torch.LongTensor(trans["next_obs"]).to(device),
            "actions": torch.LongTensor(trans["actions"]).to(device),
        }

    train_t = to_tensors(train_trans, device)
    val_t = to_tensors(val_trans, device)
    n_train = train_t["belief"].shape[0]

    # 4. Build model
    model = DeepSR(
        K=K,
        n_obs=n_obs,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        gamma=gamma,
        td_weight=td_weight,
    ).to(device)

    if verbose:
        param_info = model.count_parameters()
        print(
            f"DeepSR (DSR-Static): D_complex={d_complex}, "
            f"feature_dim={feature_dim}, K={K}, n_obs={n_obs}"
        )
        print(
            f"  Parameters: total={param_info['total']} "
            f"(encoder={param_info['encoder']}, decoder={param_info['decoder']}, "
            f"feature_fn={param_info['feature_fn']})"
        )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_recon = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "train_recon": [], "train_td": [], "val_recon": []}

    t0 = time.time()
    n_batches = (n_train + batch_size - 1) // batch_size

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        epoch_loss = epoch_recon = epoch_td = 0.0
        perm = np.random.permutation(n_train)
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            if len(idx) == 0:
                continue
            batch = {k: v[idx] for k, v in train_t.items()}
            result = model.train_step(batch)
            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            epoch_loss += float(result["loss"].item())
            epoch_recon += result["recon_loss"]
            epoch_td += result["td_loss"]

        avg_loss = epoch_loss / max(n_batches, 1)
        avg_recon = epoch_recon / max(n_batches, 1)
        avg_td = epoch_td / max(n_batches, 1)
        history["train_loss"].append(avg_loss)
        history["train_recon"].append(avg_recon)
        history["train_td"].append(avg_td)

        # --- Validate ---
        model.eval()
        val_recon_sum = 0.0
        n_val_batches = 0
        n_val = val_t["belief"].shape[0]
        with torch.no_grad():
            for b in range(0, n_val, batch_size):
                idx = slice(b, min(b + batch_size, n_val))
                batch = {k: v[idx] for k, v in val_t.items()}
                result = model.train_step(batch)
                val_recon_sum += result["recon_loss"]
                n_val_batches += 1
        avg_val_recon = val_recon_sum / max(n_val_batches, 1)
        history["val_recon"].append(avg_val_recon)
        scheduler.step(avg_val_recon)

        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(
                f"  [DSR] Epoch {epoch+1}/{epochs}  "
                f"loss={avg_loss:.4f}  recon={avg_recon:.4f}  "
                f"td={avg_td:.4f}  val_recon={avg_val_recon:.4f}"
            )

        if avg_val_recon < best_val_recon:
            best_val_recon = avg_val_recon
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  [DSR] Early stopping at epoch {epoch+1}")
                break

    training_time = time.time() - t0

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    training_info = {
        "history": history,
        "best_val_recon": best_val_recon,
        "total_time_s": training_time,
        "parameters": model.count_parameters(),
        "feature_dim": feature_dim,
        "d_complex": d_complex,
    }
    return model, split, training_info


# ======================================================================
# Evaluation (DSR-Static)
# ======================================================================


def evaluate_deep_sr(
    model: DeepSR,
    test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cscg_model,
    cscg_mapping: Dict[Tuple[int, int], int],
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
    batch_size: int = 512,
) -> dict:
    """Evaluate a trained DSR-Static model on test trajectories.

    Follows the same pattern as ``run_pca_evaluation`` /
    ``evaluate_wbu_belief_cscg``:

    1. Run the CSCG forward filter on the test set -> reference clone
       beliefs and (oracle) position beliefs.
    2. For each step, encode the true CSCG clone belief to successor
       features and decode back to a reconstructed clone belief.
    3. Convert the reconstructed clone belief to a position belief via
       ``cscg_mapping``.
    4. Compute position TV (vs CSCG oracle), top-1 position accuracy and
       state NLL.

    Returns
    -------
    dict with keys: position_tv, position_accuracy, state_nll,
        total_params, online_dim (plus diagnostics).
    """
    n_states = len(env.free)
    K = cscg_model.K

    # CSCG oracle beliefs on the test set
    obs, actions, states, B_ref = _compute_cscg_beliefs(
        cscg_model, test_trajectories, max_traj_length
    )
    N, T = obs.shape
    cscg_pos = cscg_position_belief(B_ref, obs, cscg_mapping, n_states)  # (N, T, S)

    all_tv = []
    all_acc = []
    all_nll = []

    model.eval()
    with torch.no_grad():
        # Process all (n, t) steps in chunks for efficiency.
        b_flat = B_ref.reshape(N * T, K)
        o_flat = obs.reshape(N * T)
        dsr_beliefs = np.zeros((N * T, K), dtype=np.float64)
        for start in range(0, N * T, batch_size):
            end = min(start + batch_size, N * T)
            b_chunk = torch.FloatTensor(b_flat[start:end]).to(device)
            o_chunk = torch.LongTensor(o_flat[start:end]).to(device)
            z = model.encode(b_chunk, o_chunk)
            b_hat = model.decode(z, o_chunk)
            dsr_beliefs[start:end] = b_hat.cpu().numpy()

        dsr_beliefs = dsr_beliefs.reshape(N, T, K)

    # Convert reconstructed clone beliefs -> position beliefs and score.
    for n in range(N):
        for t in range(T):
            o = int(obs[n, t])
            dsr_pos = np.zeros(n_states, dtype=np.float64)
            for k in range(K):
                x = cscg_mapping.get((o, k), 0)
                dsr_pos[x] += dsr_beliefs[n, t, k]

            tv = compute_tv(
                cscg_pos[n, t].reshape(1, -1), dsr_pos.reshape(1, -1)
            )[0]
            all_tv.append(tv)

            pred = int(np.argmax(dsr_pos))
            all_acc.append(int(pred == int(states[n, t])))

            p = max(dsr_pos[int(states[n, t])], 1e-12)
            all_nll.append(-np.log(p))

    param_info = model.count_parameters()
    return {
        "position_tv": float(np.mean(all_tv)),
        "position_tv_std": float(np.std(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "total_params": param_info["total"],
        "online_dim": model.feature_dim,  # 2 * d_complex
        "feature_dim": model.feature_dim,
        "n_test_steps": len(all_tv),
    }


# ======================================================================
# Dynamic variant (DSR-Dynamic)
# ======================================================================


def train_deep_sr_dynamic(
    env,
    cscg_model,
    d_complex: int = 16,
    seed: int = 42,
    n_train_traj: int = 20,
    n_val_traj: int = 3,
    n_test_traj: int = 5,
    traj_length: int = 500,
    epochs: int = 100,
    lr: float = 3e-3,
    traj_batch_size: int = 8,
    seq_len: int = 50,
    patience: int = 20,
    hidden_dim: int = 128,
    gamma: float = 0.95,
    td_weight: float = 0.1,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> Tuple[DeepSRDynamic, "TrajectorySplit", dict]:
    """Train a DSR-Dynamic (recurrent) model on CSCG forward-filter beliefs.

    Mirrors :func:`train_wbu_belief_cscg`: the recurrent updater is trained
    with stop-gradient (no BPTT) to track the CSCG forward-filter beliefs,
    using a reconstruction loss (main) + successor TD loss (auxiliary).

    Returns
    -------
    model : trained :class:`DeepSRDynamic`
    split : :class:`TrajectorySplit`
    training_info : dict
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    K = cscg_model.K
    n_obs = env.n_obs
    n_actions = env.n_actions
    feature_dim = 2 * d_complex

    split = make_trajectory_splits(
        env, n_train_traj, n_val_traj, n_test_traj, traj_length, seed
    )

    if verbose:
        print("--- Pre-computing CSCG beliefs (train) ---")
    train_obs, train_act, _, train_beliefs = _compute_cscg_beliefs(
        cscg_model, split.train, traj_length
    )
    if verbose:
        print("--- Pre-computing CSCG beliefs (val) ---")
    val_obs, val_act, _, val_beliefs = _compute_cscg_beliefs(
        cscg_model, split.val, traj_length
    )

    train_obs_t = torch.LongTensor(train_obs).to(device)
    train_act_t = torch.LongTensor(train_act).to(device)
    train_beliefs_t = torch.FloatTensor(train_beliefs).to(device)
    val_obs_t = torch.LongTensor(val_obs).to(device)
    val_act_t = torch.LongTensor(val_act).to(device)
    val_beliefs_t = torch.FloatTensor(val_beliefs).to(device)

    model = DeepSRDynamic(
        K=K,
        n_obs=n_obs,
        n_actions=n_actions,
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        gamma=gamma,
        td_weight=td_weight,
    ).to(device)

    if verbose:
        param_info = model.count_parameters()
        print(
            f"DeepSR (DSR-Dynamic): D_complex={d_complex}, "
            f"feature_dim={feature_dim}, K={K}"
        )
        print(f"  Parameters: total={param_info['total']}")

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )

    best_val_recon = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_recon": [], "train_td": [], "val_recon": []}
    n_train = train_obs_t.shape[0]
    n_batches = (n_train + traj_batch_size - 1) // traj_batch_size

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        epoch_recon = epoch_td = 0.0
        n_b = 0
        perm = np.random.permutation(n_train)
        for b in range(n_batches):
            idx = perm[b * traj_batch_size : (b + 1) * traj_batch_size]
            batch = {
                "obs": train_obs_t[idx],
                "actions": train_act_t[idx],
                "states": torch.zeros(len(idx), train_obs_t.shape[1], dtype=torch.long, device=device),
            }
            result = model.train_step(batch, train_beliefs_t[idx], seq_len=seq_len)
            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            epoch_recon += result["recon_loss"]
            epoch_td += result["td_loss"]
            n_b += 1

        avg_recon = epoch_recon / max(n_b, 1)
        avg_td = epoch_td / max(n_b, 1)
        history["train_recon"].append(avg_recon)
        history["train_td"].append(avg_td)

        # Validate
        model.eval()
        val_recon = 0.0
        n_vb = 0
        with torch.no_grad():
            for b in range(0, val_obs_t.shape[0], traj_batch_size):
                end = min(b + traj_batch_size, val_obs_t.shape[0])
                batch = {
                    "obs": val_obs_t[b:end],
                    "actions": val_act_t[b:end],
                    "states": torch.zeros(end - b, val_obs_t.shape[1], dtype=torch.long, device=device),
                }
                result = model.train_step(batch, val_beliefs_t[b:end], seq_len=seq_len)
                val_recon += result["recon_loss"]
                n_vb += 1
        avg_val_recon = val_recon / max(n_vb, 1)
        history["val_recon"].append(avg_val_recon)
        scheduler.step(avg_val_recon)

        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(
                f"  [DSR-Dyn] Epoch {epoch+1}/{epochs}  "
                f"recon={avg_recon:.4f}  td={avg_td:.4f}  "
                f"val_recon={avg_val_recon:.4f}"
            )

        if avg_val_recon < best_val_recon:
            best_val_recon = avg_val_recon
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  [DSR-Dyn] Early stopping at epoch {epoch+1}")
                break

    training_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    training_info = {
        "history": history,
        "best_val_recon": best_val_recon,
        "total_time_s": training_time,
        "parameters": model.count_parameters(),
        "feature_dim": feature_dim,
        "d_complex": d_complex,
    }
    return model, split, training_info


def evaluate_deep_sr_dynamic(
    model: DeepSRDynamic,
    test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cscg_model,
    cscg_mapping: Dict[Tuple[int, int], int],
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
    batch_size: int = 8,
) -> dict:
    """Evaluate a trained DSR-Dynamic model on test trajectories.

    Runs the recurrent belief tracker (no privileged clone belief at
    inference) and computes position TV / accuracy / state NLL against the
    CSCG oracle, mirroring ``evaluate_wbu_belief_cscg``.
    """
    n_states = len(env.free)
    K = cscg_model.K

    obs, actions, states, B_ref = _compute_cscg_beliefs(
        cscg_model, test_trajectories, max_traj_length
    )
    N, T = obs.shape
    cscg_pos = cscg_position_belief(B_ref, obs, cscg_mapping, n_states)

    all_tv = []
    all_acc = []
    all_nll = []

    model.eval()
    with torch.no_grad():
        for n in range(N):
            obs_t = torch.LongTensor(obs[n:n + 1]).to(device)
            act_t = torch.LongTensor(actions[n:n + 1]).to(device)
            clone_beliefs = model.predict_clone_beliefs(obs_t, act_t)[0].cpu().numpy()

            for t in range(T):
                o = int(obs[n, t])
                dsr_pos = np.zeros(n_states, dtype=np.float64)
                for k in range(K):
                    x = cscg_mapping.get((o, k), 0)
                    dsr_pos[x] += clone_beliefs[t, k]

                tv = compute_tv(
                    cscg_pos[n, t].reshape(1, -1), dsr_pos.reshape(1, -1)
                )[0]
                all_tv.append(tv)

                pred = int(np.argmax(dsr_pos))
                all_acc.append(int(pred == int(states[n, t])))

                p = max(dsr_pos[int(states[n, t])], 1e-12)
                all_nll.append(-np.log(p))

    param_info = model.count_parameters()
    return {
        "position_tv": float(np.mean(all_tv)),
        "position_tv_std": float(np.std(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "total_params": param_info["total"],
        "online_dim": model.feature_dim,
        "feature_dim": model.feature_dim,
        "n_test_steps": len(all_tv),
    }

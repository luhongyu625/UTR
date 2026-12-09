"""Two-stage training pipeline for WBU-Belief.

Stage 1: Train latent POMDP model with privileged state access.
Stage 2: Train belief updater with frozen latent model, using
         exact Bayes update as target (no BPTT via stop-gradient).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from baselines.wbu_belief.dataset import (
    TransitionDataset,
    TrajectorySplit,
    make_trajectory_splits,
    trajectories_to_transitions,
)
from baselines.wbu_belief.wbu_model import WBUBelief, WBUBeliefCSCG


def train_latent_model(
    model: WBUBelief,
    split: TrajectorySplit,
    n_epochs: int = 100,
    lr: float = 1e-3,
    batch_size: int = 512,
    patience: int = 15,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> dict:
    """Stage 1: Train the latent POMDP model with privileged state access.

    Parameters
    ----------
    model : WBUBelief
    split : TrajectorySplit with train/val trajectories
    n_epochs : max training epochs
    lr : learning rate
    batch_size : minibatch size
    patience : early stopping patience on val state NLL
    device : torch device
    verbose : print progress

    Returns
    -------
    dict with training history and best metrics
    """
    train_ds = TransitionDataset(
        split.train, model.n_obs, model.n_actions, model.n_states
    )
    val_ds = TransitionDataset(
        split.val, model.n_obs, model.n_actions, model.n_states
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    optimizer = optim.Adam(model.latent_model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_nll = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_loss": [], "val_obs_acc": [], "val_state_acc": [], "val_nll": []}

    for epoch in range(n_epochs):
        # --- Train ---
        model.latent_model.train()
        epoch_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            states = batch["state"].squeeze(-1).to(device)
            obs = batch["obs"].squeeze(-1).to(device)
            actions = batch["action"].squeeze(-1).to(device)
            next_states = batch["next_state"].squeeze(-1).to(device)
            next_obs = batch["next_obs"].squeeze(-1).to(device)

            loss_dict = model.train_latent_model_step(
                states, obs, actions, next_states, next_obs
            )
            optimizer.zero_grad()
            loss_dict["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.latent_model.parameters(), 10.0)
            optimizer.step()

            epoch_loss += loss_dict["total_loss"].item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        history["train_loss"].append(avg_loss)

        # --- Validate ---
        model.latent_model.eval()
        val_obs_correct = 0
        val_state_correct = 0
        val_nll_sum = 0.0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                states = batch["state"].squeeze(-1).to(device)
                obs = batch["obs"].squeeze(-1).to(device)
                actions = batch["action"].squeeze(-1).to(device)
                next_states = batch["next_state"].squeeze(-1).to(device)
                next_obs = batch["next_obs"].squeeze(-1).to(device)

                preds = model.latent_model.predict_next(states, obs, actions)
                pred_obs = preds["next_obs_probs"].argmax(dim=-1)
                pred_state = preds["next_state_probs"].argmax(dim=-1)
                val_obs_correct += (pred_obs == next_obs).sum().item()
                val_state_correct += (pred_state == next_states).sum().item()

                obs_nll = -torch.log(
                    preds["next_obs_probs"].gather(1, next_obs.unsqueeze(1)).squeeze(1) + 1e-12
                ).mean().item()
                state_nll = -torch.log(
                    preds["next_state_probs"].gather(1, next_states.unsqueeze(1)).squeeze(1) + 1e-12
                ).mean().item()
                val_nll_sum += obs_nll + state_nll
                val_total += 1

        val_obs_acc = val_obs_correct / len(val_ds)
        val_state_acc = val_state_correct / len(val_ds)
        val_nll = val_nll_sum / max(val_total, 1)

        history["val_obs_acc"].append(val_obs_acc)
        history["val_state_acc"].append(val_state_acc)
        history["val_nll"].append(val_nll)

        scheduler.step(val_nll)

        if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
            print(
                f"  [Latent] Epoch {epoch+1}/{n_epochs}  "
                f"loss={avg_loss:.4f}  "
                f"val_obs_acc={val_obs_acc:.3f}  "
                f"val_state_acc={val_state_acc:.3f}  "
                f"val_nll={val_nll:.4f}"
            )

        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.clone() for k, v in model.latent_model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  [Latent] Early stopping at epoch {epoch+1}")
                break

    # Restore best
    if best_state is not None:
        model.latent_model.load_state_dict(best_state)

    return {
        "history": history,
        "best_val_nll": best_val_nll,
    }


def train_belief_updater(
    model: WBUBelief,
    split: TrajectorySplit,
    n_epochs: int = 100,
    lr: float = 3e-4,
    batch_size: int = 8,
    seq_len: int = 100,
    patience: int = 15,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> dict:
    """Stage 2: Train belief updater with frozen latent model.

    Uses trajectory-level batching (not transition-level) to maintain
    temporal structure. Stop-gradient prevents BPTT.

    Parameters
    ----------
    batch_size : number of trajectories per batch
    seq_len : max unrolled sequence length per training step
    """
    model.freeze_latent_model()
    latent_mats = model.get_frozen_latent_matrices(device)

    optimizer = optim.Adam(
        [p for p in model.belief_updater.parameters() if p.requires_grad], lr=lr
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    # Prepare trajectory tensors
    def to_batch(traj_list, start_idx, bs):
        obs_batch = []
        act_batch = []
        state_batch = []
        for i in range(start_idx, min(start_idx + bs, len(traj_list))):
            o, a, s = traj_list[i]
            obs_batch.append(o)
            act_batch.append(a)
            state_batch.append(s)
        # Pad to same length
        max_len = max(len(o) for o in obs_batch)
        obs_arr = np.zeros((len(obs_batch), max_len), dtype=np.int64)
        act_arr = np.zeros((len(obs_batch), max_len - 1), dtype=np.int64)
        state_arr = np.zeros((len(obs_batch), max_len), dtype=np.int64)
        for i, (o, a, s) in enumerate(zip(obs_batch, act_batch, state_batch)):
            obs_arr[i, :len(o)] = o
            act_arr[i, :len(a)] = a
            state_arr[i, :len(s)] = s
        return {
            "obs": torch.LongTensor(obs_arr).to(device),
            "actions": torch.LongTensor(act_arr).to(device),
            "states": torch.LongTensor(state_arr).to(device),
        }

    best_val_nll = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_kl": [], "train_nll": [], "val_nll": []}

    n_train_batches = (len(split.train) + batch_size - 1) // batch_size

    for epoch in range(n_epochs):
        # --- Train ---
        model.belief_updater.train()
        epoch_kl = 0.0
        epoch_nll = 0.0
        n_batches = 0

        # Shuffle training trajectory order
        perm = np.random.permutation(len(split.train))

        for b in range(n_train_batches):
            indices = perm[b * batch_size : (b + 1) * batch_size]
            traj_batch = [split.train[i] for i in indices]
            batch = to_batch(traj_batch, 0, len(traj_batch))

            result = model.train_belief_updater_step(batch, latent_mats, seq_len=seq_len)
            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.belief_updater.parameters(), 10.0)
            optimizer.step()

            epoch_kl += result["kl"]
            epoch_nll += result["position_nll"]
            n_batches += 1

        avg_kl = epoch_kl / max(n_batches, 1)
        avg_nll = epoch_nll / max(n_batches, 1)
        history["train_kl"].append(avg_kl)
        history["train_nll"].append(avg_nll)

        # --- Validate ---
        model.belief_updater.eval()
        val_nll = 0.0
        val_batches = 0
        with torch.no_grad():
            for b in range(0, len(split.val), batch_size):
                traj_batch = split.val[b : b + batch_size]
                batch = to_batch(traj_batch, 0, len(traj_batch))
                result = model.train_belief_updater_step(batch, latent_mats, seq_len=seq_len)
                val_nll += result["position_nll"]
                val_batches += 1

        val_nll = val_nll / max(val_batches, 1)
        history["val_nll"].append(val_nll)

        scheduler.step(val_nll)

        if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
            print(
                f"  [Updater] Epoch {epoch+1}/{n_epochs}  "
                f"kl={avg_kl:.4f}  "
                f"train_nll={avg_nll:.4f}  "
                f"val_nll={val_nll:.4f}"
            )

        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_state = {k: v.clone() for k, v in model.belief_updater.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  [Updater] Early stopping at epoch {epoch+1}")
                break

    # Restore best
    if best_state is not None:
        model.belief_updater.load_state_dict(best_state)

    return {
        "history": history,
        "best_val_nll": best_val_nll,
    }


def train_wbu_belief(
    env,
    d_complex: int = 16,
    k_lat: int = 32,
    seed: int = 42,
    n_train_traj: int = 35,
    n_val_traj: int = 5,
    n_test_traj: int = 10,
    traj_length: int = 2000,
    latent_epochs: int = 100,
    updater_epochs: int = 80,
    lr: float = 3e-4,
    batch_size: int = 512,
    traj_batch_size: int = 8,
    seq_len: int = 100,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> Tuple[WBUBelief, TrajectorySplit, dict]:
    """Full two-stage training pipeline.

    Returns
    -------
    model : trained WBUBelief
    split : TrajectorySplit with train/val/test
    training_info : dict with stage histories and parameter counts
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Generate trajectory splits
    split = make_trajectory_splits(
        env, n_train_traj, n_val_traj, n_test_traj, traj_length, seed
    )

    # Build model
    model = WBUBelief(
        n_states=len(env.free),
        n_obs=env.n_obs,
        n_actions=env.n_actions,
        d_complex=d_complex,
        k_lat=k_lat,
    ).to(device)

    if verbose:
        param_info = model.count_parameters()
        print(f"WBU-Belief: D={d_complex} (sub_belief={2*d_complex}), K_lat={k_lat}")
        print(f"  Parameters: total={param_info['total']}, "
              f"latent={param_info['latent_model']}, "
              f"updater={param_info['belief_updater']}")

    # Stage 1: Train latent model
    if verbose:
        print("\n=== Stage 1: Training latent POMDP (privileged state) ===")
    t0 = time.time()
    latent_result = train_latent_model(
        model, split,
        n_epochs=latent_epochs, lr=2e-3, batch_size=batch_size,
        device=device, verbose=verbose,
    )
    latent_time = time.time() - t0

    # Stage 2: Train belief updater
    if verbose:
        print("\n=== Stage 2: Training belief updater (frozen latent) ===")
    t0 = time.time()
    updater_result = train_belief_updater(
        model, split,
        n_epochs=updater_epochs, lr=3e-4,
        batch_size=traj_batch_size, seq_len=seq_len,
        device=device, verbose=verbose,
    )
    updater_time = time.time() - t0

    training_info = {
        "latent_training": latent_result,
        "updater_training": updater_result,
        "latent_time_s": latent_time,
        "updater_time_s": updater_time,
        "total_time_s": latent_time + updater_time,
        "parameters": model.count_parameters(),
    }

    return model, split, training_info


def train_wbu_belief_cscg(
    env,
    cscg_model,
    d_complex: int = 16,
    seed: int = 42,
    n_train_traj: int = 20,
    n_val_traj: int = 3,
    n_test_traj: int = 5,
    traj_length: int = 500,
    updater_epochs: int = 100,
    lr: float = 3e-3,
    traj_batch_size: int = 8,
    seq_len: int = 50,
    hidden_dim: int = 256,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> Tuple[WBUBeliefCSCG, TrajectorySplit, dict]:
    """Train WBU-Belief using CSCG's clone space as the latent space.

    This approach distills the CSCG forward filter into a neural network
    belief updater. The target at each time step is the exact CSCG Bayes
    posterior over clones, providing a well-structured training signal.

    No Stage 1 (latent POMDP training) is needed — the CSCG model provides
    the latent space directly. This gives WBU-Belief the best chance to
    succeed and provides a fair comparison with UTR.

    Returns
    -------
    model : trained WBUBeliefCSCG
    split : TrajectorySplit with train/val/test
    training_info : dict with training history and parameter counts
    """
    from utr_core.utr_loop import explicit_filter_batch

    torch.manual_seed(seed)
    np.random.seed(seed)

    K = cscg_model.K
    n_obs = env.n_obs
    n_actions = env.n_actions
    n_states = len(env.free)

    # Generate trajectory splits
    split = make_trajectory_splits(
        env, n_train_traj, n_val_traj, n_test_traj, traj_length, seed
    )

    # Build model
    model = WBUBeliefCSCG(
        n_obs=n_obs,
        n_actions=n_actions,
        K=K,
        d_complex=d_complex,
        hidden_dim=hidden_dim,
    ).to(device)

    if verbose:
        param_info = model.count_parameters()
        print(f"WBU-Belief (CSCG): D={d_complex} (sub_belief={2*d_complex}), K={K}")
        print(f"  Parameters: {param_info['total']}")

    # Pre-compute CSCG forward filter beliefs for training and validation
    def compute_cscg_beliefs(trajectories):
        """Run CSCG forward filter on trajectories and return beliefs."""
        N = len(trajectories)
        T = min(len(trajectories[0][0]), seq_len)
        obs = np.zeros((N, T), dtype=np.int64)
        actions = np.zeros((N, T - 1), dtype=np.int64)
        states = np.zeros((N, T), dtype=np.int64)
        for i, (o, a, s) in enumerate(trajectories):
            obs[i, :T] = o[:T]
            actions[i, :T - 1] = a[:T - 1]
            states[i, :T] = s[:T]

        beliefs = explicit_filter_batch(cscg_model, obs, actions)  # (N, T, K)
        return obs, actions, states, beliefs

    if verbose:
        print("\n--- Pre-computing CSCG beliefs (train) ---")
    train_obs, train_act, train_states, train_beliefs = compute_cscg_beliefs(split.train)

    if verbose:
        print("--- Pre-computing CSCG beliefs (val) ---")
    val_obs, val_act, val_states, val_beliefs = compute_cscg_beliefs(split.val)

    # Convert to tensors
    train_obs_t = torch.LongTensor(train_obs).to(device)
    train_act_t = torch.LongTensor(train_act).to(device)
    train_states_t = torch.LongTensor(train_states).to(device)
    train_beliefs_t = torch.FloatTensor(train_beliefs).to(device)

    val_obs_t = torch.LongTensor(val_obs).to(device)
    val_act_t = torch.LongTensor(val_act).to(device)
    val_states_t = torch.LongTensor(val_states).to(device)
    val_beliefs_t = torch.FloatTensor(val_beliefs).to(device)

    # Training loop
    optimizer = optim.Adam(model.belief_updater.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7
    )

    best_val_kl = float("inf")
    best_state = None
    no_improve = 0
    history = {"train_kl": [], "val_kl": []}
    n_train = train_obs_t.shape[0]
    n_batches = (n_train + traj_batch_size - 1) // traj_batch_size

    t0 = time.time()

    for epoch in range(updater_epochs):
        # --- Train ---
        model.belief_updater.train()
        epoch_kl = 0.0
        n_b = 0
        perm = np.random.permutation(n_train)

        for b in range(n_batches):
            indices = perm[b * traj_batch_size: (b + 1) * traj_batch_size]
            batch = {
                "obs": train_obs_t[indices],
                "actions": train_act_t[indices],
                "states": train_states_t[indices],
            }
            cscg_beliefs_batch = train_beliefs_t[indices]

            result = model.train_step(batch, cscg_beliefs_batch, seq_len=seq_len)
            optimizer.zero_grad()
            result["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.belief_updater.parameters(), 10.0)
            optimizer.step()

            epoch_kl += result["kl"]
            n_b += 1

        avg_train_kl = epoch_kl / max(n_b, 1)
        history["train_kl"].append(avg_train_kl)

        # --- Validate ---
        model.belief_updater.eval()
        val_kl = 0.0
        n_val_b = 0
        with torch.no_grad():
            for b in range(0, val_obs_t.shape[0], traj_batch_size):
                end = min(b + traj_batch_size, val_obs_t.shape[0])
                batch = {
                    "obs": val_obs_t[b:end],
                    "actions": val_act_t[b:end],
                    "states": val_states_t[b:end],
                }
                cscg_beliefs_batch = val_beliefs_t[b:end]
                result = model.train_step(batch, cscg_beliefs_batch, seq_len=seq_len)
                val_kl += result["kl"]
                n_val_b += 1

        avg_val_kl = val_kl / max(n_val_b, 1)
        history["val_kl"].append(avg_val_kl)
        scheduler.step(avg_val_kl)

        if verbose and (epoch % 10 == 0 or epoch == updater_epochs - 1):
            print(
                f"  [Updater] Epoch {epoch+1}/{updater_epochs}  "
                f"train_kl={avg_train_kl:.4f}  val_kl={avg_val_kl:.4f}"
            )

        if avg_val_kl < best_val_kl:
            best_val_kl = avg_val_kl
            best_state = {
                k: v.clone() for k, v in model.belief_updater.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 20:
                if verbose:
                    print(f"  [Updater] Early stopping at epoch {epoch+1}")
                break

    training_time = time.time() - t0

    # Restore best
    if best_state is not None:
        model.belief_updater.load_state_dict(best_state)

    training_info = {
        "updater_training": {"history": history, "best_val_kl": best_val_kl},
        "total_time_s": training_time,
        "parameters": model.count_parameters(),
    }

    return model, split, training_info

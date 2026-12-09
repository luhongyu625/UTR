"""Ablation models for WBU-Belief comparison.

Ablation 1: Observation-only MLP — o_t → p(x_t)
    Tests whether current observation alone is sufficient for position prediction.

Ablation 2: GRU state predictor — recurrent model with position supervision only
    Tests whether a generic recurrent model (without latent POMDP structure)
    can track belief. No KL loss, no latent model, no privileged state.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ======================================================================
# Ablation 1: Observation-only MLP
# ======================================================================


class ObsOnlyMLP(nn.Module):
    """Simple MLP: o_t → p(x_t).

    Maps observation to position distribution using a lookup table
    learned from training data.
    """

    def __init__(self, n_obs: int, n_states: int):
        super().__init__()
        self.n_obs = n_obs
        self.n_states = n_states
        # Learnable lookup table: (n_obs, n_states)
        self.obs_to_state = nn.Parameter(
            torch.zeros(n_obs, n_states)
        )
        nn.init.xavier_uniform_(self.obs_to_state)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return position distribution given observation.

        Parameters
        ----------
        obs : (B,) LongTensor — observation indices

        Returns
        -------
        state_probs : (B, n_states) — position probability distribution
        """
        return F.softmax(self.obs_to_state[obs], dim=-1)

    def predict_positions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Predict positions for a sequence (actions ignored)."""
        B, T = obs.shape
        all_probs = []
        for t in range(T):
            all_probs.append(self.forward(obs[:, t]))
        return torch.stack(all_probs, dim=1)  # (B, T, n_states)


def train_obs_only_mlp(
    trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_obs: int,
    n_states: int,
    n_epochs: int = 50,
    lr: float = 1e-2,
    device: torch.device = torch.device("cpu"),
) -> ObsOnlyMLP:
    """Train observation-only MLP on training trajectories."""
    model = ObsOnlyMLP(n_obs, n_states).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Collect all (obs, state) pairs
    all_obs = []
    all_states = []
    for obs_arr, act_arr, state_arr in trajectories:
        T = len(obs_arr)
        all_obs.extend(obs_arr.tolist())
        all_states.extend(state_arr.tolist())

    obs_tensor = torch.LongTensor(all_obs).to(device)
    state_tensor = torch.LongTensor(all_states).to(device)

    for epoch in range(n_epochs):
        optimizer.zero_grad()
        pred = model(obs_tensor)
        loss = F.nll_loss(torch.log(pred + 1e-12), state_tensor)
        loss.backward()
        optimizer.step()

    return model


# ======================================================================
# Ablation 2: GRU state predictor (no latent model, no KL loss)
# ======================================================================


class GRUStatePredictor(nn.Module):
    """GRU-based recurrent state predictor.

    beta_{t+1} = GRU(beta_t, a_t, o_{t+1})
    p(x_t) = softmax(W @ beta_t + b)

    Trained with position NLL only — no latent model, no KL loss,
    no privileged state access.
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        n_states: int,
        hidden_dim: int = 64,
        n_layers: int = 1,
    ):
        super().__init__()
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.n_states = n_states
        self.hidden_dim = hidden_dim

        # Input: action one-hot + observation one-hot
        input_dim = n_actions + n_obs
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
        )
        self.state_head = nn.Linear(hidden_dim, n_states)
        self.beta_init = nn.Parameter(torch.zeros(n_layers, 1, hidden_dim))
        nn.init.normal_(self.beta_init, std=0.02)

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Run forward pass and return position predictions.

        Parameters
        ----------
        obs : (B, T) LongTensor — observation sequence
        actions : (B, T-1) LongTensor — action sequence

        Returns
        -------
        state_probs : (B, T, n_states) — position probability at each step
        """
        B, T = obs.shape
        device = obs.device

        # Build input sequence: at t=0, use dummy action + first obs
        # at t>0, use actions[t-1] + obs[t]
        a_onehot = F.one_hot(actions, self.n_actions).float()  # (B, T-1, A)
        o_onehot = F.one_hot(obs, self.n_obs).float()  # (B, T, O)

        # First input: dummy action (zeros) + first obs
        dummy_action = torch.zeros(B, 1, self.n_actions, device=device)
        inputs = torch.cat([dummy_action, a_onehot], dim=1)  # (B, T, A)
        inputs = torch.cat([inputs, o_onehot], dim=-1)  # (B, T, A+O)

        # Expand initial hidden state for batch
        h0 = self.beta_init.expand(-1, B, -1).contiguous()

        # GRU forward
        gru_out, _ = self.gru(inputs, h0)  # (B, T, hidden_dim)

        # Position prediction
        state_logits = self.state_head(gru_out)  # (B, T, n_states)
        state_probs = F.softmax(state_logits, dim=-1)

        return state_probs

    def predict_positions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Predict positions for evaluation."""
        return self.forward(obs, actions)


def train_gru_predictor(
    trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    n_obs: int,
    n_actions: int,
    n_states: int,
    hidden_dim: int = 64,
    n_epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 8,
    seq_len: int = 100,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> GRUStatePredictor:
    """Train GRU state predictor on training trajectories."""
    model = GRUStatePredictor(
        n_obs, n_actions, n_states, hidden_dim
    ).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    def to_batch(traj_list):
        obs_batch = []
        act_batch = []
        state_batch = []
        for o, a, s in traj_list:
            obs_batch.append(o)
            act_batch.append(a)
            state_batch.append(s)
        max_len = min(max(len(o) for o in obs_batch), seq_len)
        obs_arr = np.zeros((len(obs_batch), max_len), dtype=np.int64)
        act_arr = np.zeros((len(obs_batch), max_len - 1), dtype=np.int64)
        state_arr = np.zeros((len(obs_batch), max_len), dtype=np.int64)
        for i, (o, a, s) in enumerate(zip(obs_batch, act_batch, state_batch)):
            obs_arr[i, :len(o[:max_len])] = o[:max_len]
            act_arr[i, :len(a[:max_len-1])] = a[:max_len-1]
            state_arr[i, :len(s[:max_len])] = s[:max_len]
        return {
            "obs": torch.LongTensor(obs_arr).to(device),
            "actions": torch.LongTensor(act_arr).to(device),
            "states": torch.LongTensor(state_arr).to(device),
        }

    n_batches = (len(trajectories) + batch_size - 1) // batch_size

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0
        perm = np.random.permutation(len(trajectories))

        for b in range(n_batches):
            indices = perm[b * batch_size: (b + 1) * batch_size]
            traj_batch = [trajectories[i] for i in indices]
            batch = to_batch(traj_batch)

            state_probs = model(batch["obs"], batch["actions"])

            # Position NLL loss
            B, T, S = state_probs.shape
            log_probs = torch.log(state_probs + 1e-12)
            loss = F.nll_loss(
                log_probs.reshape(-1, S),
                batch["states"].reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(n_batches, 1)
        if verbose and (epoch % 10 == 0 or epoch == n_epochs - 1):
            print(f"  [GRU] Epoch {epoch+1}/{n_epochs}  loss={avg_loss:.4f}")

    return model


def evaluate_ablation(
    model,
    test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    env,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
    model_type: str = "obs_only",
) -> dict:
    """Evaluate an ablation model on test trajectories.

    Parameters
    ----------
    model : ObsOnlyMLP or GRUStatePredictor
    model_type : "obs_only" or "gru"
    """
    from utr_core.metrics import compute_tv

    n_states = len(env.free)
    all_accuracy = []
    all_nll = []
    all_brier = []

    model.eval()
    with torch.no_grad():
        for obs_arr, act_arr, state_arr in test_trajectories:
            T = min(len(obs_arr), max_traj_length)
            obs_t = torch.LongTensor(obs_arr[:T]).unsqueeze(0).to(device)
            act_t = torch.LongTensor(act_arr[:T-1]).unsqueeze(0).to(device)

            pos_probs = model.predict_positions(obs_t, act_t)
            pos_probs = pos_probs[0].cpu().numpy()  # (T, n_states)

            true_states = state_arr[:T]
            pred_states = np.argmax(pos_probs, axis=1)

            all_accuracy.extend((pred_states == true_states).tolist())

            for t in range(T):
                p = max(pos_probs[t, true_states[t]], 1e-12)
                all_nll.append(-np.log(p))

                onehot = np.zeros(n_states)
                onehot[true_states[t]] = 1.0
                brier = np.sum((pos_probs[t] - onehot) ** 2) / n_states
                all_brier.append(brier)

    # Count parameters
    if hasattr(model, "parameters"):
        total_params = sum(p.numel() for p in model.parameters())
    else:
        total_params = 0

    return {
        "position_accuracy": float(np.mean(all_accuracy)),
        "state_nll": float(np.mean(all_nll)),
        "brier_score": float(np.mean(all_brier)),
        "total_params": total_params,
        "model_type": model_type,
    }

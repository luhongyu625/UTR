"""WBU-Belief: Combined model for offline belief representation evaluation.

Combines the latent POMDP model (Stage 1) and sub-belief updater (Stage 2)
into a single interface for training and evaluation.

Naming convention: WBU-Belief (offline adaptation of Avalos et al., 2024).
Does NOT include actor-critic policy optimization or reward model.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.wbu_belief.belief_updater import (
    BeliefUpdater,
    compute_bayes_target,
    compute_belief_loss,
)
from baselines.wbu_belief.latent_model import LatentPOMDP


class WBUBelief(nn.Module):
    """WBU-Belief: offline adaptation of the Wasserstein Belief Updater.

    Parameters
    ----------
    n_states : int
        Number of physical states (grid positions).
    n_obs : int
        Number of observation symbols.
    n_actions : int
        Number of discrete actions.
    d_complex : int
        UTR's D complex coordinates; WBU sub-belief dimension = 2*D.
    k_lat : int
        Number of latent states in the learned POMDP.
    hidden_dim : int
        Hidden layer width for encoder and updater.
    """

    def __init__(
        self,
        n_states: int,
        n_obs: int,
        n_actions: int,
        d_complex: int = 16,
        k_lat: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.n_states = n_states
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.d_complex = d_complex
        self.sub_belief_dim = 2 * d_complex  # match UTR's 2D real channels
        self.k_lat = k_lat

        # Stage 1: Latent POMDP (trained with privileged state)
        self.latent_model = LatentPOMDP(
            n_states=n_states,
            n_obs=n_obs,
            n_actions=n_actions,
            k_lat=k_lat,
            hidden_dim=hidden_dim,
        )

        # Stage 2: Belief updater (no privileged state at inference)
        self.belief_updater = BeliefUpdater(
            sub_belief_dim=self.sub_belief_dim,
            n_actions=n_actions,
            n_obs=n_obs,
            k_lat=k_lat,
            hidden_dim=hidden_dim,
        )

    # ------------------------------------------------------------------
    # Stage 1: Latent model training
    # ------------------------------------------------------------------

    def train_latent_model_step(
        self,
        states: torch.Tensor,
        obs: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        next_obs: torch.Tensor,
    ) -> dict:
        """One gradient step for the latent POMDP model."""
        return self.latent_model.compute_loss(
            states, obs, actions, next_states, next_obs
        )

    def freeze_latent_model(self) -> None:
        """Freeze latent model parameters for Stage 2 training."""
        for p in self.latent_model.parameters():
            p.requires_grad = False

    def get_frozen_latent_matrices(self, device: torch.device) -> dict:
        """Extract transition and observation matrices from frozen latent model."""
        with torch.no_grad():
            trans_matrices = torch.stack(
                [self.latent_model.get_transition_matrix(a) for a in range(self.n_actions)]
            ).to(device)
            obs_matrix = self.latent_model.get_obs_matrix().to(device)
            state_decode_matrix = self.latent_model.get_state_decode_matrix().to(device)
        return {
            "trans_matrices": trans_matrices,
            "obs_matrix": obs_matrix,
            "state_decode_matrix": state_decode_matrix,
        }

    # ------------------------------------------------------------------
    # Stage 2: Belief updater training
    # ------------------------------------------------------------------

    def train_belief_updater_step(
        self,
        batch: dict,
        latent_matrices: dict,
        seq_len: int = 50,
    ) -> dict:
        """Train belief updater on a batch of sequences.

        KEY FIX: Uses the encoder's privileged output (which has access to
        true states) to compute the Bayes target, instead of bootstrapping
        from the updater's own (potentially wrong) belief. This follows the
        original WBU methodology: the target is the exact Bayes update
        computed from the ground-truth latent distribution.

        Uses truncated BPTT with stop-gradient: beta_t is detached before
        feeding to the updater, so gradients do not flow across time steps.

        Parameters
        ----------
        batch : dict with keys 'obs', 'actions', 'states' (B, T) tensors
        latent_matrices : dict from get_frozen_latent_matrices
        seq_len : int
            Maximum sequence length for unrolled training (truncated).

        Returns
        -------
        dict with 'loss', 'kl', 'position_nll'
        """
        device = batch["obs"].device
        B, T = batch["obs"].shape
        T = min(T, seq_len)

        trans_mats = latent_matrices["trans_matrices"]
        obs_mat = latent_matrices["obs_matrix"]
        state_dec_mat = latent_matrices["state_decode_matrix"]

        # Initialize sub-belief at episode start
        beta = self.belief_updater.init_belief(B, device)

        # Incorporate first observation (no action needed at t=0)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta, belief = self.belief_updater.update(
            beta, dummy_action, batch["obs"][:, 0], detach=True
        )

        loss_accum = torch.tensor(0.0, device=device)
        total_kl = 0.0
        total_nll = 0.0
        n_steps = 0

        # Initial belief loss: match encoder's privileged output at t=0
        with torch.no_grad():
            enc_belief_0 = self.latent_model.encode(
                batch["states"][:, 0], batch["obs"][:, 0]
            )
        init_kl = compute_belief_loss(belief, enc_belief_0)
        loss_accum = loss_accum + init_kl
        total_kl += init_kl.item()

        # Position NLL at t=0
        state_probs_0 = belief @ state_dec_mat
        nll_0 = -torch.log(
            state_probs_0.gather(1, batch["states"][:, 0].unsqueeze(1)).squeeze(1) + 1e-12
        ).mean()
        loss_accum = loss_accum + nll_0
        total_nll += nll_0.item()
        n_steps += 1

        for t in range(T - 1):
            actions_t = batch["actions"][:, t]
            next_obs_t = batch["obs"][:, t + 1]
            true_states_t = batch["states"][:, t + 1]

            # KEY FIX: Use encoder's privileged output to compute Bayes target
            # The encoder has access to the true state, so its output is the
            # "ground truth" latent distribution. The Bayes update from this
            # distribution is the target the updater should learn to predict.
            with torch.no_grad():
                enc_belief_t = self.latent_model.encode(
                    batch["states"][:, t], batch["obs"][:, t]
                )
                bayes_target = compute_bayes_target(
                    enc_belief_t,  # encoder output, not updater's belief
                    actions_t,
                    next_obs_t,
                    trans_mats,
                    obs_mat,
                )

            # Updater step (with stop-gradient on beta_t)
            beta, belief = self.belief_updater.update(
                beta, actions_t, next_obs_t, detach=True
            )

            # KL loss (keeps gradient through belief_updater)
            kl_loss = compute_belief_loss(belief, bayes_target)
            loss_accum = loss_accum + kl_loss
            total_kl += kl_loss.item()

            # Position NLL (auxiliary, using state decoder)
            state_probs = belief @ state_dec_mat  # (B, n_states)
            nll = -torch.log(
                state_probs.gather(1, true_states_t.unsqueeze(1)).squeeze(1) + 1e-12
            ).mean()
            loss_accum = loss_accum + 1.0 * nll
            total_nll += nll.item()

            n_steps += 1

        loss_accum = loss_accum / n_steps

        return {
            "loss": loss_accum,
            "kl": float(total_kl / max(n_steps, 1)),
            "position_nll": float(total_nll / max(n_steps, 1)),
        }

    # ------------------------------------------------------------------
    # Inference: recursive belief tracking without privileged state
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_positions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        states: torch.Tensor,
    ) -> dict:
        """Run recursive belief tracking and predict positions.

        This is the main evaluation function. No privileged state access.
        Belief is initialized at episode start and recursively updated.

        Parameters
        ----------
        obs : (B, T) LongTensor — observation sequence
        actions : (B, T-1) LongTensor — action sequence
        states : (B, T) LongTensor — true states (for evaluation only)

        Returns
        -------
        dict with position predictions, beliefs, and metrics
        """
        device = obs.device
        B, T = obs.shape

        latent_mats = self.get_frozen_latent_matrices(device)
        state_dec_mat = latent_mats["state_decode_matrix"]

        beta = self.belief_updater.init_belief(B, device)

        all_position_probs = []
        all_beliefs = []

        for t in range(T):
            if t == 0:
                # Incorporate first observation (no action at t=0)
                dummy_action = torch.zeros(B, dtype=torch.long, device=device)
                beta, belief = self.belief_updater.update(
                    beta, dummy_action, obs[:, 0], detach=True,
                )
            else:
                # Recursive update using previous action and current observation
                beta, belief = self.belief_updater.update(
                    beta,
                    actions[:, t - 1],
                    obs[:, t],
                    detach=True,
                )

            # Predict position distribution
            position_probs = belief @ state_dec_mat  # (B, n_states)
            all_position_probs.append(position_probs)
            all_beliefs.append(belief)

        position_probs = torch.stack(all_position_probs, dim=1)  # (B, T, n_states)
        beliefs = torch.stack(all_beliefs, dim=1)  # (B, T, k_lat)

        return {
            "position_probs": position_probs,
            "beliefs": beliefs,
            "true_states": states,
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        latent_params = sum(p.numel() for p in self.latent_model.parameters())
        updater_params = sum(p.numel() for p in self.belief_updater.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "latent_model": latent_params,
            "belief_updater": updater_params,
        }

    @torch.no_grad()
    def measure_inference_time(
        self, obs: torch.Tensor, actions: torch.Tensor, n_warmup: int = 5
    ) -> float:
        """Measure average per-step inference time in milliseconds."""
        device = obs.device
        B, T = obs.shape

        # Warmup
        for _ in range(n_warmup):
            beta = self.belief_updater.init_belief(B, device)
            dummy_action = torch.zeros(B, dtype=torch.long, device=device)
            beta, _ = self.belief_updater.update(beta, dummy_action, obs[:, 0], detach=True)
            for t in range(1, min(T, 10)):
                beta, _ = self.belief_updater.update(
                    beta, actions[:, t - 1], obs[:, t], detach=True
                )

        # Timed run
        start = time.perf_counter()
        beta = self.belief_updater.init_belief(B, device)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta, _ = self.belief_updater.update(beta, dummy_action, obs[:, 0], detach=True)
        for t in range(1, T):
            beta, _ = self.belief_updater.update(
                beta, actions[:, t - 1], obs[:, t], detach=True
            )
        elapsed = time.perf_counter() - start

        return (elapsed / max(T - 1, 1)) * 1000  # ms per step


class WBUBeliefCSCG(nn.Module):
    """WBU-Belief using CSCG's clone space as the latent space.

    Instead of learning a latent POMDP from scratch (which suffers from
    approximation errors in transition/observation matrices), this version
    uses the pre-trained CSCG model's clone space as the latent space.

    The neural belief updater learns to track CSCG clone beliefs using only
    observations and actions (no privileged state access at inference).

    This provides a fair comparison with UTR: both use CSCG as the base
    model, but UTR uses algebraic RFF encoding/decoding while WBU-Belief
    uses a neural network belief tracker with stop-gradient (no BPTT).

    Parameters
    ----------
    n_obs : int — number of observation symbols
    n_actions : int — number of discrete actions
    K : int — number of CSCG clones (latent space dimension)
    d_complex : int — UTR's D complex coordinates; sub_belief_dim = 2*D
    hidden_dim : int — hidden layer width for the updater MLP
    """

    def __init__(
        self,
        n_obs: int,
        n_actions: int,
        K: int,
        d_complex: int = 16,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.K = K
        self.d_complex = d_complex
        self.sub_belief_dim = 2 * d_complex

        # Belief updater: same architecture as WBUBelief, but outputs K clones
        self.belief_updater = BeliefUpdater(
            sub_belief_dim=self.sub_belief_dim,
            n_actions=n_actions,
            n_obs=n_obs,
            k_lat=K,
            hidden_dim=hidden_dim,
        )

    def train_step(
        self,
        batch: dict,
        cscg_beliefs: torch.Tensor,
        seq_len: int = 50,
    ) -> dict:
        """Train one step using pre-computed CSCG beliefs as targets.

        The target at each time step is the CSCG forward filter belief
        (exact Bayes posterior over clones). The updater learns to
        approximate this without privileged state access.

        Parameters
        ----------
        batch : dict with 'obs', 'actions', 'states' (B, T) tensors
        cscg_beliefs : (B, T, K) — pre-computed CSCG forward filter beliefs
        seq_len : max sequence length for truncated unrolling

        Returns
        -------
        dict with 'loss', 'kl'
        """
        device = batch["obs"].device
        B, T = batch["obs"].shape
        T = min(T, seq_len)

        # Initialize sub-belief at episode start
        beta = self.belief_updater.init_belief(B, device)

        # Incorporate first observation (no action at t=0)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta, belief = self.belief_updater.update(
            beta, dummy_action, batch["obs"][:, 0], detach=True
        )

        loss_accum = torch.tensor(0.0, device=device)
        total_kl = 0.0
        n_steps = 0

        # t=0: match CSCG belief at t=0
        target_0 = cscg_beliefs[:, 0]  # (B, K)
        kl_0 = compute_belief_loss(belief, target_0)
        loss_accum = loss_accum + kl_0
        total_kl += kl_0.item()
        n_steps += 1

        for t in range(T - 1):
            # Updater step (stop-gradient on beta_t, no BPTT)
            beta, belief = self.belief_updater.update(
                beta, batch["actions"][:, t], batch["obs"][:, t + 1], detach=True
            )

            # Target: CSCG forward filter belief at t+1
            target_t1 = cscg_beliefs[:, t + 1]  # (B, K)

            # KL loss
            kl_loss = compute_belief_loss(belief, target_t1)
            loss_accum = loss_accum + kl_loss
            total_kl += kl_loss.item()

            n_steps += 1

        loss_accum = loss_accum / n_steps

        return {
            "loss": loss_accum,
            "kl": float(total_kl / max(n_steps, 1)),
            "position_nll": 0.0,
        }

    @torch.no_grad()
    def predict_clone_beliefs(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Run recursive belief tracking and return clone beliefs.

        Parameters
        ----------
        obs : (B, T) LongTensor
        actions : (B, T-1) LongTensor

        Returns
        -------
        clone_beliefs : (B, T, K) — predicted clone belief at each step
        """
        device = obs.device
        B, T = obs.shape

        beta = self.belief_updater.init_belief(B, device)
        all_beliefs = []

        for t in range(T):
            if t == 0:
                dummy_action = torch.zeros(B, dtype=torch.long, device=device)
                beta, belief = self.belief_updater.update(
                    beta, dummy_action, obs[:, 0], detach=True
                )
            else:
                beta, belief = self.belief_updater.update(
                    beta, actions[:, t - 1], obs[:, t], detach=True
                )
            all_beliefs.append(belief)

        return torch.stack(all_beliefs, dim=1)  # (B, T, K)

    @torch.no_grad()
    def predict_positions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        cscg_mapping: Dict[Tuple[int, int], int],
        n_states: int,
    ) -> torch.Tensor:
        """Predict position beliefs using CSCG clone-to-position mapping.

        p_WBU(x_t) = sum_{k: loc(o,k)=x_t} b_t(k)

        Parameters
        ----------
        obs : (B, T) LongTensor
        actions : (B, T-1) LongTensor
        cscg_mapping : dict (obs, clone) -> position index
        n_states : int

        Returns
        -------
        position_probs : (B, T, n_states)
        """
        device = obs.device
        B, T = obs.shape

        clone_beliefs = self.predict_clone_beliefs(obs, actions)  # (B, T, K)
        clone_beliefs_np = clone_beliefs.cpu().numpy()
        obs_np = obs.cpu().numpy()

        position_probs = np.zeros((B, T, n_states), dtype=np.float64)
        for b in range(B):
            for t in range(T):
                o = int(obs_np[b, t])
                for k in range(self.K):
                    x = cscg_mapping.get((o, k), 0)
                    position_probs[b, t, x] += clone_beliefs_np[b, t, k]

        return torch.from_numpy(position_probs).to(device)

    def count_parameters(self) -> dict:
        """Count parameters."""
        total = sum(p.numel() for p in self.parameters())
        return {
            "total": total,
            "trainable": total,
            "latent_model": 0,
            "belief_updater": total,
        }

    @torch.no_grad()
    def measure_inference_time(
        self, obs: torch.Tensor, actions: torch.Tensor, n_warmup: int = 5
    ) -> float:
        """Measure average per-step inference time in milliseconds."""
        device = obs.device
        B, T = obs.shape

        for _ in range(n_warmup):
            beta = self.belief_updater.init_belief(B, device)
            dummy_action = torch.zeros(B, dtype=torch.long, device=device)
            beta, _ = self.belief_updater.update(beta, dummy_action, obs[:, 0], detach=True)
            for t in range(1, min(T, 10)):
                beta, _ = self.belief_updater.update(
                    beta, actions[:, t - 1], obs[:, t], detach=True
                )

        start = time.perf_counter()
        beta = self.belief_updater.init_belief(B, device)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta, _ = self.belief_updater.update(beta, dummy_action, obs[:, 0], detach=True)
        for t in range(1, T):
            beta, _ = self.belief_updater.update(
                beta, actions[:, t - 1], obs[:, t], detach=True
            )
        elapsed = time.perf_counter() - start

        return (elapsed / max(T - 1, 1)) * 1000

r"""Deep Successor Representation (DSR) models for CSCG belief compression.

This module implements a modern neural replacement for the classical
Successor Representation (Dayan, 1993; Stachenfeld et al., 2017).

Two variants are provided:

* :class:`DeepSR` (DSR-Static) — a nonlinear autoencoder that compresses
  CSCG clone beliefs into a D-dimensional *successor feature* space and
  decodes them back. The successor structure is enforced as an auxiliary
  temporal-difference (TD) loss:

      psi(b_t) ~= phi(b_t) + gamma * psi(b_{t+1})

  This is directly comparable to the PCA / SR belief-compression baselines.

* :class:`DeepSRDynamic` (DSR-Dynamic) — a recurrent variant that tracks
  beliefs over time from observations and actions only (no privileged clone
  belief at inference), similar to how WBU-Belief tracks beliefs.

The successor feature constraint follows Kulkarni et al. (2016) "Deep
Successor Reinforcement Learning" and Barreto et al. (2017) "Successor
Features for Transfer in Reinforcement Learning", adapted here to the
CSCG clone-belief setting used by the UTR project.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Shared building blocks
# ======================================================================


def _mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    n_hidden: int = 2,
) -> nn.Sequential:
    """Build an MLP with SiLU activations and LayerNorm.

    Architecture: [Linear -> SiLU -> LayerNorm] x n_hidden -> Linear(out_dim)
    """
    layers = []
    d = in_dim
    for _ in range(n_hidden):
        layers.append(nn.Linear(d, hidden_dim))
        layers.append(nn.SiLU())
        layers.append(nn.LayerNorm(hidden_dim))
        d = hidden_dim
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


# ======================================================================
# DSR-Static
# ======================================================================


class DeepSR(nn.Module):
    """Deep Successor Representation (static belief-compression variant).

    Learns a successor feature map ``psi(b_t) -> R^D`` that compresses a
    CSCG clone belief ``b_t`` (conditioned on the current observation
    ``o_t``) into a D-dimensional successor feature vector, together with a
    decoder that reconstructs the clone belief from the successor features.

    The model is trained with a reconstruction loss (main) and a successor
    TD loss (auxiliary):

        recon :  b_hat_t = decode(psi(b_t), o_t)            ~ b_t
        TD    :  psi(b_t) ~ phi(b_t) + gamma * psi(b_{t+1})

    where ``phi(.)`` is a learned immediate-feature function (the "reward"
    features of successor-feature theory) and ``gamma`` is the discount.

    Parameters
    ----------
    K : int
        Number of CSCG clones (dimensionality of the clone belief vector).
    n_obs : int
        Number of observation symbols.
    feature_dim : int
        Dimensionality ``D`` of the successor feature space.  For fair
        comparison with UTR (D complex coordinates == 2D real channels),
        pass ``feature_dim = 2 * D_complex``.
    hidden_dim : int
        Hidden layer width of the encoder / decoder MLPs.
    gamma : float
        Temporal discount factor for the successor TD loss.
    td_weight : float
        Weight of the auxiliary TD loss (the reconstruction loss has
        weight 1.0).
    """

    def __init__(
        self,
        K: int,
        n_obs: int,
        feature_dim: int,
        hidden_dim: int = 128,
        gamma: float = 0.95,
        td_weight: float = 0.1,
    ):
        super().__init__()
        self.K = K
        self.n_obs = n_obs
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.td_weight = td_weight

        enc_in = K + n_obs
        dec_in = feature_dim + n_obs

        # Encoder: psi(b_t, o_t) -> R^D  (successor features)
        self.encoder = _mlp(enc_in, hidden_dim, feature_dim, n_hidden=2)

        # Decoder: (z, o_t) -> K-dim logits -> softmax clone belief
        self.decoder = _mlp(dec_in, hidden_dim, K, n_hidden=2)

        # Immediate-feature function phi(b_t, o_t) -> R^D  (reward features)
        self.feature_fn = _mlp(enc_in, hidden_dim, feature_dim, n_hidden=1)

    # ------------------------------------------------------------------
    # Observation one-hot helper
    # ------------------------------------------------------------------

    def _obs_onehot(self, obs: torch.Tensor) -> torch.Tensor:
        return F.one_hot(obs.long(), self.n_obs).float()

    # ------------------------------------------------------------------
    # Encode / Decode / Features
    # ------------------------------------------------------------------

    def encode(self, belief: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Encode a clone belief into D-dim successor features.

        Parameters
        ----------
        belief : (B, K) float — CSCG clone posterior (a probability vector).
        obs : (B,) long — observation index at this step.

        Returns
        -------
        z : (B, feature_dim) — successor features psi(b_t).
        """
        x = torch.cat([belief, self._obs_onehot(obs)], dim=-1)
        return self.encoder(x)

    def decode(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Decode successor features back to a clone belief distribution.

        Parameters
        ----------
        z : (B, feature_dim) — successor features.
        obs : (B,) long — observation index at this step.

        Returns
        -------
        b_hat : (B, K) — reconstructed clone belief (softmax).
        """
        x = torch.cat([z, self._obs_onehot(obs)], dim=-1)
        return F.softmax(self.decoder(x), dim=-1)

    def features(self, belief: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Immediate feature function phi(b_t, o_t) -> R^D."""
        x = torch.cat([belief, self._obs_onehot(obs)], dim=-1)
        return self.feature_fn(x)

    # ------------------------------------------------------------------
    # Forward / training step
    # ------------------------------------------------------------------

    def forward(
        self, belief: torch.Tensor, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full encode-decode pass.

        Returns
        -------
        z : (B, feature_dim) — successor features.
        b_hat : (B, K) — reconstructed clone belief.
        """
        z = self.encode(belief, obs)
        b_hat = self.decode(z, obs)
        return z, b_hat

    def train_step(self, batch: dict) -> dict:
        """One gradient step over a minibatch of belief transitions.

        Parameters
        ----------
        batch : dict with tensors
            belief      : (B, K)   — clone belief at t
            obs         : (B,)     — observation at t
            next_belief : (B, K)   — clone belief at t+1
            next_obs    : (B,)     — observation at t+1
            (actions)   : (B,)     — optional, unused in the simplified TD

        Returns
        -------
        dict with 'loss', 'recon_loss', 'td_loss' (floats for logging).
        """
        b_t = batch["belief"]
        o_t = batch["obs"].long()
        b_next = batch["next_belief"]
        o_next = batch["next_obs"].long()

        z_t = self.encode(b_t, o_t)              # psi(b_t)
        b_hat = self.decode(z_t, o_t)            # reconstruction

        # --- Reconstruction loss (main): cross-entropy of b_hat w.r.t. b_t ---
        recon_loss = -(b_t * torch.log(b_hat + 1e-12)).sum(dim=-1).mean()

        # --- Successor TD loss (auxiliary) ---
        #   psi(b_t) ~ phi(b_t) + gamma * psi(b_{t+1})
        # The next-step successor features are detached (bootstrap target).
        with torch.no_grad():
            z_next = self.encode(b_next, o_next)
        phi_t = self.features(b_t, o_t)
        td_target = phi_t + self.gamma * z_next
        td_loss = F.mse_loss(z_t, td_target)

        total_loss = recon_loss + self.td_weight * td_loss

        return {
            "loss": total_loss,
            "recon_loss": float(recon_loss.item()),
            "td_loss": float(td_loss.item()),
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict:
        """Count trainable / total parameters by submodule."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "decoder": sum(p.numel() for p in self.decoder.parameters()),
            "feature_fn": sum(p.numel() for p in self.feature_fn.parameters()),
        }


# ======================================================================
# DSR-Dynamic
# ======================================================================


class DeepSRDynamic(nn.Module):
    """Recurrent Deep Successor Representation (dynamic belief-tracking).

    Tracks beliefs over time from observations and actions only — no
    privileged clone belief is required at inference time.  A recursive
    sub-belief updater (with stop-gradient, no BPTT) maintains a real-valued
    sub-belief ``beta_t``; successor features are read out from it and
    decoded into a clone belief.

        beta_{t+1} = f(stopgrad(beta_t), a_t, o_{t+1})
        z_t        = psi(beta_t, o_t)             (successor features)
        b_hat_t    = decode(z_t, o_t)             (clone belief)

    Training uses the CSCG forward-filter beliefs as reconstruction targets
    (as in WBU-Belief-CSCG) plus the auxiliary successor TD loss.

    Parameters
    ----------
    K : int — number of CSCG clones.
    n_obs : int — number of observation symbols.
    n_actions : int — number of discrete actions.
    feature_dim : int — successor feature dimensionality ``D``.
    hidden_dim : int — hidden width of the MLPs.
    gamma : float — discount factor for the TD loss.
    td_weight : float — auxiliary TD loss weight.
    """

    def __init__(
        self,
        K: int,
        n_obs: int,
        n_actions: int,
        feature_dim: int,
        hidden_dim: int = 128,
        gamma: float = 0.95,
        td_weight: float = 0.1,
    ):
        super().__init__()
        self.K = K
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.td_weight = td_weight

        up_in = feature_dim + n_actions + n_obs
        # Recurrent updater: f(beta_detached, action, next_obs) -> beta'
        self.updater = _mlp(up_in, hidden_dim, feature_dim, n_hidden=2)

        # Successor-feature head: psi(beta, o) -> R^D
        self.encoder = _mlp(feature_dim + n_obs, hidden_dim, feature_dim, n_hidden=2)

        # Decoder: (z, o) -> K-dim softmax clone belief
        self.decoder = _mlp(feature_dim + n_obs, hidden_dim, K, n_hidden=2)

        # Immediate-feature function phi(beta, o) -> R^D
        self.feature_fn = _mlp(feature_dim + n_obs, hidden_dim, feature_dim, n_hidden=1)

        # Learnable initial sub-belief
        self.beta_init = nn.Parameter(torch.zeros(feature_dim))
        nn.init.normal_(self.beta_init, std=0.02)

    # ------------------------------------------------------------------

    def _obs_onehot(self, obs: torch.Tensor) -> torch.Tensor:
        return F.one_hot(obs.long(), self.n_obs).float()

    def _act_onehot(self, actions: torch.Tensor) -> torch.Tensor:
        return F.one_hot(actions.long(), self.n_actions).float()

    def init_belief(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initial sub-belief for episode start."""
        return self.beta_init.unsqueeze(0).expand(batch_size, -1).clone().to(device)

    def update(
        self,
        beta_t: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        detach: bool = True,
    ) -> torch.Tensor:
        """One recursive sub-belief update step (with optional stop-gradient)."""
        beta_input = beta_t.detach() if detach else beta_t
        x = torch.cat(
            [beta_input, self._act_onehot(actions), self._obs_onehot(next_obs)], dim=-1
        )
        beta_next = self.updater(x) + beta_input  # residual connection
        return beta_next

    # ------------------------------------------------------------------

    def encode(self, beta: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Read out successor features from the sub-belief."""
        x = torch.cat([beta, self._obs_onehot(obs)], dim=-1)
        return self.encoder(x)

    def decode(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Decode successor features into a clone belief distribution."""
        x = torch.cat([z, self._obs_onehot(obs)], dim=-1)
        return F.softmax(self.decoder(x), dim=-1)

    def features(self, beta: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Immediate feature function phi(beta, o) -> R^D."""
        x = torch.cat([beta, self._obs_onehot(obs)], dim=-1)
        return self.feature_fn(x)

    # ------------------------------------------------------------------

    def train_step(self, batch: dict, cscg_beliefs: torch.Tensor, seq_len: int = 50) -> dict:
        """Train on a batch of sequences using CSCG beliefs as targets.

        Parameters
        ----------
        batch : dict with 'obs' (B, T), 'actions' (B, T-1), 'states' (B, T)
        cscg_beliefs : (B, T, K) — CSCG forward-filter clone beliefs (targets)
        seq_len : max unrolled sequence length (truncated BPTT with stop-grad)

        Returns
        -------
        dict with 'loss', 'recon_loss', 'td_loss'
        """
        device = batch["obs"].device
        B, T = batch["obs"].shape
        T = min(T, seq_len)

        beta = self.init_belief(B, device)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta = self.update(beta, dummy_action, batch["obs"][:, 0], detach=True)

        loss_accum = torch.tensor(0.0, device=device)
        recon_sum = 0.0
        td_sum = 0.0
        n_steps = 0

        z_prev = self.encode(beta, batch["obs"][:, 0])
        b_hat = self.decode(z_prev, batch["obs"][:, 0])
        target_0 = cscg_beliefs[:, 0]
        recon = -(target_0 * torch.log(b_hat + 1e-12)).sum(dim=-1).mean()
        loss_accum = loss_accum + recon
        recon_sum += float(recon.item())
        n_steps += 1

        for t in range(T - 1):
            beta = self.update(
                beta, batch["actions"][:, t], batch["obs"][:, t + 1], detach=True
            )
            o_cur = batch["obs"][:, t + 1]
            z_t = self.encode(beta, o_cur)
            b_hat = self.decode(z_t, o_cur)

            # Reconstruction (main): match CSCG forward-filter belief
            target = cscg_beliefs[:, t + 1]
            recon = -(target * torch.log(b_hat + 1e-12)).sum(dim=-1).mean()
            loss_accum = loss_accum + recon
            recon_sum += float(recon.item())

            # Successor TD (auxiliary): psi_t ~ phi_t + gamma * psi_{t+1}
            phi_t = self.features(beta, o_cur)
            with torch.no_grad():
                z_next = z_t  # single-step bootstrap (next read-out)
            td_target = phi_t + self.gamma * z_next
            td = F.mse_loss(z_prev, td_target)
            loss_accum = loss_accum + self.td_weight * td
            td_sum += float(td.item())

            z_prev = z_t
            n_steps += 1

        loss_accum = loss_accum / max(n_steps, 1)
        return {
            "loss": loss_accum,
            "recon_loss": recon_sum / max(n_steps, 1),
            "td_loss": td_sum / max(n_steps, 1),
        }

    # ------------------------------------------------------------------
    # Inference (no privileged state)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def predict_clone_beliefs(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Recursively track and predict clone beliefs.

        Parameters
        ----------
        obs : (B, T) long
        actions : (B, T-1) long

        Returns
        -------
        clone_beliefs : (B, T, K)
        """
        device = obs.device
        B, T = obs.shape

        beta = self.init_belief(B, device)
        dummy_action = torch.zeros(B, dtype=torch.long, device=device)
        beta = self.update(beta, dummy_action, obs[:, 0], detach=True)

        all_beliefs = []
        z = self.encode(beta, obs[:, 0])
        all_beliefs.append(self.decode(z, obs[:, 0]))
        for t in range(T - 1):
            beta = self.update(beta, actions[:, t], obs[:, t + 1], detach=True)
            z = self.encode(beta, obs[:, t + 1])
            all_beliefs.append(self.decode(z, obs[:, t + 1]))
        return torch.stack(all_beliefs, dim=1)  # (B, T, K)

    @torch.no_grad()
    def predict_positions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        cscg_mapping: Dict[Tuple[int, int], int],
        n_states: int,
    ) -> torch.Tensor:
        """Predict position beliefs via the CSCG clone-to-position mapping."""
        device = obs.device
        B, T = obs.shape
        clone_beliefs = self.predict_clone_beliefs(obs, actions).cpu().numpy()
        obs_np = obs.cpu().numpy()

        position_probs = np.zeros((B, T, n_states), dtype=np.float64)
        for b in range(B):
            for t in range(T):
                o = int(obs_np[b, t])
                for k in range(self.K):
                    x = cscg_mapping.get((o, k), 0)
                    position_probs[b, t, x] += clone_beliefs[b, t, k]
        return torch.from_numpy(position_probs).to(device)

    # ------------------------------------------------------------------

    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "updater": sum(p.numel() for p in self.updater.parameters()),
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "decoder": sum(p.numel() for p in self.decoder.parameters()),
            "feature_fn": sum(p.numel() for p in self.feature_fn.parameters()),
        }

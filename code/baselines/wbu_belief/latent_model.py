"""Latent POMDP model for WBU-Belief (Stage 1).

Learns a latent state space model with:
- State encoder phi: (state_id, obs_id) -> latent distribution
- Transition model P_theta: latent transition conditioned on action
- Observation model O_theta: latent state -> observation distribution
- State decoder q_psi: latent state -> position distribution

Training uses privileged access to true physical states, following the
original WBU assumption. The policy/value components are omitted.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateEncoder(nn.Module):
    """Encodes (state_id, obs_id) into a categorical latent distribution.

    Uses embedding lookups followed by a small MLP, outputting logits
    over K_lat latent states.
    """

    def __init__(
        self,
        n_states: int,
        n_obs: int,
        k_lat: int,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 2,
    ):
        super().__init__()
        self.state_embed = nn.Embedding(n_states, embed_dim)
        self.obs_embed = nn.Embedding(n_obs, embed_dim)

        layers = []
        in_dim = embed_dim * 2
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.SiLU())
            in_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, k_lat)

    def forward(
        self, state_ids: torch.Tensor, obs_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return logits over latent states.

        Parameters
        ----------
        state_ids : (B,) LongTensor
        obs_ids : (B,) LongTensor

        Returns
        -------
        logits : (B, K_lat) FloatTensor
        """
        s_emb = self.state_embed(state_ids)
        o_emb = self.obs_embed(obs_ids)
        x = torch.cat([s_emb, o_emb], dim=-1)
        x = self.mlp(x)
        return self.head(x)


class TransitionModel(nn.Module):
    """Action-conditioned latent transition: P_theta(s' | s, a).

    Operates on latent state *indices* (not distributions). Returns
    a transition matrix for each (latent_state, action) pair.
    """

    def __init__(self, k_lat: int, n_actions: int):
        super().__init__()
        self.k_lat = k_lat
        self.n_actions = n_actions
        # Learnable transition logits: (A, K_lat, K_lat)
        self.transition_logits = nn.Parameter(
            torch.zeros(n_actions, k_lat, k_lat)
        )
        nn.init.xavier_uniform_(self.transition_logits)

    def forward(
        self, latent_probs: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Propagate latent distribution through transition.

        Parameters
        ----------
        latent_probs : (B, K_lat) — current latent state distribution
        actions : (B,) — action indices

        Returns
        -------
        next_latent_probs : (B, K_lat)
        """
        # (A, K, K) -> select by action -> (B, K, K)
        trans = F.softmax(self.transition_logits, dim=-1)
        trans_a = trans[actions]  # (B, K, K)
        # b_next = b @ T  ->  (B, K) @ (B, K, K) -> need (B, 1, K) @ (B, K, K)
        next_probs = torch.bmm(latent_probs.unsqueeze(1), trans_a).squeeze(1)
        return next_probs


class ObservationModel(nn.Module):
    """Observation model: O_theta(o | s).

    Maps latent state index to observation distribution.
    """

    def __init__(self, k_lat: int, n_obs: int):
        super().__init__()
        self.obs_logits = nn.Parameter(torch.zeros(k_lat, n_obs))
        nn.init.xavier_uniform_(self.obs_logits)

    def forward(self, latent_probs: torch.Tensor) -> torch.Tensor:
        """Return observation distribution given latent distribution.

        Parameters
        ----------
        latent_probs : (B, K_lat)

        Returns
        -------
        obs_probs : (B, n_obs)
        """
        obs_mat = F.softmax(self.obs_logits, dim=-1)  # (K, n_obs)
        return latent_probs @ obs_mat  # (B, n_obs)

    def log_prob(
        self, latent_probs: torch.Tensor, obs_ids: torch.Tensor
    ) -> torch.Tensor:
        """Log p(o | latent distribution) via marginalization.

        Parameters
        ----------
        latent_probs : (B, K_lat)
        obs_ids : (B,)

        Returns
        -------
        log_prob : (B,)
        """
        obs_mat = F.softmax(self.obs_logits, dim=-1)  # (K, n_obs)
        obs_probs = latent_probs @ obs_mat  # (B, n_obs)
        return torch.log(obs_probs.gather(1, obs_ids.unsqueeze(1)).squeeze(1) + 1e-12)


class StateDecoder(nn.Module):
    """State decoder: q_psi(x | s) — latent state to position distribution.

    Used for evaluation: p_WBU(x_t) = E_{s~b_t}[q_psi(x|s)].
    """

    def __init__(self, k_lat: int, n_states: int):
        super().__init__()
        self.state_logits = nn.Parameter(torch.zeros(k_lat, n_states))
        nn.init.xavier_uniform_(self.state_logits)

    def forward(self, latent_probs: torch.Tensor) -> torch.Tensor:
        """Return position distribution given latent distribution.

        Parameters
        ----------
        latent_probs : (B, K_lat)

        Returns
        -------
        state_probs : (B, n_states)
        """
        state_mat = F.softmax(self.state_logits, dim=-1)  # (K, n_states)
        return latent_probs @ state_mat  # (B, n_states)

    def log_prob(
        self, latent_probs: torch.Tensor, state_ids: torch.Tensor
    ) -> torch.Tensor:
        """Log p(x | latent distribution)."""
        state_mat = F.softmax(self.state_logits, dim=-1)
        state_probs = latent_probs @ state_mat
        return torch.log(
            state_probs.gather(1, state_ids.unsqueeze(1)).squeeze(1) + 1e-12
        )


class LatentPOMDP(nn.Module):
    """Complete latent POMDP model combining encoder, transition, observation, decoder.

    Stage 1 of WBU-Belief training. Uses privileged state access.
    """

    def __init__(
        self,
        n_states: int,
        n_obs: int,
        n_actions: int,
        k_lat: int = 32,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        n_encoder_layers: int = 2,
    ):
        super().__init__()
        self.n_states = n_states
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.k_lat = k_lat

        self.encoder = StateEncoder(
            n_states, n_obs, k_lat, embed_dim, hidden_dim, n_encoder_layers
        )
        self.transition = TransitionModel(k_lat, n_actions)
        self.obs_model = ObservationModel(k_lat, n_obs)
        self.state_decoder = StateDecoder(k_lat, n_states)

    def encode(
        self, state_ids: torch.Tensor, obs_ids: torch.Tensor
    ) -> torch.Tensor:
        """Return latent distribution given privileged (state, obs)."""
        logits = self.encoder(state_ids, obs_ids)
        return F.softmax(logits, dim=-1)

    def predict_next(
        self,
        state_ids: torch.Tensor,
        obs_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict:
        """Full forward pass: encode -> transition -> decode next obs/state.

        Also decodes current state for reconstruction loss.

        Returns dict with predicted next-obs, next-state distributions,
        current-state distribution, and log-probs for training.
        """
        latent_probs = self.encode(state_ids, obs_ids)
        next_latent_probs = self.transition(latent_probs, actions)

        next_obs_probs = self.obs_model(next_latent_probs)
        next_state_probs = self.state_decoder(next_latent_probs)
        # Also decode current state (for reconstruction loss)
        cur_state_probs = self.state_decoder(latent_probs)

        return {
            "latent_probs": latent_probs,
            "next_latent_probs": next_latent_probs,
            "next_obs_probs": next_obs_probs,
            "next_state_probs": next_state_probs,
            "cur_state_probs": cur_state_probs,
        }

    def compute_loss(
        self,
        state_ids: torch.Tensor,
        obs_ids: torch.Tensor,
        actions: torch.Tensor,
        next_state_ids: torch.Tensor,
        next_obs_ids: torch.Tensor,
    ) -> dict:
        """Compute multi-task loss: next-obs NLL + next-state NLL + cur-state NLL + latent entropy reg."""
        preds = self.predict_next(state_ids, obs_ids, actions)

        # Next-observation NLL
        next_obs_logp = torch.log(
            preds["next_obs_probs"].gather(1, next_obs_ids.unsqueeze(1)).squeeze(1)
            + 1e-12
        )
        obs_loss = -next_obs_logp.mean()

        # Next-state NLL
        next_state_logp = torch.log(
            preds["next_state_probs"].gather(1, next_state_ids.unsqueeze(1)).squeeze(1)
            + 1e-12
        )
        state_loss = -next_state_logp.mean()

        # Current-state reconstruction NLL (helps decoder learn)
        cur_state_logp = torch.log(
            preds["cur_state_probs"].gather(1, state_ids.unsqueeze(1)).squeeze(1)
            + 1e-12
        )
        recon_loss = -cur_state_logp.mean()

        # Entropy regularization (prevent latent collapse)
        entropy = -(preds["latent_probs"] * torch.log(preds["latent_probs"] + 1e-12)).sum(-1).mean()
        entropy_reg = -0.05 * entropy  # encourage diversity

        total_loss = obs_loss + state_loss + 0.5 * recon_loss + entropy_reg

        return {
            "total_loss": total_loss,
            "obs_loss": obs_loss.item(),
            "state_loss": state_loss.item(),
            "recon_loss": recon_loss.item(),
            "entropy": entropy.item(),
        }

    def get_transition_matrix(self, action: int) -> torch.Tensor:
        """Return (K_lat, K_lat) transition matrix for given action."""
        return F.softmax(self.transition.transition_logits[action], dim=-1)

    def get_obs_matrix(self) -> torch.Tensor:
        """Return (K_lat, n_obs) observation matrix."""
        return F.softmax(self.obs_model.obs_logits, dim=-1)

    def get_state_decode_matrix(self) -> torch.Tensor:
        """Return (K_lat, n_states) state decoding matrix."""
        return F.softmax(self.state_decoder.state_logits, dim=-1)

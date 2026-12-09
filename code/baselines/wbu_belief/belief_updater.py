"""Sub-belief updater for WBU-Belief (Stage 2).

Implements the recursive belief updater with stop-gradient (no BPTT):

    beta_{t+1} = f_theta(stopgrad(beta_t), a_t, o_{t+1})

The sub-belief beta is a real-valued vector of dimension 2D (matching
UTR's D complex coordinates). A categorical belief head maps beta to
a distribution over K_lat latent states:

    b_t = softmax(W_b @ beta_t + c_b)

Training target: exact Bayes update on discrete latent states, using
the frozen latent model from Stage 1:

    b_tilde_{t+1}(j) ~ O_theta(o_{t+1}|j) * sum_i P_theta(j|i,a_t) * b_t(i)

Loss: KL(b_{t+1} || b_tilde_{t+1})
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BeliefUpdater(nn.Module):
    """Recursive sub-belief updater with categorical belief head.

    Parameters
    ----------
    sub_belief_dim : int
        Dimension of the real-valued sub-belief (2D for UTR D-complex matching).
    n_actions : int
        Number of discrete actions.
    n_obs : int
        Number of observation symbols.
    k_lat : int
        Number of latent states in the frozen latent model.
    hidden_dim : int
        Hidden layer width of the updater MLP.
    """

    def __init__(
        self,
        sub_belief_dim: int,
        n_actions: int,
        n_obs: int,
        k_lat: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.sub_belief_dim = sub_belief_dim
        self.n_actions = n_actions
        self.n_obs = n_obs
        self.k_lat = k_lat

        # Sub-belief updater: f(beta_detached, action_onehot, next_obs_onehot) -> beta'
        input_dim = sub_belief_dim + n_actions + n_obs
        self.updater = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, sub_belief_dim),
        )

        # Categorical belief head: beta -> latent state distribution
        self.belief_head = nn.Sequential(
            nn.Linear(sub_belief_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, k_lat),
        )

        # Learnable initial sub-belief
        self.beta_init = nn.Parameter(torch.zeros(sub_belief_dim))
        nn.init.normal_(self.beta_init, std=0.02)

    def update(
        self,
        beta_t: torch.Tensor,
        actions: torch.Tensor,
        next_obs: torch.Tensor,
        detach: bool = True,
    ) -> tuple:
        """One step of recursive belief update.

        Parameters
        ----------
        beta_t : (B, sub_belief_dim) — current sub-belief
        actions : (B,) — action indices
        next_obs : (B,) — next observation indices
        detach : bool
            If True, stop gradient through beta_t (no BPTT).

        Returns
        -------
        beta_next : (B, sub_belief_dim)
        belief_next : (B, k_lat) — softmax distribution over latent states
        """
        if detach:
            beta_input = beta_t.detach()
        else:
            beta_input = beta_t

        a_onehot = F.one_hot(actions, self.n_actions).float()
        o_onehot = F.one_hot(next_obs, self.n_obs).float()

        x = torch.cat([beta_input, a_onehot, o_onehot], dim=-1)
        beta_next = self.updater(x)

        # Residual connection for stability
        beta_next = beta_next + beta_input

        belief_logits = self.belief_head(beta_next)
        belief_next = F.softmax(belief_logits, dim=-1)

        return beta_next, belief_next

    def init_belief(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return initial sub-belief for episode start."""
        return self.beta_init.unsqueeze(0).expand(batch_size, -1).clone().to(device)

    def belief_from_beta(self, beta: torch.Tensor) -> torch.Tensor:
        """Convert sub-belief to latent state distribution."""
        return F.softmax(self.belief_head(beta), dim=-1)

    def encode_observation(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observation to initial sub-belief (for t=0 initialization).
        
        Uses a simple linear projection from observation one-hot to sub_belief_dim.
        """
        o_onehot = F.one_hot(obs, self.n_obs).float()
        # Project through the updater with zero action and zero beta
        zero_beta = torch.zeros(obs.shape[0], self.sub_belief_dim, device=obs.device)
        zero_action = torch.zeros(obs.shape[0], dtype=torch.long, device=obs.device)
        a_onehot = F.one_hot(zero_action, self.n_actions).float()
        x = torch.cat([zero_beta, a_onehot, o_onehot], dim=-1)
        beta_init = self.updater(x)
        return beta_init


def compute_bayes_target(
    belief_t: torch.Tensor,
    actions: torch.Tensor,
    next_obs: torch.Tensor,
    trans_matrices: torch.Tensor,  # (A, K, K)
    obs_matrix: torch.Tensor,  # (K, n_obs)
) -> torch.Tensor:
    """Compute exact Bayes update target on discrete latent states.

    b_tilde_{t+1}(j) ~ O(o_{t+1}|j) * sum_i P(j|i,a) * b_t(i)

    Then normalize.

    Parameters
    ----------
    belief_t : (B, K_lat) — current belief over latent states
    actions : (B,) — action indices
    next_obs : (B,) — next observation indices
    trans_matrices : (A, K_lat, K_lat) — P(j|i,a)
    obs_matrix : (K_lat, n_obs) — O(o|s)

    Returns
    -------
    bayes_target : (B, K_lat) — normalized Bayes update
    """
    B, K = belief_t.shape

    # Select transition matrix by action: (B, K, K)
    trans_a = trans_matrices[actions]  # (B, K, K)

    # Predicted next belief (before observation): b_pred = b_t @ T
    # (B, 1, K) @ (B, K, K) -> (B, 1, K) -> (B, K)
    b_pred = torch.bmm(belief_t.unsqueeze(1), trans_a).squeeze(1)

    # Observation likelihood: O(o_{t+1} | j) for each j
    # obs_matrix: (K, n_obs), select column by next_obs
    obs_likelihood = obs_matrix[:, next_obs].t()  # (B, K)

    # Bayes update: multiply and normalize
    bayes_target = b_pred * obs_likelihood  # (B, K)
    bayes_target = bayes_target / (bayes_target.sum(dim=-1, keepdim=True) + 1e-12)

    return bayes_target


def compute_belief_loss(
    belief_pred: torch.Tensor,
    bayes_target: torch.Tensor,
) -> torch.Tensor:
    """KL divergence: D_KL(bayes_target || belief_pred).

    Using KL(target || pred) so the target (which is more accurate) drives
    the prediction toward the correct distribution.
    """
    # Detach target: it's a training signal, not differentiable
    target = bayes_target.detach()

    kl = target * (torch.log(target + 1e-12) - torch.log(belief_pred + 1e-12))
    return kl.sum(dim=-1).mean()

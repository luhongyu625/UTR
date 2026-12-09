"""Beta-VAE for nonlinear CSCG clone-belief compression.

A variational autoencoder that compresses CSCG clone belief vectors
``b_t \in \Delta^K`` (K-dimensional simplex) into a D-dimensional latent
variable ``z \in R^D``, conditioned on the current observation ``o_t``.

This serves as a modern *nonlinear* replacement for PCA in the UTR
belief-compression pipeline.  The observation-conditioned design mirrors
:class:`~baselines.compressors.ObsConditionedPCA`: the encoder takes
``(b_t, o_t)`` and the decoder takes ``(z, o_t)``, so each observation
symbol gets its own nonlinear compress / decompress pathway.

Loss (beta-VAE ELBO)::

    L = KL(b_t || b_hat_t) + beta * KL( q(z|b) || N(0, I) )

where the reconstruction term is the forward KL divergence between the
input belief (data) and the decoded belief (model) -- the natural
distributional reconstruction loss for simplex-valued targets -- and
``beta > 1`` encourages a more compressed information bottleneck
(Higgins et al., 2017).

Reference
---------
    Higgins, I. et al. (2017). "beta-VAE: Learning Basic Visual Concepts
    with a Constrained Variational Framework." ICLR 2017.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------------


class _MLP(nn.Module):
    """Feed-forward MLP with LayerNorm and SiLU activation.

    Architecture (for ``n_layers`` hidden layers)::

        [Linear -> LayerNorm -> SiLU] * n_layers  ->  Linear(out)

    Parameters
    ----------
    in_dim : int
    hidden_dim : int
    out_dim : int
    n_layers : int
        Number of hidden layers (each ``Linear + LayerNorm + SiLU``).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        n_layers: int = 2,
    ):
        super().__init__()
        layers = []
        prev = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(prev, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.SiLU())
            prev = hidden_dim
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ------------------------------------------------------------------
# Beta-VAE
# ------------------------------------------------------------------


class BetaVAE(nn.Module):
    """Observation-conditioned beta-VAE for CSCG clone belief compression.

    The model compresses a clone belief ``b_t \in \Delta^K`` into a
    latent code ``z \in R^D`` and reconstructs it, both conditioned on
    the discrete observation ``o_t`` (one-hot encoded).

    Encoder
    -------
        q(z | b, o) = N(mu(b, o), sigma^2(b, o))
        MLP( [b ; one_hot(o)] )  ->  [2*D]  ->  mu, log_var  (each D-dim)

    Decoder
    -------
        p(b | z, o) = softmax( MLP( [z ; one_hot(o)] ) )
        output is a valid probability distribution over K clones.

    Parameters
    ----------
    n_obs : int
        Number of observation symbols ``O`` (for one-hot conditioning).
    K : int
        Number of CSCG clones (belief-vector dimensionality).
    D : int
        Latent dimension ``z \in R^D``.
    hidden_dim : int, default 128
        Hidden layer width for encoder and decoder MLPs.
    n_layers : int, default 2
        Number of hidden layers in each MLP.
    beta : float, default 4.0
        Information-bottleneck weight on the latent KL term
        (``beta = 1`` -> standard VAE, ``beta > 1`` -> beta-VAE).
    """

    def __init__(
        self,
        n_obs: int,
        K: int,
        D: int,
        hidden_dim: int = 128,
        n_layers: int = 2,
        beta: float = 4.0,
    ):
        super().__init__()
        self.n_obs = n_obs
        self.K = K
        self.D = D
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.beta = beta

        enc_in = K + n_obs
        dec_in = D + n_obs
        self.encoder = _MLP(enc_in, hidden_dim, 2 * D, n_layers=n_layers)
        self.decoder = _MLP(dec_in, hidden_dim, K, n_layers=n_layers)

    # ------------------------------------------------------------------
    # Encoding / decoding
    # ------------------------------------------------------------------

    def _one_hot(self, obs: torch.Tensor) -> torch.Tensor:
        """Convert (B,) observation ids to (B, O) float one-hot."""
        return F.one_hot(obs.long(), num_classes=self.n_obs).float()

    def encode(
        self, belief: torch.Tensor, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(b, o)`` to posterior parameters ``(mu, log_var)``.

        Parameters
        ----------
        belief : (B, K) float
            Clone belief distribution (lives on the simplex).
        obs : (B,) long
            Observation ids.

        Returns
        -------
        mu : (B, D)
        log_var : (B, D)  -- log of the diagonal variance (clamped for stability)
        """
        o_onehot = self._one_hot(obs)
        x = torch.cat([belief, o_onehot], dim=-1)
        h = self.encoder(x)
        mu, log_var = h.chunk(2, dim=-1)
        # Clamp for numerical stability (prevents exp() overflow).
        log_var = log_var.clamp(-20.0, 20.0)
        return mu, log_var

    def reparameterize(
        self, mu: torch.Tensor, log_var: torch.Tensor
    ) -> torch.Tensor:
        """Reparameterisation trick: ``z = mu + sigma * epsilon``."""
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """Decode ``(z, o)`` to a belief distribution over clones.

        Parameters
        ----------
        z : (B, D) float
            Latent code.
        obs : (B,) long
            Observation ids.

        Returns
        -------
        b_hat : (B, K) float
            Decoded belief (softmax, sums to 1 along last dim).
        """
        o_onehot = self._one_hot(obs)
        x = torch.cat([z, o_onehot], dim=-1)
        logits = self.decoder(x)
        return F.softmax(logits, dim=-1)

    def forward(
        self, belief: torch.Tensor, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass: encode -> reparameterize -> decode.

        Returns
        -------
        b_hat : (B, K)  -- reconstructed belief.
        mu : (B, D)
        log_var : (B, D)
        """
        mu, log_var = self.encode(belief, obs)
        z = self.reparameterize(mu, log_var)
        b_hat = self.decode(z, obs)
        return b_hat, mu, log_var

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self, belief: torch.Tensor, obs: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Compute the beta-VAE ELBO loss.

        .. math::
            L = \\mathrm{KL}(b \\,\\|\\, \\hat{b})
                + \\beta \\, \\mathrm{KL}\\bigl(q(z|b) \\,\\|\\, N(0, I)\\bigr)

        The reconstruction term is the forward KL divergence between the
        input belief (data) and the decoded belief (model).  The latent
        term is the standard analytic KL between the diagonal Gaussian
        posterior and the standard normal prior.

        Returns
        -------
        dict with keys ``'loss'``, ``'recon_kl'``, ``'latent_kl'``
        (all scalar tensors).
        """
        b_hat, mu, log_var = self.forward(belief, obs)

        # --- Reconstruction loss: KL(b || b_hat) ---
        #   = sum_k b_k * (log b_k - log b_hat_k)
        # When b_k = 0 the contribution is 0 (0 * log(.) = 0).
        eps = 1e-12
        log_b = torch.log(belief.clamp_min(eps))
        log_bhat = torch.log(b_hat.clamp_min(eps))
        recon_kl = (belief * (log_b - log_bhat)).sum(dim=-1).mean()

        # --- Latent KL: KL(N(mu, sigma^2) || N(0, I)) ---
        #   = 0.5 * sum_j (mu_j^2 + sigma_j^2 - log sigma_j^2 - 1)
        latent_kl = -0.5 * (
            1 + log_var - mu.pow(2) - log_var.exp()
        ).sum(dim=-1).mean()

        loss = recon_kl + self.beta * latent_kl
        return {
            "loss": loss,
            "recon_kl": recon_kl,
            "latent_kl": latent_kl,
        }

    def train_step(
        self,
        belief: torch.Tensor,
        obs: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> Dict[str, float]:
        """One optimisation step (forward, backward, update).

        Parameters
        ----------
        belief : (B, K) float
        obs : (B,) long
        optimizer : torch optimizer over ``self.parameters()``.

        Returns
        -------
        dict with scalar ``'loss'``, ``'recon_kl'``, ``'latent_kl'``.
        """
        self.train()
        optimizer.zero_grad()
        out = self.compute_loss(belief, obs)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 10.0)
        optimizer.step()
        return {
            "loss": float(out["loss"].item()),
            "recon_kl": float(out["recon_kl"].item()),
            "latent_kl": float(out["latent_kl"].item()),
        }

    # ------------------------------------------------------------------
    # Inference helper
    # ------------------------------------------------------------------

    @torch.no_grad()
    def reconstruct(
        self,
        belief: torch.Tensor,
        obs: torch.Tensor,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Encode then decode a belief vector.

        When ``deterministic`` is True the posterior mean ``mu`` is used
        as the latent code (standard VAE evaluation); otherwise a sample
        is drawn from the posterior ``q(z|b)``.

        Parameters
        ----------
        belief : (B, K) float
        obs : (B,) long
        deterministic : bool, default True

        Returns
        -------
        b_hat : (B, K) float -- reconstructed belief distribution.
        """
        mu, log_var = self.encode(belief, obs)
        z = mu if deterministic else self.reparameterize(mu, log_var)
        return self.decode(z, obs)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def count_parameters(self) -> dict:
        """Count trainable and total parameters.

        Returns
        -------
        dict with ``'total'``, ``'trainable'``, ``'encoder'``, ``'decoder'``.
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        enc_params = sum(p.numel() for p in self.encoder.parameters())
        dec_params = sum(p.numel() for p in self.decoder.parameters())
        return {
            "total": total,
            "trainable": trainable,
            "encoder": enc_params,
            "decoder": dec_params,
        }

    def __repr__(self) -> str:
        return (
            f"BetaVAE(n_obs={self.n_obs}, K={self.K}, D={self.D}, "
            f"hidden_dim={self.hidden_dim}, n_layers={self.n_layers}, "
            f"beta={self.beta})"
        )

"""beta-VAE baseline: nonlinear (variational autoencoder) belief compression.

A modern nonlinear replacement for PCA in CSCG clone-belief compression.
The VAE compresses clone belief vectors ``b_t \in \Delta^K`` into a
D-dimensional latent ``z \in R^D``, conditioned on the current
observation ``o_t`` -- mirroring the observation-conditioned design of
:class:`~baselines.compressors.ObsConditionedPCA` but with a nonlinear
encoder / decoder.

Quick start
-----------
::

    from baselines.beta_vae import train_beta_vae, evaluate_beta_vae
    from utr_core.cscg import train_cscg_model
    from utr_core.environment import make_wall_aliased_maze

    env = make_wall_aliased_maze()
    cscg, mapping, *_ = train_cscg_model(env, 30, 5, 1000, 30, 2, seed=42)

    model, split, info = train_beta_vae(env, cscg, D=16, seed=42)
    results = evaluate_beta_vae(model, split.test, cscg, mapping, env)

Reference
---------
    Higgins, I. et al. (2017). "beta-VAE: Learning Basic Visual Concepts
    with a Constrained Variational Framework." ICLR 2017.
"""

from baselines.beta_vae.evaluate import evaluate_beta_vae, train_beta_vae
from baselines.beta_vae.vae_model import BetaVAE

__all__ = [
    "BetaVAE",
    "train_beta_vae",
    "evaluate_beta_vae",
]

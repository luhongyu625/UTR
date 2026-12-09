"""WBU-Belief: Offline adaptation of the Wasserstein Belief Updater.

Based on Avalos et al. (ICLR 2024), adapted for discrete grid-world
environments with perceptual aliasing. Retains the latent-model and
belief-update components; omits actor-critic policy optimization.

Reference:
    Avalos, R., Delgrange, F., Nowe, A., Perez, G. A., & Roijers, D. M. (2024).
    The Wasserstein Believer: Learning Belief Updates for Partially Observable
    Environments through Reliable Latent Space Models. ICLR 2024.
    https://openreview.net/forum?id=KrtGfTGaGe
"""

from baselines.wbu_belief.wbu_model import WBUBelief
from baselines.wbu_belief.latent_model import LatentPOMDP
from baselines.wbu_belief.belief_updater import BeliefUpdater
from baselines.wbu_belief.dataset import TransitionDataset, make_trajectory_splits

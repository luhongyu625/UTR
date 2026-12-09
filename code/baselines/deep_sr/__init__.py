r"""Deep Successor Representation (DSR) baseline for the UTR project.

A modern neural replacement for the classical tabular Successor
Representation (Dayan, 1993; Stachenfeld et al., 2017). The DSR learns a
successor feature map over CSCG clone beliefs using a neural network with
a reconstruction loss (main) and an auxiliary temporal-difference loss
enforcing the successor constraint ``psi(b_t) ~ phi(b_t) + gamma * psi(b_{t+1})``.

Two variants are provided:

* **DSR-Static** (:class:`DeepSR`) — a nonlinear belief compressor
  directly comparable to PCA / SR. Train with :func:`train_deep_sr`,
  evaluate with :func:`evaluate_deep_sr`.

* **DSR-Dynamic** (:class:`DeepSRDynamic`) — a recurrent belief tracker
  (no privileged clone belief at inference), comparable to WBU-Belief.
  Train with :func:`train_deep_sr_dynamic`, evaluate with
  :func:`evaluate_deep_sr_dynamic`.

Reference:
    Kulkarni, T. R., Saeedi, A., Gautam, S., & Gershman, S. J. (2016).
    "Deep Successor Reinforcement Learning." arXiv:1606.02396.
"""

from baselines.deep_sr.dsr_model import DeepSR, DeepSRDynamic
from baselines.deep_sr.evaluate import (
    train_deep_sr,
    evaluate_deep_sr,
    train_deep_sr_dynamic,
    evaluate_deep_sr_dynamic,
)

__all__ = [
    "DeepSR",
    "DeepSRDynamic",
    "train_deep_sr",
    "evaluate_deep_sr",
    "train_deep_sr_dynamic",
    "evaluate_deep_sr_dynamic",
]

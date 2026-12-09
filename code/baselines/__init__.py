"""Baseline models for comparison with UTR.

Each baseline implements :class:`BaseBaseline` and can be plugged into the
unified evaluation harness defined in :mod:`utr_core`.

Available baselines
-------------------
- :class:`PCACompressor` — PCA on belief trajectory matrix
- :class:`SVDCompressor` — SVD on CSCG transition matrix
- :class:`GaussianProjection` — content-independent random projection
- :class:`SparseRandomProjection` — sparse random projection (Li et al.)
- :class:`SRBaseline` — Successor Representation (Stachenfeld et al. 2017)
"""

from baselines.base import BaseBaseline, BaselineResult
from baselines.compressors import (
    GaussianProjection,
    ObsConditionedGaussian,
    ObsConditionedPCA,
    PCACompressor,
    SparseRandomProjection,
    SVDCompressor,
)

__all__ = [
    "BaseBaseline",
    "BaselineResult",
    "PCACompressor",
    "SVDCompressor",
    "GaussianProjection",
    "SparseRandomProjection",
    "ObsConditionedPCA",
    "ObsConditionedGaussian",
]

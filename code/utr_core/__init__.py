"""UTR Core Module.

Core computational components of the UTR (Unbind-Transfer-Rebind) framework:
- Grid environment and maze constructors
- Action-conditioned cloned HMM (CSCG)
- Random Fourier Feature (RFF) codebooks and superposition operations
- UTR online filtering loop
- Evaluation metrics

Usage::

    from utr_core import GridEnv, ActionClonedHMM, make_wall_aliased_maze
    from utr_core.rff import RFFCodebook, encode_by_obs, decode_by_obs
    from utr_core.utr_loop import run_utr_batch
    from utr_core.metrics import compute_tv, compute_cosine, compute_kl
"""

from utr_core.environment import (
    ACTIONS,
    DIRS,
    GridEnv,
    generate_dataset,
    make_open_aliased_grid,
    make_two_corridor_maze,
    make_wall_aliased_maze,
)
from utr_core.cscg import ActionClonedHMM, clone_position_map, evaluate_cscg
from utr_core.rff import RFFCodebook, encode_by_obs, decode_by_obs
from utr_core.utr_loop import (
    explicit_filter_batch,
    pred_positions,
    run_utr_batch,
    transition_by_obs_action,
)
from utr_core.metrics import (
    compute_clone_top1_agreement,
    compute_cosine,
    compute_kl,
    compute_tv,
    normalize_rows,
    normalize_vec,
)

__all__ = [
    # environment
    "ACTIONS",
    "DIRS",
    "GridEnv",
    "generate_dataset",
    "make_open_aliased_grid",
    "make_two_corridor_maze",
    "make_wall_aliased_maze",
    # cscg
    "ActionClonedHMM",
    "clone_position_map",
    "evaluate_cscg",
    # rff
    "RFFCodebook",
    "encode_by_obs",
    "decode_by_obs",
    # utr_loop
    "explicit_filter_batch",
    "pred_positions",
    "run_utr_batch",
    "transition_by_obs_action",
    # metrics
    "normalize_vec",
    "normalize_rows",
    "compute_tv",
    "compute_kl",
    "compute_cosine",
    "compute_clone_top1_agreement",
]

"""Training and evaluation harness for the beta-VAE belief baseline.

Mirrors the PCA evaluation pattern in
``baselines.wbu_belief.run_experiment.run_pca_evaluation``:

1.  Run the CSCG forward filter on training trajectories to obtain
    ground-truth clone beliefs ``b_t \in \Delta^K``.
2.  Train the beta-VAE to compress / reconstruct these beliefs
    (conditioned on the observation ``o_t``).
3.  On test trajectories: encode the CSCG ground-truth belief, decode,
    map the reconstructed clone belief to a *position* belief via
    ``cscg_mapping``, and compare with the CSCG oracle position belief
    using total-variation distance, top-1 accuracy, and state NLL.

The evaluation is a *static* compress / decompress test (like PCA and
SR): the VAE receives the exact CSCG forward-filter belief as input and
is judged purely on how well it reconstructs it through the bottleneck.
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.optim as optim

from baselines.beta_vae.vae_model import BetaVAE
from baselines.wbu_belief.dataset import TrajectorySplit, make_trajectory_splits
from baselines.wbu_belief.evaluate import cscg_position_belief
from utr_core.cscg import ActionClonedHMM
from utr_core.environment import GridEnv
from utr_core.metrics import compute_tv
from utr_core.utr_loop import explicit_filter_batch


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _trajectories_to_belief_pairs(
    cscg_model: ActionClonedHMM,
    trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_traj_length: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run the CSCG forward filter and flatten to ``(belief, obs)`` pairs.

    Parameters
    ----------
    cscg_model : trained ActionClonedHMM
    trajectories : list of ``(obs, actions, states)`` tuples
    max_traj_length : truncate long trajectories for efficiency.

    Returns
    -------
    beliefs : (N*T, K) float -- CSCG forward-filter posteriors.
    obs_flat : (N*T,) long -- observation id at each step.
    """
    K = cscg_model.K
    N = len(trajectories)
    T = min(len(trajectories[0][0]), max_traj_length)
    obs_arr = np.zeros((N, T), dtype=np.int64)
    act_arr = np.zeros((N, T - 1), dtype=np.int64)
    for i, (o, a, s) in enumerate(trajectories):
        obs_arr[i, :T] = o[:T]
        act_arr[i, : T - 1] = a[: T - 1]

    B = explicit_filter_batch(cscg_model, obs_arr, act_arr)  # (N, T, K)
    beliefs = B.reshape(-1, K).astype(np.float32)
    obs_flat = obs_arr.reshape(-1)
    return beliefs, obs_flat


# ------------------------------------------------------------------
# Training
# ------------------------------------------------------------------


def train_beta_vae(
    env: GridEnv,
    cscg_model: ActionClonedHMM,
    D: int,
    seed: int = 42,
    n_train_traj: int = 20,
    n_val_traj: int = 3,
    n_test_traj: int = 5,
    traj_length: int = 500,
    beta: float = 4.0,
    hidden_dim: int = 128,
    n_layers: int = 2,
    lr: float = 1e-3,
    epochs: int = 100,
    batch_size: int = 256,
    patience: int = 15,
    max_traj_length: int = 500,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> Tuple[BetaVAE, TrajectorySplit, dict]:
    """Train a beta-VAE to compress CSCG clone beliefs.

    The CSCG forward filter is run on training / validation trajectories
    to obtain ground-truth belief targets.  The VAE then learns to
    compress and reconstruct these beliefs conditioned on the
    observation symbol.

    Parameters
    ----------
    env : GridEnv
    cscg_model : trained ActionClonedHMM providing the clone belief space.
    D : int
        Latent dimension ``z \in R^D``.
    seed : int
        Random seed (controls trajectory splits and model init).
    n_train_traj, n_val_traj, n_test_traj : int
        Number of trajectories per split.
    traj_length : int
        Length of each generated trajectory.
    beta : float, default 4.0
        Information-bottleneck weight on the latent KL.
    hidden_dim : int, default 128
        MLP hidden width.
    n_layers : int, default 2
        Number of hidden layers in encoder / decoder.
    lr : float, default 1e-3
        Learning rate.
    epochs : int, default 100
        Maximum number of training epochs.
    batch_size : int, default 256
        Minibatch size (in belief vectors, not trajectories).
    patience : int, default 15
        Early-stopping patience on validation loss.
    max_traj_length : int, default 500
        Truncation length for CSCG forward filter.
    device : torch device.
    verbose : print progress.

    Returns
    -------
    model : trained BetaVAE
    split : TrajectorySplit with train / val / test trajectories.
    training_info : dict with training history, timing, parameter counts.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    K = cscg_model.K
    n_obs = env.n_obs

    # --- Trajectory splits (trajectory-level, no temporal leakage) ---
    split = make_trajectory_splits(
        env,
        n_train=n_train_traj,
        n_val=n_val_traj,
        n_test=n_test_traj,
        length=traj_length,
        seed=seed,
    )

    # --- Build belief datasets via CSCG forward filter ---
    if verbose:
        print("--- beta-VAE: computing CSCG beliefs (train) ---")
    train_beliefs, train_obs = _trajectories_to_belief_pairs(
        cscg_model, split.train, max_traj_length
    )
    if verbose:
        print("--- beta-VAE: computing CSCG beliefs (val) ---")
    val_beliefs, val_obs = _trajectories_to_belief_pairs(
        cscg_model, split.val, max_traj_length
    )

    train_beliefs_t = torch.FloatTensor(train_beliefs).to(device)
    train_obs_t = torch.LongTensor(train_obs).to(device)
    val_beliefs_t = torch.FloatTensor(val_beliefs).to(device)
    val_obs_t = torch.LongTensor(val_obs).to(device)

    n_train = train_beliefs_t.shape[0]
    n_val = val_beliefs_t.shape[0]

    # --- Build model ---
    model = BetaVAE(
        n_obs=n_obs,
        K=K,
        D=D,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        beta=beta,
    ).to(device)

    if verbose:
        pinfo = model.count_parameters()
        print(
            f"beta-VAE: D={D}, K={K}, O={n_obs}, beta={beta}  "
            f"| params: total={pinfo['total']} "
            f"(enc={pinfo['encoder']}, dec={pinfo['decoder']})"
        )

    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0
    history = {
        "train_loss": [],
        "train_recon": [],
        "train_kl": [],
        "val_loss": [],
        "val_recon": [],
        "val_kl": [],
    }

    n_batches = (n_train + batch_size - 1) // batch_size
    t0 = time.time()

    for epoch in range(epochs):
        # ---------------- Train ----------------
        model.train()
        perm = np.random.permutation(n_train)
        ep_loss = ep_recon = ep_kl = 0.0
        for b in range(n_batches):
            idx = perm[b * batch_size : (b + 1) * batch_size]
            step = model.train_step(
                train_beliefs_t[idx], train_obs_t[idx], optimizer
            )
            ep_loss += step["loss"]
            ep_recon += step["recon_kl"]
            ep_kl += step["latent_kl"]
        ep_loss /= max(n_batches, 1)
        ep_recon /= max(n_batches, 1)
        ep_kl /= max(n_batches, 1)
        history["train_loss"].append(ep_loss)
        history["train_recon"].append(ep_recon)
        history["train_kl"].append(ep_kl)

        # ---------------- Validate ----------------
        model.eval()
        v_loss = v_recon = v_kl = 0.0
        n_vb = 0
        with torch.no_grad():
            for b in range(0, n_val, batch_size):
                end = min(b + batch_size, n_val)
                out = model.compute_loss(
                    val_beliefs_t[b:end], val_obs_t[b:end]
                )
                v_loss += float(out["loss"].item())
                v_recon += float(out["recon_kl"].item())
                v_kl += float(out["latent_kl"].item())
                n_vb += 1
        v_loss /= max(n_vb, 1)
        v_recon /= max(n_vb, 1)
        v_kl /= max(n_vb, 1)
        history["val_loss"].append(v_loss)
        history["val_recon"].append(v_recon)
        history["val_kl"].append(v_kl)
        scheduler.step(v_loss)

        if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
            print(
                f"  [beta-VAE] Epoch {epoch + 1}/{epochs}  "
                f"loss={ep_loss:.4f} (recon={ep_recon:.4f}, kl={ep_kl:.4f})  "
                f"val_loss={v_loss:.4f}"
            )

        # ---------------- Early stopping ----------------
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if verbose:
                    print(f"  [beta-VAE] Early stopping at epoch {epoch + 1}")
                break

    training_time = time.time() - t0

    # Restore best checkpoint
    if best_state is not None:
        model.load_state_dict(best_state)

    training_info = {
        "history": history,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history["train_loss"]),
        "total_time_s": training_time,
        "parameters": model.count_parameters(),
    }
    return model, split, training_info


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------


def evaluate_beta_vae(
    model: BetaVAE,
    test_trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    cscg_model: ActionClonedHMM,
    cscg_mapping: Dict[Tuple[int, int], int],
    env: GridEnv,
    device: torch.device = torch.device("cpu"),
    max_traj_length: int = 500,
) -> dict:
    """Evaluate a trained beta-VAE on test trajectories.

    For each trajectory:

    1.  Run the CSCG forward filter to obtain ground-truth clone beliefs
        ``B_ref`` and the oracle position beliefs ``cscg_pos``.
    2.  For every time step: encode ``B_ref`` -> ``z`` -> decode ->
        reconstructed clone belief ``b_hat``.
    3.  Map ``b_hat`` to a position belief via ``cscg_mapping``.
    4.  Compute total-variation distance, top-1 accuracy, and state NLL
        against ``cscg_pos`` (and the true grid state).

    This is a *static* compress / decompress evaluation -- the VAE
    receives the exact CSCG belief as input, exactly like the PCA and
    SR baselines.

    Parameters
    ----------
    model : trained BetaVAE
    test_trajectories : list of ``(obs, actions, states)``
    cscg_model : trained ActionClonedHMM (for the forward filter).
    cscg_mapping : dict ``(obs, clone) -> position index``
    env : GridEnv
    device : torch device.
    max_traj_length : truncate long trajectories for efficiency.

    Returns
    -------
    dict with keys:
        ``position_tv``, ``position_accuracy``, ``state_nll``,
        ``total_params``, ``online_dim``, ``n_test_steps``.
    """
    model.eval()
    n_states = len(env.free)
    K = cscg_model.K

    all_tv = []
    all_acc = []
    all_nll = []

    for obs_arr, act_arr, state_arr in test_trajectories:
        T = min(len(obs_arr), max_traj_length)
        obs = obs_arr[:T].reshape(1, -1)       # (1, T)
        act = act_arr[: T - 1].reshape(1, -1)  # (1, T-1)
        true_states = state_arr[:T]

        # --- CSCG ground-truth beliefs + oracle position beliefs ---
        B_ref = explicit_filter_batch(cscg_model, obs, act)  # (1, T, K)
        cscg_pos = cscg_position_belief(
            B_ref, obs, cscg_mapping, n_states
        )[0]  # (T, n_states)

        # --- VAE compress -> decompress (deterministic: z = mu) ---
        b_true_t = torch.FloatTensor(B_ref[0]).to(device)  # (T, K)
        obs_t = torch.LongTensor(obs[0]).to(device)        # (T,)
        b_hat = model.reconstruct(
            b_true_t, obs_t, deterministic=True
        )  # (T, K)
        b_hat_np = b_hat.cpu().numpy()

        # --- Map decoded clone beliefs -> position beliefs & score ---
        for t in range(T):
            o = int(obs[0, t])
            vae_pos = np.zeros(n_states, dtype=np.float64)
            for k in range(K):
                x = cscg_mapping.get((o, k), 0)
                vae_pos[x] += b_hat_np[t, k]

            # Total-variation distance vs CSCG oracle
            tv = compute_tv(
                cscg_pos[t].reshape(1, -1), vae_pos.reshape(1, -1)
            )[0]
            all_tv.append(tv)

            # Top-1 position accuracy
            pred = int(np.argmax(vae_pos))
            all_acc.append(int(pred == int(true_states[t])))

            # State NLL
            p = max(vae_pos[int(true_states[t])], 1e-12)
            all_nll.append(-np.log(p))

    pinfo = model.count_parameters()
    return {
        "position_tv": float(np.mean(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "total_params": pinfo["total"],
        "online_dim": model.D,
        "n_test_steps": len(all_tv),
    }

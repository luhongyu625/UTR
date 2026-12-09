"""Main experiment runner for WBU-Belief baseline comparison.

Runs the full experiment:
- 3 environments (Wall Maze, Open Grid, Two Corridors)
- D = {16, 64} (matching UTR's complex dimensions)
- 3 random seeds
- Methods: CSCG oracle, UTR, PCA, SR, SparseRP, WBU-Belief
- Metrics: position TV, position accuracy, state NLL, params, inference time

Output: results JSON + CSV summary table
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from utr_core.environment import (
    GridEnv,
    make_wall_aliased_maze,
    make_open_aliased_grid,
    make_two_corridor_maze,
    generate_dataset,
)
from utr_core.cscg import (
    ActionClonedHMM,
    clone_position_map,
    train_cscg_model,
    evaluate_cscg,
)
from utr_core.rff import RFFCodebook, encode_by_obs, decode_by_obs
from utr_core.utr_loop import explicit_filter_batch, run_utr_batch
from utr_core.metrics import compute_tv, normalize_vec

from baselines.wbu_belief.train import train_wbu_belief, train_wbu_belief_cscg
from baselines.wbu_belief.evaluate import evaluate_wbu_belief, evaluate_wbu_belief_cscg
from baselines.wbu_belief.wbu_model import WBUBeliefCSCG


ENVIRONMENTS = {
    "wall_maze": make_wall_aliased_maze,
    "open_grid": make_open_aliased_grid,
    "two_corridors": make_two_corridor_maze,
}

D_VALUES = [16, 64]
SEEDS = [42, 123, 456]


def run_utr_evaluation(
    env: GridEnv,
    cscg_model: ActionClonedHMM,
    cscg_mapping: Dict,
    train_data,
    test_data,
    D: int,
    seed: int,
) -> dict:
    """Run UTR evaluation for a given D and seed."""
    K = cscg_model.K
    O = cscg_model.O
    n_states = len(env.free)

    # Build RFF codebook
    from utr_core.rff import make_rff_codes
    rng = np.random.default_rng(seed)
    sigma = 1.0  # default lengthscale
    phi, grams, ridge_ops = make_rff_codes(
        rng, O, K, D,
        latent_dim=8,
        lengthscale=sigma,
        embedding_scale=3.0,
        ridge_lambda=1e-3,
    )

    # Prepare batch arrays
    N = len(test_data)
    T = min(len(test_data[0][0]), 500)
    obs = np.zeros((N, T), dtype=np.int64)
    actions = np.zeros((N, T - 1), dtype=np.int64)
    states = np.zeros((N, T), dtype=np.int64)
    for i, (o, a, s) in enumerate(test_data):
        obs[i, :T] = o[:T]
        actions[i, :T-1] = a[:T-1]
        states[i, :T] = s[:T]

    # CSCG forward filter (ground truth)
    B_ref = explicit_filter_batch(cscg_model, obs, actions)

    # Run UTR
    agg, _ = run_utr_batch(
        cscg_model, env, obs, actions, states, B_ref,
        cscg_mapping, phi, ridge_ops, "gram_ridge",
    )

    # Compute position-belief TV for UTR
    from baselines.wbu_belief.evaluate import cscg_position_belief
    cscg_pos = cscg_position_belief(B_ref, obs, cscg_mapping, n_states)

    # UTR position beliefs
    H = encode_by_obs(phi, obs[:, 0], B_ref[:, 0])
    utr_pos_all = []
    for t in range(T):
        Bhat = decode_by_obs(phi, ridge_ops, obs[:, t], H, "gram_ridge")
        # Convert clone beliefs to position beliefs
        utr_pos = np.zeros((N, n_states), dtype=np.float64)
        for n in range(N):
            o = int(obs[n, t])
            for k in range(K):
                x = cscg_mapping.get((o, k), 0)
                utr_pos[n, x] += Bhat[n, k]
        utr_pos_all.append(utr_pos)

        if t < T - 1:
            from utr_core.utr_loop import transition_by_obs_action
            Bn = transition_by_obs_action(
                cscg_model, obs[:, t], actions[:, t], obs[:, t + 1], Bhat
            )
            H = encode_by_obs(phi, obs[:, t + 1], Bn)

    # Compute TV
    all_tv = []
    all_acc = []
    all_nll = []
    for t in range(T):
        for n in range(N):
            tv = compute_tv(
                cscg_pos[n, t].reshape(1, -1),
                utr_pos_all[t][n].reshape(1, -1),
            )[0]
            all_tv.append(tv)

            pred = np.argmax(utr_pos_all[t][n])
            all_acc.append(int(pred == states[n, t]))

            p = max(utr_pos_all[t][n, states[n, t]], 1e-12)
            all_nll.append(-np.log(p))

    return {
        "position_tv": float(np.mean(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "cscg_position_accuracy": agg["cscg_position_acc"],
        "utr_position_accuracy": agg["utr_position_acc"],
        "online_dim": 2 * D,
        "total_params": D * O * K,  # RFF codebook params
    }


def run_sr_evaluation(
    env: GridEnv,
    cscg_model: ActionClonedHMM,
    cscg_mapping: Dict,
    train_data,
    test_data,
    D: int,
    seed: int,
) -> dict:
    """Run SR baseline evaluation (CSCG-dependent mode for clone belief compression)."""
    from baselines.sr_baseline import SRBaseline

    K = cscg_model.K
    O = cscg_model.O
    n_states = len(env.free)

    sr = SRBaseline(D=2 * D, seed=seed)
    sr.fit_with_cscg(cscg_model, train_data)

    # Evaluate on test data
    N = len(test_data)
    T = min(len(test_data[0][0]), 500)
    all_tv = []
    all_acc = []
    all_nll = []

    from baselines.wbu_belief.evaluate import cscg_position_belief
    from utr_core.utr_loop import explicit_filter_batch

    obs = np.zeros((N, T), dtype=np.int64)
    actions = np.zeros((N, T - 1), dtype=np.int64)
    states = np.zeros((N, T), dtype=np.int64)
    for i, (o, a, s) in enumerate(test_data):
        obs[i, :T] = o[:T]
        actions[i, :T-1] = a[:T-1]
        states[i, :T] = s[:T]

    B_ref = explicit_filter_batch(cscg_model, obs, actions)
    cscg_pos = cscg_position_belief(B_ref, obs, cscg_mapping, n_states)

    # SR is a static compressor - compress and decompress clone beliefs
    for n in range(N):
        for t in range(T):
            b_true = B_ref[n, t]
            h = sr.encode(b_true, obs[n, t])
            b_hat = sr.decode(h, obs[n, t])

            # Convert to position beliefs
            sr_pos = np.zeros(n_states)
            for k in range(K):
                x = cscg_mapping.get((int(obs[n, t]), k), 0)
                sr_pos[x] += b_hat[k]

            tv = compute_tv(cscg_pos[n, t].reshape(1, -1), sr_pos.reshape(1, -1))[0]
            all_tv.append(tv)

            pred = np.argmax(sr_pos)
            all_acc.append(int(pred == states[n, t]))

            p = max(sr_pos[states[n, t]], 1e-12)
            all_nll.append(-np.log(p))

    return {
        "position_tv": float(np.mean(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "online_dim": 2 * D,
        "total_params": 2 * D * O * K,
    }


def run_pca_evaluation(
    env: GridEnv,
    cscg_model: ActionClonedHMM,
    cscg_mapping: Dict,
    train_data,
    test_data,
    D: int,
    seed: int,
) -> dict:
    """Run PCA baseline evaluation."""
    from baselines.compressors import ObsConditionedPCA
    from utr_core.utr_loop import explicit_filter_batch

    K = cscg_model.K
    O = cscg_model.O
    n_states = len(env.free)

    # Train PCA on training beliefs
    N_train = len(train_data)
    T_train = min(len(train_data[0][0]), 500)
    obs_train = np.zeros((N_train, T_train), dtype=np.int64)
    for i, (o, a, s) in enumerate(train_data):
        obs_train[i, :T_train] = o[:T_train]

    B_train = explicit_filter_batch(cscg_model, obs_train,
                                    np.zeros((N_train, T_train - 1), dtype=np.int64))

    pca = ObsConditionedPCA(D=2 * D, seed=seed, n_obs=O, K=K)
    pca.fit_on_beliefs(B_train.reshape(-1, K), obs_train.reshape(-1))

    # Evaluate
    N = len(test_data)
    T = min(len(test_data[0][0]), 500)
    obs = np.zeros((N, T), dtype=np.int64)
    actions = np.zeros((N, T - 1), dtype=np.int64)
    states = np.zeros((N, T), dtype=np.int64)
    for i, (o, a, s) in enumerate(test_data):
        obs[i, :T] = o[:T]
        actions[i, :T-1] = a[:T-1]
        states[i, :T] = s[:T]

    B_ref = explicit_filter_batch(cscg_model, obs, actions)

    from baselines.wbu_belief.evaluate import cscg_position_belief
    cscg_pos = cscg_position_belief(B_ref, obs, cscg_mapping, n_states)

    all_tv = []
    all_acc = []
    all_nll = []
    for n in range(N):
        for t in range(T):
            b_true = B_ref[n, t]
            h = pca.encode(b_true, obs[n, t])
            b_hat = pca.decode(h, obs[n, t])

            pca_pos = np.zeros(n_states)
            for k in range(K):
                x = cscg_mapping.get((int(obs[n, t]), k), 0)
                pca_pos[x] += b_hat[k]

            tv = compute_tv(cscg_pos[n, t].reshape(1, -1), pca_pos.reshape(1, -1))[0]
            all_tv.append(tv)

            pred = np.argmax(pca_pos)
            all_acc.append(int(pred == states[n, t]))

            p = max(pca_pos[states[n, t]], 1e-12)
            all_nll.append(-np.log(p))

    return {
        "position_tv": float(np.mean(all_tv)),
        "position_accuracy": float(np.mean(all_acc)),
        "state_nll": float(np.mean(all_nll)),
        "online_dim": 2 * D,
        "total_params": 2 * D * O * K,
    }


def run_single_experiment(
    env_name: str,
    D: int,
    seed: int,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> dict:
    """Run a single experiment configuration.

    Returns dict with results for all methods.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Environment: {env_name}, D={D}, Seed={seed}")
        print(f"{'='*60}")

    # Create environment
    env = ENVIRONMENTS[env_name]()
    n_states = len(env.free)
    n_obs = env.n_obs
    n_actions = env.n_actions

    if verbose:
        print(f"Environment: {env.name}")
        print(f"  States: {n_states}, Obs: {n_obs}, Actions: {n_actions}")
        print(f"  Alias stats: {env.alias_stats()}")

    # Train CSCG
    if verbose:
        print("\n--- Training CSCG ---")
    cscg_model, cscg_mapping, cscg_train, cscg_test, cscg_hist, _ = train_cscg_model(
        env, train_n=30, test_n=5, length=1000, n_iter=30, restarts=2, seed=seed,
    )
    K = cscg_model.K
    if verbose:
        print(f"  CSCG trained: K={K}, final loglik={cscg_hist[-1]:.2f}")

    # Generate trajectory splits for WBU
    from baselines.wbu_belief.dataset import make_trajectory_splits
    split = make_trajectory_splits(env, n_train=20, n_val=3, n_test=5, length=500, seed=seed)

    # Train WBU-Belief (CSCG-distilled: uses CSCG clone space as latent space)
    if verbose:
        print("\n--- Training WBU-Belief (CSCG-distilled) ---")
    wbu_model, wbu_split, wbu_info = train_wbu_belief_cscg(
        env, cscg_model, d_complex=D, seed=seed,
        n_train_traj=20, n_val_traj=3, n_test_traj=5,
        traj_length=500, updater_epochs=200,
        traj_batch_size=8, seq_len=50,
        device=device, verbose=verbose,
    )

    # Evaluate WBU-Belief
    if verbose:
        print("\n--- Evaluating WBU-Belief ---")
    wbu_results = evaluate_wbu_belief_cscg(
        wbu_model, split.test, cscg_model, cscg_mapping, env, device=device,
    )
    if verbose:
        print(f"  WBU-Belief: TV={wbu_results['position_tv']:.4f}, "
              f"Acc={wbu_results['position_accuracy']:.4f}, "
              f"NLL={wbu_results['state_nll']:.4f}")

    # Evaluate UTR
    if verbose:
        print("\n--- Evaluating UTR ---")
    utr_results = run_utr_evaluation(
        env, cscg_model, cscg_mapping, cscg_train, cscg_test, D, seed,
    )
    if verbose:
        print(f"  UTR: TV={utr_results['position_tv']:.4f}, "
              f"Acc={utr_results['position_accuracy']:.4f}, "
              f"NLL={utr_results['state_nll']:.4f}")

    # Evaluate SR
    if verbose:
        print("\n--- Evaluating SR ---")
    sr_results = run_sr_evaluation(
        env, cscg_model, cscg_mapping, cscg_train, cscg_test, D, seed,
    )
    if verbose:
        print(f"  SR: TV={sr_results['position_tv']:.4f}, "
              f"Acc={sr_results['position_accuracy']:.4f}")

    # Evaluate PCA
    if verbose:
        print("\n--- Evaluating PCA ---")
    pca_results = run_pca_evaluation(
        env, cscg_model, cscg_mapping, cscg_train, cscg_test, D, seed,
    )
    if verbose:
        print(f"  PCA: TV={pca_results['position_tv']:.4f}, "
              f"Acc={pca_results['position_accuracy']:.4f}")

    # Ablation 1: Observation-only MLP
    if verbose:
        print("\n--- Ablation: Obs-only MLP ---")
    from baselines.wbu_belief.ablations import (
        train_obs_only_mlp, train_gru_predictor, evaluate_ablation,
    )
    obs_model = train_obs_only_mlp(
        split.train, n_obs, n_states, n_epochs=50, device=device,
    )
    obs_results = evaluate_ablation(
        obs_model, split.test, env, device=device, model_type="obs_only",
    )
    if verbose:
        print(f"  Obs-only: Acc={obs_results['position_accuracy']:.4f}, "
              f"NLL={obs_results['state_nll']:.4f}")

    # Ablation 2: GRU state predictor
    if verbose:
        print("\n--- Ablation: GRU predictor ---")
    gru_model = train_gru_predictor(
        split.train, n_obs, n_actions, n_states,
        hidden_dim=64, n_epochs=50, device=device, verbose=False,
    )
    gru_results = evaluate_ablation(
        gru_model, split.test, env, device=device, model_type="gru",
    )
    if verbose:
        print(f"  GRU: Acc={gru_results['position_accuracy']:.4f}, "
              f"NLL={gru_results['state_nll']:.4f}")

    return {
        "env": env_name,
        "D": D,
        "seed": seed,
        "n_states": n_states,
        "n_obs": n_obs,
        "K_cscg": K,
        "k_lat": K,  # WBU-Belief uses CSCG's K clones as latent space
        "CSCG_oracle": {
            "position_accuracy": wbu_results["cscg_position_accuracy"],
            "position_tv": 0.0,
            "state_nll": 0.0,
            "online_dim": "variable",
            "total_params": 0,
            "privileged_state": False,
        },
        "UTR": {
            **utr_results,
            "privileged_state": False,
        },
        "WBU-Belief": {
            "position_tv": wbu_results["position_tv"],
            "position_accuracy": wbu_results["position_accuracy"],
            "state_nll": wbu_results["state_nll"],
            "brier_score": wbu_results["brier_score"],
            "online_dim": wbu_results["sub_belief_dim"],
            "total_params": wbu_results["total_params"],
            "latent_model_params": wbu_results["latent_model_params"],
            "updater_params": wbu_results["updater_params"],
            "inference_time_ms": wbu_results["inference_time_ms"],
            "k_lat": wbu_results["k_lat"],
            "privileged_state": True,
            "training_time_s": wbu_info["total_time_s"],
        },
        "SR": {
            **sr_results,
            "privileged_state": False,
        },
        "PCA": {
            **pca_results,
            "privileged_state": False,
        },
        "ObsOnly": {
            **obs_results,
            "online_dim": n_obs,
            "privileged_state": False,
        },
        "GRU": {
            **gru_results,
            "online_dim": 64,  # hidden_dim
            "privileged_state": False,
        },
    }


def main():
    """Run full experiment and save results."""
    output_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cpu")
    all_results = []

    for env_name in ENVIRONMENTS:
        for D in D_VALUES:
            for seed in SEEDS:
                try:
                    result = run_single_experiment(env_name, D, seed, device)
                    all_results.append(result)
                except Exception as e:
                    print(f"ERROR: {env_name} D={D} seed={seed}: {e}")
                    import traceback
                    traceback.print_exc()
                    all_results.append({
                        "env": env_name, "D": D, "seed": seed, "error": str(e),
                    })

    # Save raw results
    raw_path = os.path.join(output_dir, "wbu_baseline_raw_results.json")
    with open(raw_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nRaw results saved to {raw_path}")

    # Generate summary table
    summary = generate_summary_table(all_results)
    summary_path = os.path.join(output_dir, "wbu_baseline_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {summary_path}")

    # Print summary
    print_summary(summary)

    return all_results, summary


def generate_summary_table(results: List[dict]) -> dict:
    """Aggregate results across seeds."""
    summary = defaultdict(lambda: defaultdict(list))

    for r in results:
        if "error" in r:
            continue
        env = r["env"]
        D = r["D"]
        key = f"{env}_D{D}"
        for method in ["CSCG_oracle", "UTR", "WBU-Belief", "SR", "PCA", "ObsOnly", "GRU"]:
            if method in r:
                for metric in ["position_tv", "position_accuracy", "state_nll",
                               "total_params", "online_dim", "inference_time_ms"]:
                    if metric in r[method]:
                        val = r[method][metric]
                        if isinstance(val, (int, float)):
                            summary[key][f"{method}_{metric}"].append(val)

    # Compute mean and std
    final = {}
    for key, metrics in summary.items():
        final[key] = {}
        for metric, values in metrics.items():
            if values:
                final[key][f"{metric}_mean"] = float(np.mean(values))
                final[key][f"{metric}_std"] = float(np.std(values))
                final[key][f"{metric}_values"] = [float(v) for v in values]

    return final


def print_summary(summary: dict):
    """Print a formatted summary table."""
    print("\n" + "=" * 80)
    print("SUMMARY TABLE: WBU-Belief Baseline Comparison")
    print("=" * 80)
    print(f"{'Config':<25} {'Method':<15} {'Pos TV':<10} {'Pos Acc':<10} {'NLL':<10} {'Params':<10}")
    print("-" * 80)

    for key in sorted(summary.keys()):
        for method in ["CSCG_oracle", "UTR", "WBU-Belief", "SR", "PCA", "ObsOnly", "GRU"]:
            tv_key = f"{method}_position_tv_mean"
            acc_key = f"{method}_position_accuracy_mean"
            nll_key = f"{method}_state_nll_mean"
            param_key = f"{method}_total_params_mean"

            if tv_key in summary[key]:
                tv = summary[key][tv_key]
                acc = summary[key].get(acc_key, 0)
                nll = summary[key].get(nll_key, 0)
                params = summary[key].get(param_key, 0)
                print(f"{key:<25} {method:<15} {tv:<10.4f} {acc:<10.4f} {nll:<10.4f} {params:<10.0f}")


if __name__ == "__main__":
    main()

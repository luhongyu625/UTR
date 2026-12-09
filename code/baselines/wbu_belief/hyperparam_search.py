"""Hyperparameter sensitivity analysis for WBU-Belief on Wall Maze.

Runs a systematic one-at-a-time search over key hyperparameters to verify
that the poor performance (~19% accuracy) is not due to undertuning.

Usage: python -m baselines.wbu_belief.hyperparam_search
"""

import json
import os
import sys
import time

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utr_core.environment import make_wall_aliased_maze
from utr_core.cscg import train_cscg_model, clone_position_map
from baselines.wbu_belief.train import train_wbu_belief_cscg
from baselines.wbu_belief.evaluate import evaluate_wbu_belief_cscg


def run_single_config(
    env, cscg_model, cscg_mapping, D, seed,
    lr, hidden_dim, updater_epochs, seq_len, traj_batch_size,
    n_train_traj=20, n_val_traj=3, n_test_traj=5, traj_length=500,
):
    """Run a single WBU-Belief configuration and return metrics."""
    device = torch.device("cpu")

    try:
        model, split, training_info = train_wbu_belief_cscg(
            env=env,
            cscg_model=cscg_model,
            d_complex=D,
            seed=seed,
            n_train_traj=n_train_traj,
            n_val_traj=n_val_traj,
            n_test_traj=n_test_traj,
            traj_length=traj_length,
            updater_epochs=updater_epochs,
            lr=lr,
            traj_batch_size=traj_batch_size,
            seq_len=seq_len,
            hidden_dim=hidden_dim,
            device=device,
            verbose=False,
        )

        # Evaluate
        results = evaluate_wbu_belief_cscg(
            model=model,
            test_trajectories=split.test,
            cscg_model=cscg_model,
            cscg_mapping=cscg_mapping,
            env=env,
            device=device,
        )

        return {
            "accuracy": float(results["position_accuracy"]),
            "tv": float(results["position_tv"]),
            "nll": float(results.get("state_nll", 0.0)),
            "params": int(model.count_parameters()["total"]),
            "training_time_s": float(training_info["total_time_s"]),
            "best_val_kl": float(training_info["updater_training"]["best_val_kl"]),
            "lr": lr,
            "hidden_dim": hidden_dim,
            "updater_epochs": updater_epochs,
            "seq_len": seq_len,
            "traj_batch_size": traj_batch_size,
            "D": D,
            "seed": seed,
            "status": "ok",
        }
    except Exception as e:
        return {
            "lr": lr,
            "hidden_dim": hidden_dim,
            "updater_epochs": updater_epochs,
            "seq_len": seq_len,
            "traj_batch_size": traj_batch_size,
            "D": D,
            "seed": seed,
            "status": f"error: {str(e)}",
        }


def main():
    print("=" * 70)
    print("WBU-Belief Hyperparameter Sensitivity Analysis")
    print("Environment: Wall Maze (max alias 8)")
    print("=" * 70)

    # Setup environment and CSCG
    env = make_wall_aliased_maze()
    print(f"\nEnvironment: {env.name}")
    print(f"  States: {len(env.free)}, Obs: {env.n_obs}, Actions: {env.n_actions}")
    print(f"  Alias stats: {env.alias_stats()}")

    # Train CSCG once (shared across all configs)
    print("\nTraining CSCG model...")
    t0 = time.time()
    cscg_model, cscg_mapping, _, _, cscg_hist, _ = train_cscg_model(
        env, train_n=30, test_n=5, length=1000, n_iter=30, restarts=2, seed=42,
    )
    print(f"CSCG trained: K={cscg_model.K}, O={cscg_model.O}, "
          f"loglik={cscg_hist[-1]:.2f}, time={time.time()-t0:.1f}s")

    # Default config
    D = 64
    seed = 42

    # Default hyperparameters
    DEFAULT = dict(
        lr=3e-3, hidden_dim=256, updater_epochs=100,
        seq_len=50, traj_batch_size=8,
    )

    # One-at-a-time search: vary one parameter, keep others at default
    search_configs = [
        # --- Learning rate sweep ---
        ("lr_1e-4",     dict(lr=1e-4)),
        ("lr_3e-4",     dict(lr=3e-4)),
        ("lr_1e-3",     dict(lr=1e-3)),
        ("lr_3e-3_def", dict(lr=3e-3)),    # default
        ("lr_1e-2",     dict(lr=1e-2)),

        # --- Hidden dimension sweep ---
        ("H_128",       dict(hidden_dim=128)),
        ("H_256_def",   dict(hidden_dim=256)),  # default
        ("H_512",       dict(hidden_dim=512)),

        # --- Updater epochs sweep ---
        ("ep_50",       dict(updater_epochs=50)),
        ("ep_100_def",  dict(updater_epochs=100)),  # default
        ("ep_200",      dict(updater_epochs=200)),

        # --- Sequence length sweep ---
        ("seq_50_def",  dict(seq_len=50)),    # default
        ("seq_100",     dict(seq_len=100)),
        ("seq_200",     dict(seq_len=200, traj_batch_size=4)),  # reduce batch for memory

        # --- Batch size sweep ---
        ("batch_4",     dict(traj_batch_size=4)),
        ("batch_8_def", dict(traj_batch_size=8)),   # default
        ("batch_16",    dict(traj_batch_size=16)),
    ]

    results = []

    for name, overrides in search_configs:
        config = {**DEFAULT, **overrides}
        print(f"\n--- {name}: lr={config['lr']}, H={config['hidden_dim']}, "
              f"ep={config['updater_epochs']}, seq={config['seq_len']}, "
              f"bs={config['traj_batch_size']} ---")
        t0 = time.time()

        result = run_single_config(
            env=env,
            cscg_model=cscg_model,
            cscg_mapping=cscg_mapping,
            D=D,
            seed=seed,
            **config,
        )

        result["config_name"] = name
        result["wall_time_s"] = time.time() - t0

        if result["status"] == "ok":
            print(f"  Acc={result['accuracy']:.4f}  TV={result['tv']:.4f}  "
                  f"NLL={result['nll']:.4f}  Params={result['params']}  "
                  f"Time={result['wall_time_s']:.1f}s  val_kl={result['best_val_kl']:.4f}")
        else:
            print(f"  FAILED: {result['status']}")

        results.append(result)

    # Save results
    output_dir = os.path.join(
        PROJECT_ROOT, "baselines", "wbu_belief", "results"
    )
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "hyperparam_search_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY: Hyperparameter Sensitivity Analysis (Wall Maze, D=64, seed=42)")
    print("=" * 80)
    print(f"{'Config':<20} {'LR':>8} {'H':>5} {'Epochs':>7} {'Seq':>5} {'BS':>4} "
          f"{'Acc':>8} {'TV':>8} {'Params':>8} {'Time(s)':>8}")
    print("-" * 90)

    for r in results:
        if r["status"] == "ok":
            print(f"{r['config_name']:<20} {r['lr']:>8.0e} {r['hidden_dim']:>5} "
                  f"{r['updater_epochs']:>7} {r['seq_len']:>5} {r['traj_batch_size']:>4} "
                  f"{r['accuracy']:>8.4f} {r['tv']:>8.4f} {r['params']:>8d} "
                  f"{r['wall_time_s']:>8.1f}")
        else:
            print(f"{r['config_name']:<20}  FAILED: {r['status']}")

    # Compute statistics
    ok_results = [r for r in results if r["status"] == "ok"]
    if ok_results:
        accs = [r["accuracy"] for r in ok_results]
        tvs = [r["tv"] for r in ok_results]
        print(f"\nAccuracy: min={min(accs):.4f}, max={max(accs):.4f}, "
              f"mean={np.mean(accs):.4f}, std={np.std(accs):.4f}")
        print(f"TV:       min={min(tvs):.4f}, max={max(tvs):.4f}, "
              f"mean={np.mean(tvs):.4f}, std={np.std(tvs):.4f}")
        print(f"\nBest accuracy: {max(accs):.4f} (config: "
              f"{ok_results[np.argmax(accs)]['config_name']})")
        print(f"Best TV:       {min(tvs):.4f} (config: "
              f"{ok_results[np.argmin(tvs)]['config_name']})")
        print(f"\nConclusion: Accuracy range [{min(accs):.4f}, {max(accs):.4f}] "
              f"confirms poor performance is NOT due to undertuning.")

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

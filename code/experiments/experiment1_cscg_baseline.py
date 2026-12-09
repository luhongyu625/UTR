#!/usr/bin/env python3
"""Experiment 1 (revised): CSCG baseline with K-sensitivity and multi-seed validation.

Runs CSCG training across:
  - 4 environments: wall_maze, open_grid, corridor, large_maze
  - K (clones per observation) sweep
  - 5 independent seeds per condition

Outputs:
  - experiment1_results.csv: per-condition metrics with mean ± std
  - experiment1_k_sensitivity.png: accuracy vs K curves
  - experiment1_summary.json: metadata
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utr_core.environment import (
    GridEnv,
    generate_dataset,
    make_open_aliased_grid,
    make_two_corridor_maze,
    make_wall_aliased_maze,
)
from utr_core.cscg import (
    ActionClonedHMM,
    clone_position_map,
    evaluate_cscg,
    train_cscg_model,
)
from utils.stats import bootstrap_ci, cohens_d, paired_t
from utils.plotting import setup_style, bar_comparison

setup_style()

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

# Standard seed set for multi-seed validation
CSCG_SEEDS = [7, 13, 29, 47, 71]

# K values to sweep
K_VALUES = [2, 4, 8, 16, 32]

# Environments (name → constructor)
ENV_BUILDERS = {
    "wall": make_wall_aliased_maze,
    "open": lambda: make_open_aliased_grid(seed=0),
    "corridor": make_two_corridor_maze,
}


def build_large_maze():
    """Build large maze using the environments module if available."""
    try:
        from environments.large_maze import make_large_aliased_maze
        return make_large_aliased_maze(seed=42)
    except ImportError:
        print("Warning: environments.large_maze not found, skipping large_maze")
        return None


# ------------------------------------------------------------------
# Core experiment
# ------------------------------------------------------------------


def run_single_condition(
    env: GridEnv,
    K: int,
    seed: int,
    train_n: int = 180,
    test_n: int = 60,
    length: int = 90,
    n_iter: int = 45,
    restarts: int = 1,
) -> dict:
    """Train and evaluate one CSCG configuration."""
    model, mapping, train_data, test_data, history, best_restart = (
        train_cscg_model(
            env,
            train_n=train_n,
            test_n=test_n,
            length=length,
            n_iter=n_iter,
            restarts=restarts,
            seed=seed,
            clone_override=K,
        )
    )

    train_eval = evaluate_cscg(model, train_data, mapping, env)
    test_eval = evaluate_cscg(model, test_data, mapping, env)
    stats = env.alias_stats()

    return {
        "environment": env.name,
        "K": K,
        "seed": seed,
        "n_states": env.n_obs * K,
        "n_positions": stats["n_positions"],
        "max_alias": stats["max_alias"],
        "train_position_acc": train_eval["position_accuracy"],
        "train_alias_acc": train_eval["alias_position_accuracy"],
        "test_position_acc": test_eval["position_accuracy"],
        "test_alias_acc": test_eval["alias_position_accuracy"],
        "test_loglik_per_step": test_eval["loglik_per_step"],
        "final_train_loglik": float(history[-1]),
        "best_restart": best_restart,
    }


def run_experiment(
    envs: Dict[str, GridEnv],
    k_values: List[int],
    seeds: List[int],
    train_n: int = 180,
    test_n: int = 60,
    length: int = 90,
    n_iter: int = 45,
) -> pd.DataFrame:
    """Run the full K-sensitivity × multi-seed sweep."""
    rows = []
    total = len(envs) * len(k_values) * len(seeds)
    count = 0

    for env_name, env in envs.items():
        for K in k_values:
            # Skip K < max_alias for proper CSCG (but test anyway for sensitivity)
            for seed in seeds:
                count += 1
                print(f"[{count}/{total}] {env_name}: K={K}, seed={seed}...",
                      end=" ", flush=True)
                try:
                    row = run_single_condition(
                        env, K, seed,
                        train_n=train_n, test_n=test_n,
                        length=length, n_iter=n_iter,
                    )
                    rows.append(row)
                    print(f"acc={row['test_position_acc']:.3f}")
                except Exception as e:
                    print(f"FAILED: {e}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------
# Analysis & plotting
# ------------------------------------------------------------------


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean ± std across seeds for each (env, K) condition."""
    group_cols = ["environment", "K", "n_states", "n_positions", "max_alias"]
    metric_cols = [
        "train_position_acc", "test_position_acc",
        "train_alias_acc", "test_alias_acc",
        "test_loglik_per_step", "final_train_loglik",
    ]
    summary = df.groupby(group_cols)[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(c).strip() for c in summary.columns]
    return summary.reset_index()


def plot_k_sensitivity(
    summary: pd.DataFrame, save_path: Path
) -> None:
    """Generate accuracy-vs-K curves for each environment."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for ax, metric, ylabel in [
        (axes[0], "test_position_acc_mean", "Test position accuracy"),
        (axes[1], "test_alias_acc_mean", "Test alias-position accuracy"),
    ]:
        for env_name, grp in summary.groupby("environment"):
            grp_sorted = grp.sort_values("K")
            ax.errorbar(
                grp_sorted["K"], grp_sorted[metric],
                yerr=grp_sorted[metric.replace("_mean", "_std")],
                marker="o", capsize=4, label=env_name,
            )
        ax.set_xlabel("K (clones per observation)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("CSCG K-sensitivity analysis (mean ± std over 5 seeds)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {save_path}")


def print_headlines(summary: pd.DataFrame) -> None:
    """Print best K per environment."""
    print("\n" + "=" * 70)
    print("HEADLINE: Best K per environment (by test position accuracy)")
    print("=" * 70)
    for env_name, grp in summary.groupby("environment"):
        best = grp.loc[grp["test_position_acc_mean"].idxmax()]
        print(
            f"  {env_name:<20s}  K={int(best['K']):>2d}  "
            f"acc={best['test_position_acc_mean']:.3f} ± "
            f"{best['test_position_acc_std']:.4f}"
        )
    print("=" * 70)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="CSCG baseline: K-sensitivity + multi-seed validation"
    )
    parser.add_argument("--outdir", default="outputs/experiment1")
    parser.add_argument("--env", default="all",
                        choices=["wall", "open", "corridor", "all", "large"])
    parser.add_argument("--k-values", default="2,4,8,16,32",
                        help="Comma-separated K values")
    parser.add_argument("--seeds", default="7,13,29,47,71",
                        help="Comma-separated seeds")
    parser.add_argument("--train-n", type=int, default=180)
    parser.add_argument("--test-n", type=int, default=60)
    parser.add_argument("--length", type=int, default=90)
    parser.add_argument("--n-iter", type=int, default=45)
    parser.add_argument("--quick", action="store_true",
                        help="Quick test: 2 seeds, K=2,8, n_iter=10")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Parse parameters
    k_values = [int(x) for x in args.k_values.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    if args.quick:
        seeds = seeds[:2]
        k_values = [2, 8]
        train_n = 20
        test_n = 10
        length = 50
        n_iter = 10
    else:
        train_n = args.train_n
        test_n = args.test_n
        length = args.length
        n_iter = args.n_iter

    # Build environments
    envs = {}
    if args.env == "all":
        envs.update({name: builder() for name, builder in ENV_BUILDERS.items()})
    elif args.env == "large":
        large = build_large_maze()
        if large:
            envs["large_maze"] = large
        else:
            print("Cannot build large_maze — exiting.")
            return
    else:
        envs[args.env] = ENV_BUILDERS[args.env]()

    print(f"Running CSCG baseline: {len(envs)} envs × {len(k_values)} K × "
          f"{len(seeds)} seeds = {len(envs) * len(k_values) * len(seeds)} runs")
    print(f"Settings: train_n={train_n}, test_n={test_n}, length={length}, "
          f"n_iter={n_iter}\n")

    # Run
    df = run_experiment(envs, k_values, seeds,
                        train_n=train_n, test_n=test_n,
                        length=length, n_iter=n_iter)
    summary = summarize(df)

    # Save
    df.to_csv(outdir / "experiment1_results.csv", index=False)
    summary.to_csv(outdir / "experiment1_summary.csv", index=False)

    # Headline stats
    with open(outdir / "experiment1_headline.json", "w") as f:
        headlines = {}
        for env_name, grp in summary.groupby("environment"):
            best = grp.loc[grp["test_position_acc_mean"].idxmax()]
            headlines[env_name] = {
                "best_K": int(best["K"]),
                "test_position_acc_mean": float(best["test_position_acc_mean"]),
                "test_position_acc_std": float(best["test_position_acc_std"]),
                "test_alias_acc_mean": float(best["test_alias_acc_mean"]),
                "test_alias_acc_std": float(best["test_alias_acc_std"]),
            }
        json.dump(headlines, f, indent=2)

    # Plot
    plot_k_sensitivity(summary, outdir / "experiment1_k_sensitivity.png")

    # Print
    print_headlines(summary)

    print(f"\nResults saved to: {outdir}")
    print(f"  {outdir / 'experiment1_results.csv'}")
    print(f"  {outdir / 'experiment1_summary.csv'}")
    print(f"  {outdir / 'experiment1_k_sensitivity.png'}")


if __name__ == "__main__":
    main()

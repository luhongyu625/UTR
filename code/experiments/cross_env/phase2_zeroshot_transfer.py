"""Phase 2 (Scheme B): Zero-Shot Downstream Module Transfer.

Proves that fixing belief representation to D dimensions has engineering value:
a classifier trained on old environments' h_t transfers zero-shot to new
environments, because the input dimension is always D.

CSCG's O×K belief b_t cannot do this — K varies across environments.

Experiment:
  1. On old envs (B, C, D): collect h_t + discovery labels (binary)
  2. Train logistic regression on h_t → "will next step enter a new region?"
  3. On new env (A): apply classifier zero-shot, measure AUC
  4. Compare: role-RFF h_t vs random-RFF h_t vs s_t vs chance baseline

Key claim: role-RFF UTR achieves above-chance zero-shot transfer;
          random-RFF UTR and CSCG b_t (dimension-mismatched) cannot.
"""

from __future__ import annotations

import argparse, json, os, sys, time, random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_experiment_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_experiment_dir))
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, "utr_core"))

from role_rff import RoleRFFCodebook, StructuralConfidence, compute_structural_fingerprint
from phase1_build_library_v4 import (
    SimpleGridEnv, make_scene_a,
    ActionClonedHMM, generate_dataset, train_cscg_model, evaluate_cscg,
    clone_position_map, normalize_vec, normalize_rows,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score


# ═══════════════════════════════════════════════════════════════
# Data Collection
# ═══════════════════════════════════════════════════════════════

def collect_h_t_labels(
    env, model, codebook, kappa, n_traj, length, seed, use_real_imag=True
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect (h_t, label) pairs from exploration trajectories.

    Label = 1 if the NEXT state is previously unvisited (discovery).
    h_t is encoded from CSCG belief using the given codebook.

    Parameters
    ----------
    use_real_imag : bool
        If True, returns (2D,) real vector [real(h), imag(h)].
        If False, returns (2D,) from only real part (for s_t compatibility).
    """
    rng = random.Random(seed)
    X, y = [], []
    visited_global = set()

    for _ in range(n_traj):
        state = rng.choice(env.free)
        obs = env.observe(state)
        b_t = normalize_vec(model.pi[obs])
        visited = set()
        visited.add(env.state_to_idx[state])

        for step in range(length - 1):
            o_t = int(obs)

            if use_real_imag:
                h_t = codebook.encode_h(b_t[None, :], np.array([o_t]))[0]
                x_vec = np.concatenate([np.real(h_t), np.imag(h_t)])
            else:
                h_t = codebook.encode_s(b_t[None, :], np.array([o_t]), kappa)[0]
                x_vec = np.concatenate([np.real(h_t), np.imag(h_t)])

            # Random action
            a = rng.randrange(4)
            a_str = {0: "U", 1: "D", 2: "L", 3: "R"}[a]
            state_next = env.step(state, a_str)
            obs_next = env.observe(state_next)
            state_next_idx = env.state_to_idx[state_next]

            # Label: discovering a new state?
            label = 1.0 if state_next_idx not in visited else 0.0
            visited.add(state_next_idx)
            visited_global.add(state_next_idx)

            X.append(x_vec)
            y.append(label)

            # Update belief
            M = model.T[a, o_t, :, int(obs_next), :]
            b_t = normalize_rows(b_t[None, :] @ M)[0]
            obs = obs_next
            state = state_next

    return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)


def collect_b_t_labels(
    env, model, n_traj, length, seed,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collect raw CSCG belief (b_t, label) pairs.

    Label = 1 if NEXT state is previously unvisited.
    Used as baseline: pad b_t to max K across envs and train classifier.
    If CSCG b_t can zero-shot transfer after padding → fixed-D not unique.
    """
    rng = random.Random(seed)
    X, y = [], []

    for _ in range(n_traj):
        state = rng.choice(env.free)
        obs = env.observe(state)
        b_t = normalize_vec(model.pi[obs])
        visited = set()
        visited.add(env.state_to_idx[state])

        for step in range(length - 1):
            o_t = int(obs)

            # Record raw belief as feature vector
            X.append(b_t.copy())

            # Random action
            a = rng.randrange(4)
            a_str = {0: "U", 1: "D", 2: "L", 3: "R"}[a]
            state_next = env.step(state, a_str)
            obs_next = env.observe(state_next)
            state_next_idx = env.state_to_idx[state_next]

            label = 1.0 if state_next_idx not in visited else 0.0
            visited.add(state_next_idx)
            y.append(label)

            # Update belief
            M = model.T[a, o_t, :, int(obs_next), :]
            b_t = normalize_rows(b_t[None, :] @ M)[0]
            obs = obs_next
            state = state_next

    return np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase1_dir", type=str, default="../../outputs/phase1_v4_full")
    p.add_argument("--outdir", type=str, default="../../outputs/phase2_zeroshot")
    p.add_argument("--n_traj", type=int, default=100)
    p.add_argument("--traj_len", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # ── Load Phase 1 ─────────────────────────────────────────
    phase1_dir = Path(args.phase1_dir)
    data = np.load(phase1_dir / "phase1_data.npz", allow_pickle=True)
    omega_role = data["omega_role"]
    D = omega_role.shape[0]
    train_seeds = [43, 44, 45]

    # Reconstruct codebooks and models for old envs
    old_data = []
    for i, s in enumerate(train_seeds):
        label = chr(ord("B") + i)
        T_arr = data[f"T_{label}"]
        pi_arr = data[f"pi_{label}"]
        kappa_arr = data[f"kappa_{label}"]

        # Reconstruct minimal model for belief propagation
        env = make_scene_a(room_size=5, n_obs=8, seed=s)
        model = ActionClonedHMM(env.n_obs, env.n_actions, T_arr.shape[2], seed=s)
        model.T = T_arr; model.pi = pi_arr
        model.O = env.n_obs; model.A = env.n_actions; model.K = T_arr.shape[2]

        # Fingerprint + codebook
        fp = compute_structural_fingerprint(model, env)
        cb = RoleRFFCodebook.create(rho=fp.rho, D=D, omega_role=omega_role, seed=s)

        old_data.append((env, model, cb, kappa_arr, label))

    # ── Collect training data from old envs ──────────────────
    print("\n" + "=" * 60)
    print("Step 1: Collect training data from old environments")
    print("=" * 60)

    X_train_role, y_train_role = [], []
    X_train_rand, y_train_rand = [], []
    X_train_s, y_train_s = [], []
    X_train_cscg, y_train_cscg = [], []

    for env, model, cb, kappa, label in old_data:
        print(f"\n  Scene {label}: generating {args.n_traj} x {args.traj_len} trajectories")

        # Role-RFF h_t
        X, y = collect_h_t_labels(env, model, cb, kappa, args.n_traj, args.traj_len,
                                    args.seed, use_real_imag=True)
        X_train_role.append(X); y_train_role.append(y)
        print(f"    Role-RFF h_t: {len(X)} samples, discovery_rate={y.mean():.3f}")

        # Random-RFF h_t: use random fingerprints
        random_rho = np.random.rand(*cb.r.shape[:2], cb.F).astype(np.float32)
        cb_rand = RoleRFFCodebook.create(rho=random_rho, D=D, seed=(ord(label) + 100) * 1000)
        X_r, y_r = collect_h_t_labels(env, model, cb_rand, kappa, args.n_traj,
                                       args.traj_len, args.seed+1000, use_real_imag=True)
        X_train_rand.append(X_r); y_train_rand.append(y_r)
        print(f"    Random-RFF h_t: {len(X_r)} samples, discovery_rate={y_r.mean():.3f}")

        # s_t (role-level trace)
        X_s, y_s = collect_h_t_labels(env, model, cb, kappa, args.n_traj,
                                       args.traj_len, args.seed+2000, use_real_imag=False)
        X_train_s.append(X_s); y_train_s.append(y_s)
        print(f"    s_t (role trace): {len(X_s)} samples, discovery_rate={y_s.mean():.3f}")

        # Raw CSCG b_t (for padding baseline)
        X_c, y_c = collect_b_t_labels(env, model, args.n_traj, args.traj_len, args.seed+3000)
        X_train_cscg.append(X_c); y_train_cscg.append(y_c)
        print(f"    CSCG b_t (raw): {len(X_c)} samples, dim={X_c.shape[1]}")

    X_train_role = np.concatenate(X_train_role); y_train_role = np.concatenate(y_train_role)
    X_train_rand = np.concatenate(X_train_rand); y_train_rand = np.concatenate(y_train_rand)
    X_train_s = np.concatenate(X_train_s); y_train_s = np.concatenate(y_train_s)
    y_train_cscg = np.concatenate(y_train_cscg)

    # Pad CSCG b_t to max K across all old envs
    K_max_old = max(X.shape[1] for X in X_train_cscg)
    X_train_cscg_padded = np.stack([
        np.pad(X, (0, K_max_old - X.shape[1])) for X in X_train_cscg
    ])
    print(f"\n  CSCG b_t padded to K_max={K_max_old}, feat_dim={X_train_cscg_padded.shape[1]}")

    # ── Train classifiers ────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 2: Training logistic regression classifiers")
    print("=" * 60)

    # Subsample to balance classes (discovery events are rare: ~1/max_alias ~ 1/60)
    def balance_subsample(X, y, max_samples=20000):
        pos_idx = np.where(y > 0.5)[0]
        neg_idx = np.where(y <= 0.5)[0]
        n_pos = min(len(pos_idx), max_samples // 2)
        n_neg = min(len(neg_idx), max_samples // 2)
        rng = np.random.default_rng(42)
        idx = np.concatenate([
            rng.choice(pos_idx, n_pos, replace=False),
            rng.choice(neg_idx, n_neg, replace=False),
        ])
        rng.shuffle(idx)
        return X[idx], y[idx]

    Xb_role, yb_role = balance_subsample(X_train_role, y_train_role)
    Xb_rand, yb_rand = balance_subsample(X_train_rand, y_train_rand)
    Xb_s, yb_s = balance_subsample(X_train_s, y_train_s)
    Xb_cscg, yb_cscg = balance_subsample(X_train_cscg_padded, y_train_cscg)

    clf_role = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xb_role, yb_role)
    clf_rand = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xb_rand, yb_rand)
    clf_s = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xb_s, yb_s)
    clf_cscg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xb_cscg, yb_cscg)

    train_acc_role = clf_role.score(Xb_role, yb_role)
    train_acc_rand = clf_rand.score(Xb_rand, yb_rand)
    train_acc_s = clf_s.score(Xb_s, yb_s)
    train_acc_cscg = clf_cscg.score(Xb_cscg, yb_cscg)
    print(f"  Role-RFF h_t   train acc: {train_acc_role:.4f}")
    print(f"  Random-RFF h_t train acc: {train_acc_rand:.4f}")
    print(f"  s_t (role)     train acc: {train_acc_s:.4f}")
    print(f"  CSCG b_t (pad) train acc: {train_acc_cscg:.4f}")

    # ── Zero-shot test on new environment ────────────────────
    print("\n" + "=" * 60)
    print("Step 3: Zero-shot transfer to new environment (Scene A)")
    print("=" * 60)

    new_env = make_scene_a(room_size=5, n_obs=8, seed=42)
    stats = new_env.alias_stats()

    # Train CSCG on new env
    new_model, _, _, _, new_hist, _ = train_cscg_model(
        new_env, train_n=50, test_n=20, length=2000, n_iter=50,
        restarts=3, seed=42+100)
    K_new = new_model.K
    print(f"\n  Scene A: K={K_new}, loglik={new_hist[-1]:.1f}")

    fp_new = compute_structural_fingerprint(new_model, new_env)
    conf_new = StructuralConfidence.from_model(new_model)
    cb_new = RoleRFFCodebook.create(rho=fp_new.rho, D=D, omega_role=omega_role, seed=42+2000)

    # Random RFF for new env
    random_rho_new = np.random.rand(*fp_new.rho.shape).astype(np.float32)
    cb_rand_new = RoleRFFCodebook.create(rho=random_rho_new, D=D, seed=9999)

    # Collect test data
    X_test_role, y_test = collect_h_t_labels(
        new_env, new_model, cb_new, conf_new.kappa,
        args.n_traj, args.traj_len, args.seed+999, use_real_imag=True)
    X_test_rand, _ = collect_h_t_labels(
        new_env, new_model, cb_rand_new, conf_new.kappa,
        args.n_traj, args.traj_len, args.seed+999, use_real_imag=True)
    X_test_s, _ = collect_h_t_labels(
        new_env, new_model, cb_new, conf_new.kappa,
        args.n_traj, args.traj_len, args.seed+999, use_real_imag=False)

    # CSCG b_t for new env → pad to same max_K
    X_test_cscg, y_test_cscg = collect_b_t_labels(
        new_env, new_model, args.n_traj, args.traj_len, args.seed+999)
    K_new_cscg = X_test_cscg.shape[1]
    K_max_all = max(K_max_old, K_new_cscg)
    # Re-pad training data to global max K
    X_train_cscg_padded = np.stack([
        np.pad(X, (0, K_max_all - X.shape[1])) for X in X_train_cscg
    ]) if K_max_all > K_max_old else X_train_cscg_padded
    X_test_cscg_padded = np.stack([
        np.pad(X, (0, K_max_all - X.shape[1])) for X in X_test_cscg
    ]) if K_max_all > K_new_cscg else X_test_cscg
    print(f"\n  CSCG b_t global max K={K_max_all} (old={K_max_old}, new={K_new_cscg})")

    Xb_test_role, yb_test = balance_subsample(X_test_role, y_test, max_samples=10000)
    Xb_test_rand, _ = balance_subsample(X_test_rand, y_test, max_samples=10000)
    Xb_test_s, _ = balance_subsample(X_test_s, y_test, max_samples=10000)
    Xb_test_cscg, yb_test_cscg = balance_subsample(X_test_cscg_padded, y_test_cscg, max_samples=10000)

    # Re-train CSCG classifier if dim changed
    if K_max_all > K_max_old:
        Xb_cscg, yb_cscg = balance_subsample(X_train_cscg_padded, y_train_cscg)
        clf_cscg = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xb_cscg, yb_cscg)

    # ── Evaluate ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Step 4: Zero-shot transfer results")
    print("=" * 60)

    results = {}
    for name, clf, X_test, y_test in [
        ("Role-RFF h_t (ours)", clf_role, Xb_test_role, yb_test),
        ("Random-RFF h_t", clf_rand, Xb_test_rand, yb_test),
        ("s_t (role trace)", clf_s, Xb_test_s, yb_test),
        ("CSCG b_t (padded)", clf_cscg, Xb_test_cscg, yb_test_cscg),
    ]:
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        results[name] = {"accuracy": float(acc), "auc": float(auc)}
        print(f"  {name:<25s}  acc={acc:.4f}  AUC={auc:.4f}")

    # Chance baseline
    chance_acc = max(yb_test.mean(), 1 - yb_test.mean())
    print(f"  {'Chance baseline':<25s}  acc={chance_acc:.4f}")

    # ── Key comparison ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("Diagnostic")
    print("=" * 60)
    role_auc = results["Role-RFF h_t (ours)"]["auc"]
    rand_auc = results["Random-RFF h_t"]["auc"]
    cscg_auc = results["CSCG b_t (padded)"]["auc"]
    print(f"  Role-RFF AUC:      {role_auc:.4f}")
    print(f"  Random-RFF AUC:    {rand_auc:.4f}")
    print(f"  CSCG b_t (padded): {cscg_auc:.4f}")
    if role_auc > rand_auc + 0.02 and role_auc > cscg_auc + 0.02:
        print(f"  [OK] Role-RFF AUC {role_auc:.3f} > Random {rand_auc:.3f} AND > CSCG padded {cscg_auc:.3f}")
        print(f"  -> UTR fixed-D encoding with structural role provides genuine zero-shot advantage.")
    elif role_auc > cscg_auc + 0.02:
        print(f"  [OK] Role-RFF ({role_auc:.3f}) > CSCG padded ({cscg_auc:.3f})")
        print(f"  -> Padding cannot rescue CSCG: clones lack semantic alignment across envs.")
    elif cscg_auc > role_auc - 0.02:
        print(f"  [WARN] CSCG padded ({cscg_auc:.3f}) ~= Role-RFF ({role_auc:.3f})")
        print(f"  -> Zero-shot transfer may not require structural encoding.")
    else:
        print(f"  [~] No clear separation among methods.")

    # ── Dimension mismatch demonstration ──────────────────────
    K_old = old_data[0][1].K
    print(f"\n  CSCG b_t: old K={K_old}, new K={K_new}")
    print(f"  → Without padding: dimension mismatch (zero-shot IMPOSSIBLE)")
    print(f"  → With padding to K_max={K_max_all}: {K_max_all}-dim vector")
    print(f"  → UTR h_t: always {2*D} dims = {2*D}")

    with open(outdir / "zeroshot_results.json", "w") as f:
        json.dump({
            "results": results,
            "chance_accuracy": float(chance_acc),
            "D": D,
            "K_old": int(K_old),
            "K_new": int(K_new),
            "n_train_samples": len(Xb_role),
            "n_test_samples": len(Xb_test_role),
        }, f, indent=2)

    print(f"\nSaved to {outdir}/")
    print("Done.")


if __name__ == "__main__":
    main()

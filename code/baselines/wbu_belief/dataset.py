"""Trajectory-level dataset and data splitting for WBU-Belief.

Implements trajectory-level train/validation/test splits to prevent
temporal leakage between adjacent time steps within a single trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from utr_core.environment import GridEnv, generate_dataset


@dataclass
class TrajectorySplit:
    """Container for trajectory-level data splits."""
    train: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    val: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]
    test: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_val(self) -> int:
        return len(self.val)

    @property
    def n_test(self) -> int:
        return len(self.test)


def make_trajectory_splits(
    env: GridEnv,
    n_train: int = 35,
    n_val: int = 5,
    n_test: int = 10,
    length: int = 2000,
    seed: int = 7,
) -> TrajectorySplit:
    """Generate trajectory-level train/val/test splits.

    Each split uses independent random seeds so trajectories do not overlap.
    Trajectory boundaries are respected: no splitting within a single
    trajectory to prevent temporal leakage.
    """
    train_data = generate_dataset(env, n_train, length, seed)
    val_data = generate_dataset(env, n_val, length, seed + 10_000)
    test_data = generate_dataset(env, n_test, length, seed + 20_000)
    return TrajectorySplit(train=train_data, val=val_data, test=test_data)


class TransitionDataset(Dataset):
    """PyTorch dataset of (state, obs, action, next_state, next_obs, done) transitions.

    Each trajectory is flattened into individual transitions, but episode
    boundaries are preserved via the ``done`` flag and ``episode_id``.
    """

    def __init__(
        self,
        trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
        n_obs: int,
        n_actions: int,
        n_states: int,
    ):
        self.n_obs = n_obs
        self.n_actions = n_actions
        self.n_states = n_states

        states_list = []
        obs_list = []
        actions_list = []
        next_states_list = []
        next_obs_list = []
        done_list = []
        episode_ids = []

        for ep_id, (obs, actions, states) in enumerate(trajectories):
            T = len(obs)
            for t in range(T - 1):
                states_list.append(states[t])
                obs_list.append(obs[t])
                actions_list.append(actions[t])
                next_states_list.append(states[t + 1])
                next_obs_list.append(obs[t + 1])
                done_list.append(0)
                episode_ids.append(ep_id)
            # Mark last transition of episode as done
            if states_list:
                done_list[-1] = 1

        self.states = np.array(states_list, dtype=np.int64)
        self.obs = np.array(obs_list, dtype=np.int64)
        self.actions = np.array(actions_list, dtype=np.int64)
        self.next_states = np.array(next_states_list, dtype=np.int64)
        self.next_obs = np.array(next_obs_list, dtype=np.int64)
        self.done = np.array(done_list, dtype=np.int64)
        self.episode_ids = np.array(episode_ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "state": torch.LongTensor([self.states[idx]]),
            "obs": torch.LongTensor([self.obs[idx]]),
            "action": torch.LongTensor([self.actions[idx]]),
            "next_state": torch.LongTensor([self.next_states[idx]]),
            "next_obs": torch.LongTensor([self.next_obs[idx]]),
            "done": torch.LongTensor([self.done[idx]]),
        }

    def get_episode_starts(self) -> np.ndarray:
        """Return indices where each episode starts (first transition)."""
        starts = [0]
        for i in range(1, len(self.episode_ids)):
            if self.episode_ids[i] != self.episode_ids[i - 1]:
                starts.append(i)
        return np.array(starts)


def trajectories_to_transitions(
    trajectories: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, np.ndarray]:
    """Convert trajectory list to flat transition arrays (NumPy)."""
    states, obs, actions, next_states, next_obs, dones, ep_ids = \
        [], [], [], [], [], [], []
    for ep_id, (o, a, s) in enumerate(trajectories):
        T = len(o)
        for t in range(T - 1):
            states.append(s[t])
            obs.append(o[t])
            actions.append(a[t])
            next_states.append(s[t + 1])
            next_obs.append(o[t + 1])
            dones.append(1 if t == T - 2 else 0)
            ep_ids.append(ep_id)
    return {
        "states": np.array(states, dtype=np.int64),
        "obs": np.array(obs, dtype=np.int64),
        "actions": np.array(actions, dtype=np.int64),
        "next_states": np.array(next_states, dtype=np.int64),
        "next_obs": np.array(next_obs, dtype=np.int64),
        "dones": np.array(dones, dtype=np.int64),
        "episode_ids": np.array(ep_ids, dtype=np.int64),
    }

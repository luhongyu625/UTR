"""Environments for UTR experiments.

Provides maze constructors beyond those in :mod:`utr_core.environment`,
including the large 20×20 scaling maze used for scalability validation.
"""

from environments.large_maze import (
    make_large_aliased_maze,
    make_medium_aliased_maze,
    make_large_open_maze,
)

__all__ = [
    "make_large_aliased_maze",
    "make_medium_aliased_maze",
    "make_large_open_maze",
]

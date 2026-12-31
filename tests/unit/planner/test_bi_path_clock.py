#!/usr/bin/env python3
"""The clock of a Bi-IGHA* path rises from start to goal, across the point where the two trees meet.

The goal tree counts time backward from the goal. The export must shift that half so it goes on where the start half
ends. In this 2-D problem the cost of an edge is its length and the clock is g, so the clock must advance by the
distance between two rows. Only where the trees meet it stands still: that point is exported once by each tree.

Run:  python -m pytest tests/unit/planner/test_bi_path_clock.py -v
"""
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # test_tree_warmstart
sys.path.insert(0, str(HERE.parent))  # generic_problems
sys.path.insert(0, str(HERE.parent.parent.parent))  # repo root

import generic_problems as gp  # noqa: E402
from ighastar.scripts.common_utils import create_planner, save_search_tree  # noqa: E402
from test_tree_warmstart import simple  # noqa: E402,F401  (the simple 2-D map fixture)


def test_clock_rises_over_both_halves():
    cbs = gp.callbacks(goal_test=gp.goal_test_never)  # only a near-meet can end the search
    configs = gp.make_configs("generic_torch", cbs, goal_sampling_config={"space_type": "R_N", "angular_dims": []})
    planner = create_planner(configs, bidirectional=True)
    assert gp.run_search(planner, configs, goal=gp.GOAL)
    path = planner.get_best_path().flip(0)  # start first; x, y, clock, g with a minus on the goal half
    clock, g = path[:, -2], path[:, -1]
    assert (g > 0).any() and (g < 0).any(), "the path must have both halves, or this cannot tell"
    meet = int((g < 0).nonzero()[0])
    torch.testing.assert_close(clock[meet], clock[meet - 1], atol=1e-4, rtol=0.0)
    moved = path[:, :2].diff(dim=0).norm(dim=1)
    moved[meet - 1] = 0.0
    torch.testing.assert_close(clock.diff(), moved, atol=1e-4, rtol=0.0)


def _check_vertex_path(planner):
    path = planner.get_best_path().flip(0).numpy()
    clock, g = path[:, -2], path[:, -1]
    meet = int(np.argmax(g < 0))
    assert meet > 1 and (g[meet:-1] < 0).all(), "the path must have both halves, or this cannot tell"
    assert (np.diff(clock) >= 0).all()
    np.testing.assert_allclose(clock[-1], g[meet - 1] - g[meet], rtol=1e-5)


def test_simple_exports_vertices_with_a_rising_clock(simple, tmp_path):  # noqa: F811
    """simple has its own export, one row per vertex. The clock must also rise after a warm start from trees that were
    saved without clocks."""
    goal = [475.0, 463.0]
    ok, cold = simple(goal, 2400, True)
    assert ok
    _check_vertex_path(cold)

    trees, files = cold.get_search_tree(), []
    for half in ("forward", "backward"):
        saved, bare = tmp_path / f"{half}_saved.npz", tmp_path / f"{half}.npz"
        save_search_tree(trees[half], str(saved))
        np.savez(bare, **{k: v for k, v in np.load(saved).items() if k not in ("time", "intermediate_times", "has_times")})
        files.append(bare)
    ok, warm = simple(goal, 1, True, *files)
    assert ok
    _check_vertex_path(warm)

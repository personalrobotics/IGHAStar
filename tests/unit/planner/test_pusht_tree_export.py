#!/usr/bin/env python3
"""PushT search-tree export and goal test.

1. PUSHT_SKIP_EDGES leaves the edge buffers empty. The exported edge length must then be 0, so the
   edges, edge_controls and intermediate_times getters return empty tensors instead of reading past
   empty storage; everything else in the tree matches a full export.
2. The goal test is pose-only unless goal_at_rest is set. Tight velocity tolerances change nothing
   without it; with it, the solution ends with the block at rest.
"""
import os
import pathlib
import sys

import pytest
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO))

from ighastar.scripts.common_utils import create_planner  # noqa: E402

CONFIG = REPO / "examples" / "standalone" / "Configs" / "pusht.yml"
START = torch.tensor([131.0, 258.0, 345.82956, 281.74796, 6.1006074, 0, 0, 0, 0, 0])
GOAL = torch.zeros(10)
GOAL[2:5] = torch.tensor([256.0, 256.0, torch.pi / 4])


def _available():
    root = os.environ.get("PUSHT_CHIPMUNK_DIR") or str(REPO.parent / "pusht_ext" / "Chipmunk2D")
    return (pathlib.Path(root) / "include" / "chipmunk" / "chipmunk.h").is_file()


pytestmark = pytest.mark.skipif(not _available(), reason="Chipmunk2D is not on this machine")


def _search(**info_overrides):
    cfg = yaml.safe_load(CONFIG.read_text())
    info = cfg["experiment_info_default"]
    info.update(max_expansions=8000, hysteresis=40, save_search_tree=True, **info_overrides)
    planner = create_planner(cfg, bidirectional=False)
    ok = planner.search(START.clone(), GOAL.clone(), torch.zeros(1), info["max_expansions"], info["hysteresis"], False)
    return planner, ok


def _export(planner, skip):
    old = os.environ.pop("PUSHT_SKIP_EDGES", None)
    try:
        if skip:
            os.environ["PUSHT_SKIP_EDGES"] = "1"
        return planner.get_search_tree()
    finally:
        os.environ.pop("PUSHT_SKIP_EDGES", None)
        if old is not None:
            os.environ["PUSHT_SKIP_EDGES"] = old


def test_skip_edges_exports_zero_length_edges():
    planner, ok = _search()
    assert ok
    full, lean = _export(planner, skip=False), _export(planner, skip=True)
    n = full.num_nodes
    assert n > 0 and lean.num_nodes == n
    assert full.timesteps > 0 and full.edges.shape == (n, full.timesteps, full.state_dim)
    assert lean.timesteps == 0
    assert tuple(lean.edges.shape) == (n, 0, lean.state_dim)
    assert tuple(lean.edge_controls.shape) == (n, 0, lean.control_dim)
    assert tuple(lean.intermediate_times.shape) == (n, 0)
    assert not lean.has_edge.any() and not lean.has_times.any()
    for name in ("poses", "parents", "g", "f", "time", "hash", "status"):
        assert torch.equal(getattr(full, name), getattr(lean, name)), name


def test_goal_is_pose_only_unless_goal_at_rest():
    tight = [1.0, 1.0, 20.0, 20.0, 0.349, 1e9, 1e9, 5.0, 5.0, 0.05]  # block velocity tolerances 7..9
    base, ok_base = _search()
    same, ok_same = _search(epsilon=tight)  # goal_at_rest off: velocity tolerances are not used
    assert ok_base and ok_same
    assert torch.equal(base.get_best_path_with_controls()[0], same.get_best_path_with_controls()[0])
    rest, ok_rest = _search(epsilon=tight, goal_at_rest=True)
    assert ok_rest

    # PushT paths are goal-first (each edge is exported reversed and the path is walked from the goal to
    # the root), so row 0 is the terminal state; the last row is next to START, where the block is at rest.
    def at_rest(row):
        return abs(row[7]) < 5.0 and abs(row[8]) < 5.0 and abs(row[9]) < 0.05

    base_goal_row = base.get_best_path_with_controls()[0][0]
    rest_goal_row = rest.get_best_path_with_controls()[0][0]
    assert abs(base_goal_row[2] - GOAL[2]) < 20 and abs(rest_goal_row[2] - GOAL[2]) < 20  # row 0 is the goal end
    assert not at_rest(base_goal_row)  # pose-only: this search ends with the block still moving
    assert at_rest(rest_goal_row)  # goal_at_rest: it ends with the block at rest

#!/usr/bin/env python3
"""solution_cost: g records a solution's cost as its g, for a goal region that is the goal itself.

The default, f, records g + h (test_adaptive.py: test_best_cost_counts_the_last_leg). These tests run the
`generic` environment on its small 2-D problem, whose goal vertex lies off the goal, so h > 0 there and the two
costs differ:
- with g, the best cost is the best path's g;
- a value other than f or g, Adaptive IGHA* and BiIGHAStar are rejected with g.

Run:  python -m pytest tests/unit/planner/test_solution_cost.py -v
"""
import math
import pathlib
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # generic_problems
sys.path.insert(0, str(HERE.parent.parent.parent))  # repo root

import generic_problems as gp  # noqa: E402
from ighastar.scripts.common_utils import create_planner  # noqa: E402


def test_g_records_the_path_cost():
    configs = gp.make_configs("generic", gp.callbacks(), solution_cost="g")
    planner = create_planner(configs)
    assert gp.run_search(planner, configs)
    profile = planner.get_profiler_info()
    path = planner.get_best_path()
    g = float(path[0, -1])
    h = float(gp.heuristic(path[:1, :2])[0])
    assert h > 0, "the goal vertex must be off the goal itself, or this cannot tell"
    torch.testing.assert_close(float(profile[9][-1]), g, rtol=1e-5, atol=0.0)


def test_an_unknown_cost_is_rejected():
    configs = gp.make_configs("generic", gp.callbacks(), solution_cost="h")
    with pytest.raises(ValueError, match="solution_cost"):
        create_planner(configs)


def test_adaptive_takes_only_f():
    cbs = gp.callbacks(adaptive_heuristic=gp.heuristic)
    configs = gp.make_configs("generic", cbs, adaptive={"rho": math.inf}, solution_cost="g")
    with pytest.raises(ValueError, match="solution_cost"):
        create_planner(configs)


def test_bidirectional_takes_only_f():
    configs = gp.make_configs("generic", gp.callbacks(), solution_cost="g")
    with pytest.raises(ValueError, match="solution_cost"):
        create_planner(configs, bidirectional=True)

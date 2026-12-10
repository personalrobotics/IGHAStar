#!/usr/bin/env python3
"""Adaptive IGHA* (Adaptive_IGHAStar.tex): config section adaptive: {rho}.

The search pops AdaQ_v by f_ada = g + h_ada, the environment's adaptive heuristic, and bounds with the
admissible f. These tests run the `generic` environment on its small 2-D problem, with h_ada given as
the adaptive_heuristic_fn callback:
- h_ada = h recovers IGHA*: the same expansions, cost curve and path, for any rho.
- an inadmissible h_ada = 3 h still ends with IGHA*'s best cost, and leaves no popped vertex with f
  below it unexpanded (Conditional Optimal Termination).
- best_f preemptive expansion does not change an Adaptive search.
- with an inconsistent h, vertices outside the window go back to Q_v, and the best cost is kept.
- rho_first inf then rho 1 finds rho inf's first solution and still ends with IGHA*'s best cost.
- rho < 1, an environment without h_ada, and BiIGHAStar are rejected.

Run:  python -m pytest tests/unit/planner/test_adaptive.py -v
"""
import math
import pathlib
import sys

import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # generic_problems
sys.path.insert(0, str(HERE.parent.parent.parent))  # repo root

import generic_problems as gp  # noqa: E402
from ighastar.scripts.common_utils import create_planner  # noqa: E402
from test_resolution_switch import SearchWatcher  # noqa: E402


def scaled_heuristic(scale):
    return lambda states: scale * gp.heuristic(states)


def inconsistent_heuristic(states):
    """Admissible (at most the straight-line distance, a lower bound on the path length) but not consistent: the
    distance times a factor in [0.5, 1] that changes with position."""
    return gp.heuristic(states) * (0.5 + 0.5 * torch.sin(17.0 * states[:, 0] + 31.0 * states[:, 1]).abs())


def run(hysteresis, adaptive=None, watcher=None, h_ada=None, heuristic=None, **info):
    if watcher is not None and heuristic is not None:
        watcher.base["heuristic_fn"] = heuristic  # the watcher records h through its base callbacks
    callbacks = dict(watcher.callbacks if watcher else gp.callbacks())
    if heuristic is not None and watcher is None:
        callbacks["heuristic_fn"] = heuristic
    if h_ada is not None:
        callbacks["adaptive_heuristic_fn"] = h_ada
    extra = {"adaptive": adaptive} if adaptive is not None else {}
    extra.update(info)
    configs = gp.make_configs("generic", callbacks, hysteresis=hysteresis, **extra)
    planner = create_planner(configs)
    assert gp.run_search(planner, configs)
    profile = planner.get_profiler_info()
    assert profile[7] < configs["experiment_info_default"]["max_expansions"], "the search must terminate"
    return planner, profile


@pytest.mark.parametrize("hysteresis", [0, 3, 1000])
@pytest.mark.parametrize("rho", [1.0, 1.5, math.inf])
def test_admissible_h_ada_recovers_igha(hysteresis, rho):
    """h_ada = h: AdaQ_v's top is always Q_v's lowest f, so every pop, level switch and cost is IGHA*'s."""
    base, base_profile = run(hysteresis)
    ada, ada_profile = run(hysteresis, {"rho": rho}, h_ada=gp.heuristic)
    assert ada_profile[7] == base_profile[7]  # expansions
    assert list(ada_profile[8]) == list(base_profile[8])  # expansions at each level switch
    assert list(ada_profile[9]) == list(base_profile[9])  # best cost after each expansion
    torch.testing.assert_close(ada.get_best_path(), base.get_best_path(), rtol=0, atol=0)
    assert ada.get_adaptive_back_transfers() == 0  # a consistent h: fmin never drops below a transferred vertex


@pytest.mark.parametrize("hysteresis", [0, 3, 1000])
@pytest.mark.parametrize("rho", [1.5, 3.0, math.inf])
def test_inadmissible_order_keeps_the_best_cost(hysteresis, rho):
    """h_ada = 3 h: another expansion order, the same best cost at termination, nothing below it left.

    The tolerance check drops a successor whose hash is already queued or expanded, whatever its g. That
    removes vertices with f < Omega (against invariant I3), and an order that is not by f meets the worse
    duplicate first more often: at the default tolerance 0.1 this problem ends at 11.5, not 11.0. A tight
    tolerance keeps I3 here.
    """
    tight = {"tolerance": [1e-4, 1e-4]}
    base, _ = run(hysteresis, **tight)
    watcher = SearchWatcher()
    ada, _ = run(hysteresis, {"rho": rho}, watcher, scaled_heuristic(3.0), **tight)
    best_cost = float(ada.get_best_path()[0, -1])
    torch.testing.assert_close(best_cost, float(base.get_best_path()[0, -1]), rtol=1e-5, atol=0.0)
    left = [k for k, reached in watcher.popped
            if not reached and k not in watcher.expanded and watcher.f(k) < best_cost * (1 - 1e-6)]
    assert not left, f"{len(left)} popped vertices with f < best cost {best_cost} were never expanded"


@pytest.mark.parametrize("hysteresis", [0, 1000])
def test_rho_first_then_rho(hysteresis):
    """rho_first inf, then rho 1: the first solution is rho inf's, and termination keeps IGHA*'s best cost."""
    tight = {"tolerance": [1e-4, 1e-4]}
    h_ada = scaled_heuristic(3.0)
    base, _ = run(hysteresis, **tight)
    _, inf_profile = run(hysteresis, {"rho": math.inf}, None, h_ada, **tight)
    _, rho_profile = run(hysteresis, {"rho": 1.0}, None, h_ada, **tight)
    watcher = SearchWatcher()
    ada, profile = run(hysteresis, {"rho_first": math.inf, "rho": 1.0}, watcher, h_ada, **tight)
    first = lambda prof: next(i for i, c in enumerate(prof[9]) if c < 1e4)
    assert first(profile) == first(inf_profile)
    assert first(profile) != first(rho_profile), "rho 1 alone must find its first solution elsewhere, or this cannot tell"
    best_cost = float(ada.get_best_path()[0, -1])
    torch.testing.assert_close(best_cost, float(base.get_best_path()[0, -1]), rtol=1e-5, atol=0.0)
    left = [k for k, reached in watcher.popped
            if not reached and k not in watcher.expanded and watcher.f(k) < best_cost * (1 - 1e-6)]
    assert not left, f"{len(left)} popped vertices with f < best cost {best_cost} were never expanded"


def test_best_f_preemption_keeps_the_search():
    """Preemptive expansion only caches successors: with the best_f stash (ordered by f_ada here), the search is
    the same as without it."""
    h_ada = scaled_heuristic(3.0)
    _, plain = run(1000, {"rho": math.inf}, None, h_ada)
    pre = {"enabled": True, "min_preemptive": 4, "max_preemptive": 8, "policy": "best_f"}
    planner, cached = run(1000, {"rho": math.inf}, None, h_ada, preemptive_expansion=pre)
    assert planner.get_preemptive_hits() > 0, "the cache must be used, or this cannot tell"
    assert [list(plain[i]) for i in (8, 9)] == [list(cached[i]) for i in (8, 9)] and plain[7] == cached[7]


@pytest.mark.parametrize("hysteresis", [0, 1000])
def test_inconsistent_h_moves_vertices_back(hysteresis):
    """An inconsistent h lets fmin drop after a vertex entered AdaQ_v: bubbleActive returns such a vertex to Q_v
    when it reaches the top. The search still ends with IGHA*'s best cost (same h) and leaves no popped vertex
    below it unexpanded."""
    tight = {"tolerance": [1e-4, 1e-4]}
    base, _ = run(hysteresis, heuristic=inconsistent_heuristic, **tight)
    watcher = SearchWatcher()
    ada, _ = run(hysteresis, {"rho": 1.5}, watcher, scaled_heuristic(3.0), inconsistent_heuristic, **tight)
    assert ada.get_adaptive_back_transfers() > 0, "the window check must fire, or this cannot tell"
    best_cost = float(ada.get_best_path()[0, -1])
    torch.testing.assert_close(best_cost, float(base.get_best_path()[0, -1]), rtol=1e-5, atol=0.0)
    left = [k for k, reached in watcher.popped
            if not reached and k not in watcher.expanded and watcher.f(k) < best_cost * (1 - 1e-6)]
    assert not left, f"{len(left)} popped vertices with f < best cost {best_cost} were never expanded"


def test_rho_below_one_is_rejected():
    cbs = gp.callbacks(adaptive_heuristic=scaled_heuristic(2.0))
    configs = gp.make_configs("generic", cbs, adaptive={"rho": 0.5})
    with pytest.raises(ValueError, match="rho"):
        create_planner(configs)


def test_environment_without_h_ada_is_rejected():
    configs = gp.make_configs("generic", gp.callbacks(), adaptive={"rho": 2.0})
    with pytest.raises(ValueError, match="no adaptive heuristic"):
        create_planner(configs)


def test_bidirectional_is_rejected():
    cbs = gp.callbacks(adaptive_heuristic=scaled_heuristic(2.0))
    configs = gp.make_configs("generic", cbs, adaptive={"rho": 2.0})
    with pytest.raises(ValueError, match="BiIGHAStar"):
        create_planner(configs, bidirectional=True)

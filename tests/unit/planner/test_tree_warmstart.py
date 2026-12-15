#!/usr/bin/env python3
"""search(..., warmstart=path): a saved tree (common_utils.save_search_tree) bootstraps the search (#69).

1. The saved tree is loaded: its expanded vertices are expanded in the new tree, its other vertices are in it too.
2. The same goal continues the search: a tree that had not reached the goal reaches it with more expansions.
3. A new goal at a vertex the saved search expanded is found at that vertex's cost: an expanded vertex in the goal
   region is goal-tested, not left closed.
4. The Push-T farms' files (one held control per edge, no edge states) load too.
5. A tree grown from another start is refused.
6. Bi-IGHA* takes the same warmstart for its forward search, and warmstart_backward (a tree rooted at the goal)
   for its backward search; its post-search pass goal-tests vertices generated but not popped, as IGHA*'s does.
"""
import math
import pathlib
import sys

import numpy as np
import pytest
import torch

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from ighastar.scripts.common_utils import create_planner, save_search_tree  # noqa: E402
from test_pusht_multi_force_cap import _cfg, _start_goal  # noqa: E402

WORLD = torch.zeros(1)
EXPANDED, SOLUTION = 0, 1


def _search(budget, warmstart=None, start=None, goal=None):
    s, g = _start_goal(1)
    s = s if start is None else start
    g = g if goal is None else goal
    planner = create_planner(_cfg(expansions=budget), bidirectional=False)
    ok = planner.search(s.clone(), g.clone(), WORLD, budget, 40, False,
                        warmstart=None if warmstart is None else str(warmstart))
    return bool(ok), planner.get_search_tree()


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    ok, tree = _search(300)
    assert not ok, "the saved search must stop short of the goal, or continuing it shows nothing"
    path = tmp_path_factory.mktemp("warm") / "tree300.npz"
    save_search_tree(tree, str(path))
    return path, tree


def _expanded(tree):
    st = tree.status.numpy()
    return int(((st == EXPANDED) | (st == SOLUTION)).sum())


def test_the_saved_tree_is_loaded(saved):
    path, tree = saved
    _, warm = _search(1, path)
    assert warm.num_nodes >= tree.num_nodes
    assert _expanded(warm) in (_expanded(tree), _expanded(tree) + 1)  # at most the one new expansion


def test_the_same_goal_continues(saved):
    path, _ = saved
    ok, warm = _search(300, path)
    assert ok and float(warm.best_cost) < 1e4


def test_a_new_goal_at_an_expanded_vertex(saved):
    path, tree = saved
    p, g, st = tree.poses.numpy(), tree.g.numpy(), tree.status.numpy()
    eps = np.array(_cfg()["experiment_info_default"]["epsilon"], np.float64)[2:5]
    d = np.abs(p[:, None, 2:5] - p[None, :, 2:5])
    d[..., 2] = np.abs((d[..., 2] + math.pi) % (2 * math.pi) - math.pi)
    region = (d < eps).all(-1)  # region[x, v]: v is in the goal region of a goal at x's T pose
    pick = [x for x in np.flatnonzero((st == EXPANDED) & (tree.parents.numpy() >= 0))
            if g[x] <= g[region[x]].min()]  # x is the cheapest vertex of its own region
    assert pick, "the saved tree has no expanded vertex that is the cheapest in its goal region"
    x = int(pick[-1])
    start, _ = _start_goal(1)
    goal = start.clone()
    goal[2:5] = torch.from_numpy(p[x, 2:5])
    ok, warm = _search(1, path, goal=goal)
    assert ok and float(warm.best_cost) == pytest.approx(float(g[x]), abs=1e-5)


def test_a_farm_file_loads(saved, tmp_path):
    path, _ = saved
    z = dict(np.load(path))
    farm = tmp_path / "farm.npz"
    np.savez(farm, poses=z["poses"], parents=z["parents"], g=z["g"], status=z["status"], has_edge=z["has_edge"],
             edge_controls=z["edge_controls"][:, 0, :])
    ok, warm = _search(300, farm)
    assert ok and warm.num_nodes > len(z["g"])


def test_a_tree_from_another_start_is_refused(saved):
    path, _ = saved
    start, _ = _start_goal(1)
    other = start.clone()
    other[0] += 30.0
    with pytest.raises(ValueError, match="root is not this search's start"):
        _search(10, path, start=other)


@pytest.fixture(scope="module")
def simple():
    """The simple 2-D map, and a search on it: (goal, budget, bidirectional, warmstart, warmstart_backward) ->
    (solved, planner)."""
    import copy

    import yaml

    standalone = REPO / "examples" / "standalone"
    sys.path.insert(0, str(standalone))
    from utils import get_map, resolve_map_dir

    cfg0 = yaml.safe_load(open(standalone / "Configs" / "simple_example.yml"))
    node = cfg0["experiment_info_default"]["node_info"]
    bitmap = get_map(cfg0["map"]["name"], resolve_map_dir(cfg0["map"]["dir"]), cfg0["map"]["size"], node)
    start = torch.tensor([41.0, 141.0])

    def search(goal_, budget, bidirectional, warmstart=None, warmstart_backward=None):
        cfg = copy.deepcopy(cfg0)
        cfg["experiment_info_default"].update(max_expansions=budget, hysteresis=1)
        planner = create_planner(cfg, bidirectional=bidirectional)
        kw = dict(warmstart=None if warmstart is None else str(warmstart))
        if bidirectional:
            kw["warmstart_backward"] = None if warmstart_backward is None else str(warmstart_backward)
        ok = planner.search(start.clone(), torch.tensor(goal_), bitmap, budget, 1, False, **kw)
        return bool(ok), planner

    return search


def test_bi_ighastar_warmstarts_its_forward_search(simple, tmp_path):
    """Bi-IGHA*: a forward tree grown toward a goal 45 px away lets the search reach the real goal within 16
    expansions; a cold search does not (it needs thousands). The backward search meets the loaded vertices only if they
    are in the forward LCR table."""
    search, goal, near = simple, [475.0, 463.0], [430.0, 463.0]
    ok, uni = search(near, 4000, False)
    assert ok
    path = tmp_path / "near.npz"
    save_search_tree(uni.get_search_tree(), str(path))
    assert not search(goal, 16, True)[0], "a cold search must not reach the goal this fast, or this cannot tell"
    assert search(goal, 16, True, str(path))[0]


def test_bi_ighastar_post_search_pass(simple, tmp_path):
    """Bi-IGHA* goal-tests the vertices it generated but did not pop, as IGHA* does: from a forward tree that reaches
    the goal, one expansion is enough (the goal vertex is queued, not popped, when the budget runs out)."""
    goal = [300.0, 60.0]
    ok, uni = simple(goal, 3000, False)
    assert ok
    path = tmp_path / "tree.npz"
    save_search_tree(uni.get_search_tree(), str(path))
    assert simple(goal, 1, True, path)[0]


def test_bi_ighastar_warmstarts_its_backward_search(simple, tmp_path):
    """Bi-IGHA* loads a backward tree (rooted at the goal) too. Both trees of a search that solved: one expansion finds
    the same best cost, through a meet between the two loaded trees; either tree alone is not enough. The backward
    edges come back as saved (they are stored reversed in a backward node)."""
    goal = [475.0, 463.0]
    ok, cold = simple(goal, 2400, True)
    assert ok
    trees = cold.get_search_tree()
    fwd, bwd = tmp_path / "forward.npz", tmp_path / "backward.npz"
    save_search_tree(trees["forward"], str(fwd))
    save_search_tree(trees["backward"], str(bwd))
    ok, warm = simple(goal, 1, True, fwd, bwd)
    assert ok
    assert warm.get_profiler_info()[9][-1] == pytest.approx(cold.get_profiler_info()[9][-1], rel=1e-6)
    assert not simple(goal, 8, True, fwd)[0] and not simple(goal, 8, True, None, bwd)[0]
    saved, again = trees["backward"], warm.get_search_tree()["backward"]
    edge = saved.has_edge.numpy().astype(bool) & (saved.parents.numpy() >= 0)
    row = {tuple(p): i for i, p in enumerate(again.poses.numpy().round(4))}
    pairs = [(i, row[tuple(p)]) for i, p in enumerate(saved.poses.numpy().round(4)) if edge[i] and tuple(p) in row]
    assert len(pairs) > 10
    a, b = zip(*pairs)
    np.testing.assert_allclose(again.edges.numpy()[list(b)], saved.edges.numpy()[list(a)], atol=1e-5)


def test_a_backward_tree_from_another_goal_is_refused(simple, tmp_path):
    ok, cold = simple([475.0, 463.0], 200, True)
    path = tmp_path / "backward.npz"
    save_search_tree(cold.get_search_tree()["backward"], str(path))
    with pytest.raises(ValueError, match="no root is this search's start"):
        simple([400.0, 463.0], 10, True, None, path)

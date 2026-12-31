#!/usr/bin/env python3
"""search(..., warmstart=path): a saved tree (common_utils.save_search_tree) bootstraps the search (#69).

1. The saved tree is loaded: its expanded vertices are expanded in the new tree, its other vertices are in it too.
2. The same goal continues the search: a tree that had not reached the goal reaches it with more expansions.
3. A new goal at a vertex the saved search expanded is found at that vertex's cost: an expanded vertex in the goal
   region is goal-tested, not left closed.
4. The Push-T farms' files (one held control per edge, no edge states) load too.
5. A tree grown from another start is refused, and so is a file without `time`.
6. Bi-IGHA* takes the same warmstart for its forward search, and warmstart_backward (a tree rooted at the goal)
   for its backward search; its post-search pass goal-tests vertices queued but not popped, as IGHA*'s does.
7. A Solution vertex (goal-tested, not expanded) stays open; a farm file returns the whole path (edges replayed);
   the clearing objective's f is restored with the Ts each vertex remembers clearing.
8. A file that cannot rebuild a path's edges (PUSHT_SKIP_EDGES) makes the path getters raise, except where paths
   come from vertex endpoints (simple); of several saved vertices with one hash, a goal vertex, then the cheapest,
   enters the search.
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
    np.savez(farm, poses=z["poses"], parents=z["parents"], g=z["g"], time=z["time"], status=z["status"],
             has_edge=z["has_edge"],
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

    def search(goal_, budget, bidirectional, warmstart=None, warmstart_backward=None, **info):
        cfg = copy.deepcopy(cfg0)
        cfg["experiment_info_default"].update(max_expansions=budget, hysteresis=1, **info)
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
    ok, bi = simple(goal, 1, True, path)
    assert ok
    assert bi.get_profiler_info()[9][-1] == pytest.approx(bi.get_best_cost())  # the curve ends at the found cost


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
    back = warm.get_search_tree()["backward"].hash.numpy()
    assert len(np.unique(back)) == len(back), "a loaded goal sample was queued again"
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


def test_a_tree_without_time_is_refused(saved, tmp_path):
    path, _ = saved
    bare = tmp_path / "no_time.npz"
    np.savez(bare, **{k: v for k, v in np.load(path).items() if k != "time"})
    with pytest.raises(ValueError, match="`time` is missing"):
        _search(300, bare)


def test_a_solution_vertex_stays_open_for_a_new_goal(tmp_path):
    """A Solution vertex was goal-tested, not expanded (the search stops before Succ): loaded toward a new goal, it is
    not closed, so its successors can still be generated."""
    ok, tree = _search(600)
    assert ok
    path = tmp_path / "solved.npz"
    save_search_tree(tree, str(path))
    status_only = tmp_path / "status_only.npz"  # no expand_index, as the farms' files: the status decides
    np.savez(status_only, **{k: v for k, v in np.load(path).items() if k != "expand_index"})
    terminal = tree.poses.numpy()[int(tree.best_index)]
    start, goal = _start_goal(1)
    other = goal.clone()
    other[2:4] += torch.tensor([-60.0, 40.0])
    for f in (path, status_only):
        _, warm = _search(1, f, goal=other)
        at = np.flatnonzero((warm.poses.numpy() == terminal).all(1))
        assert len(at) == 1 and int(warm.status.numpy()[at[0]]) != EXPANDED, f.name


def test_a_farm_file_returns_the_whole_path(saved, tmp_path):
    """A farm file has no edge states; the returned path replays them (IGHASTAR_REPLAY_EDGE), so it is the path the
    full file gives, start to goal."""
    path, _ = saved
    z = dict(np.load(path))
    farm = tmp_path / "farm.npz"
    np.savez(farm, poses=z["poses"], parents=z["parents"], g=z["g"], time=z["time"], status=z["status"],
             has_edge=z["has_edge"],
             expand_index=z["expand_index"], edge_controls=z["edge_controls"][:, 0, :])
    results = []
    for f in (path, farm):
        s, g = _start_goal(1)
        planner = create_planner(_cfg(expansions=300), bidirectional=False)
        assert planner.search(s.clone(), g.clone(), WORLD, 300, 40, False, warmstart=str(f))
        results.append(planner.get_best_path_with_controls())
    for full, replayed in zip(*results):  # same length; values to float rounding
        assert replayed.shape == full.shape
        np.testing.assert_allclose(replayed.numpy(), full.numpy(), atol=1e-5)


def test_clearing_objective_f_is_restored(tmp_path):
    """The clearing objective's h counts the Ts a vertex remembers clearing, as the search's make_neighbor does: loaded
    toward the same goal, every vertex has the f the search saved. The exit (512-660 px) just fits a T, so Ts cross
    it within an edge; a file without edge states keeps those clears through its saved flags (`cleared`)."""
    import copy

    import yaml

    cfg = yaml.safe_load(open(REPO / "examples" / "standalone" / "Configs" / "pusht_multi_2T1O_clear.yml"))
    cfg["experiment_info_default"].update(max_expansions=3000, hysteresis=40, save_search_tree=True)
    cfg["experiment_info_default"]["node_info"]["exit_x1"] = 660.0
    start = torch.zeros(16)
    start[0:2] = torch.tensor([300.0, 250.0])
    start[2:5] = torch.tensor([440.0, 250.0, 1.57])
    start[5:8] = torch.tensor([200.0, 120.0, 0.0])
    planner = create_planner(copy.deepcopy(cfg), bidirectional=False)
    planner.search(start.clone(), start.clone(), WORLD, 3000, 40, True)
    tree = planner.get_search_tree()
    full = tmp_path / "clear.npz"
    save_search_tree(tree, str(full))
    z = dict(np.load(full))
    assert z["cleared"].shape == (tree.num_nodes, 2)  # one flag per T, however many Ts
    edgeless = tmp_path / "clear_edgeless.npz"
    np.savez(edgeless, **{k: v for k, v in z.items() if k not in ("edges", "intermediate_times", "has_times")})
    for path in (full, edgeless):
        warm = create_planner(copy.deepcopy(cfg), bidirectional=False)
        warm.search(start.clone(), start.clone(), WORLD, 1, 40, True, warmstart=str(path))
        w = warm.get_search_tree()
        again = {tuple(p): f for p, f in zip(w.poses.numpy().tolist(), w.f.numpy())}
        pairs = [(f, again[tuple(p)]) for p, f in zip(tree.poses.numpy().tolist(), tree.f.numpy()) if tuple(p) in again]
        assert len(pairs) > 0.9 * tree.num_nodes
        saved_f, loaded_f = (np.array(x) for x in zip(*pairs))
        np.testing.assert_allclose(loaded_f, saved_f, atol=1e-5, err_msg=path.name)

def test_empty_edge_buffers_are_omitted(saved, tmp_path):
    """An exporter without edge states (PUSHT_SKIP_EDGES) writes zero-length edge, control and time buffers; they
    load as absent."""
    path, _ = saved
    z = dict(np.load(path))
    n = len(z["g"])
    empty = tmp_path / "empty_edges.npz"
    np.savez(empty, **{k: v for k, v in z.items() if k not in ("edges", "edge_controls", "intermediate_times")},
             edges=np.zeros((n, 0, z["poses"].shape[1]), np.float32), edge_controls=np.zeros((n, 0, 2), np.float32),
             intermediate_times=np.zeros((n, 0), np.float32))
    ok, warm = _search(300, empty)
    assert ok and warm.num_nodes > n


def test_bi_backward_goal_check_validates_start_to_vertex(simple, tmp_path):
    """A backward vertex in the start's goal region is accepted when the leg from the start to it is valid (the
    solver's pairs are forward node, backward node), not when the vertex happens to see the goal. A two-vertex
    backward tree (the goal, and a vertex next to the start) is goal-tested by the post-search pass (no expansion,
    so no meet can find it first). The check interpolates (the yaml's 0 points accept any connection); the line from
    the vertex to the goal crosses obstacles, the leg from the start does not."""
    tree = tmp_path / "backward.npz"
    np.savez(tree, poses=np.array([[475.0, 463.0], [50.0, 150.0]], np.float32), parents=np.array([-1, 0]),
             g=np.array([0.0, 10.0], np.float32), status=np.array([EXPANDED, 2], np.int8),
             time_direction=np.array([-1, -1], np.int32), time=np.array([0.0, -10.0], np.float32))
    meet = {"solver": "geometric", "num_interpolation_points": 50, "num_perturbations": 0, "perturbation_scale": 1.0}
    assert simple([475.0, 463.0], 0, True, None, tree, near_meet_config=meet)[0]


def test_a_resaved_warm_start_keeps_held_controls(saved, tmp_path):
    """Warm-started from a farm file (held controls, no edge states), saved again, and warm-started again: the second
    tree still holds the loaded vertices' controls, so the returned path is still whole."""
    path, _ = saved
    z = dict(np.load(path))
    farm = tmp_path / "farm.npz"
    np.savez(farm, poses=z["poses"], parents=z["parents"], g=z["g"], time=z["time"], status=z["status"],
             has_edge=z["has_edge"],
             expand_index=z["expand_index"], edge_controls=z["edge_controls"][:, 0, :])
    s, g = _start_goal(1)
    first = create_planner(_cfg(expansions=300), bidirectional=False)
    assert first.search(s.clone(), g.clone(), WORLD, 300, 40, False, warmstart=str(farm))
    again = tmp_path / "again.npz"
    save_search_tree(first.get_search_tree(), str(again))  # before a path is returned: that replays edges into nodes
    whole, _ = first.get_best_path_with_controls()
    second = create_planner(_cfg(expansions=1), bidirectional=False)
    assert second.search(s.clone(), g.clone(), WORLD, 1, 40, False, warmstart=str(again))
    path2, _ = second.get_best_path_with_controls()
    assert path2.shape == whole.shape


def test_a_generic_rollout_tree_loads():
    """generic learns its rollout length from the callback (the config's timesteps is a hint), so its own saved tree,
    with 4-sample edges, loads into a fresh planner, which adopts that length: a loaded solution returned with no
    expansion is the original path, and saved again it keeps its 4-sample edges."""
    import tempfile

    sys.path.insert(0, str(REPO / "tests" / "unit"))
    import generic_problems as gp

    cfg = gp.make_configs("generic", gp.callbacks(dynamics=gp.dynamics_rollout), max_expansions=2000)
    planner = create_planner(cfg, bidirectional=False)
    assert gp.run_search(planner, cfg, goal=gp.GOAL)
    tree = planner.get_search_tree()
    assert tree.edges.shape[1] == gp.ROLLOUT_T != cfg["experiment_info_default"]["node_info"]["timesteps"]
    with tempfile.TemporaryDirectory() as d:
        path = f"{d}/generic.npz"
        save_search_tree(tree, path)
        fresh = create_planner(cfg, bidirectional=False)
        info = cfg["experiment_info_default"]
        assert fresh.search(gp.START.clone(), gp.GOAL.clone(), torch.zeros(1), 0, info["hysteresis"], True,
                            warmstart=path)
        np.testing.assert_allclose(fresh.get_best_path().numpy(), planner.get_best_path().numpy(), atol=1e-6)
        again = fresh.get_search_tree()
        assert again.num_nodes >= tree.num_nodes and again.edges.shape[1] == gp.ROLLOUT_T


def _solved_file(tmp_path, skip_edges=False):
    """A solved search's tree, saved normally or as PUSHT_SKIP_EDGES saves it (no edge states, no controls)."""
    import os
    s, g = _start_goal(1)
    planner = create_planner(_cfg(expansions=600), bidirectional=False)
    assert planner.search(s.clone(), g.clone(), WORLD, 600, 40, False)
    if skip_edges:
        os.environ["PUSHT_SKIP_EDGES"] = "1"
    try:
        tree = planner.get_search_tree()
    finally:
        os.environ.pop("PUSHT_SKIP_EDGES", None)
    path = tmp_path / ("skip_edges.npz" if skip_edges else "full.npz")
    save_search_tree(tree, str(path))
    return path, tree


def test_a_skip_edges_file_refuses_an_incomplete_path(tmp_path):
    """A PUSHT_SKIP_EDGES file has no edge states and no controls, so its vertices cannot be replayed: a path through
    them is refused with an error instead of coming back without those edges. The full file's path is returned."""
    for skip in (False, True):
        path, _ = _solved_file(tmp_path, skip)
        s, g = _start_goal(1)
        planner = create_planner(_cfg(expansions=1), bidirectional=False)
        assert planner.search(s.clone(), g.clone(), WORLD, 1, 40, False, warmstart=str(path))
        if skip:
            with pytest.raises(RuntimeError, match="PUSHT_SKIP_EDGES"):
                planner.get_best_path()
        else:
            assert planner.get_best_path().shape[0] > 1


def test_a_cheaper_duplicate_goal_vertex_is_kept(tmp_path):
    """Two saved vertices with one hash, both in the goal region: the cheaper one stands for the hash even when the
    other is shallower, so the saved solution's cost survives the load."""
    path, tree = _solved_file(tmp_path)
    z = dict(np.load(path))
    b, n = int(tree.best_index), len(z["g"])
    root = int(np.flatnonzero(z["parents"] < 0)[0])
    extra = {"poses": z["poses"][b], "parents": root, "g": z["g"][b] + 5.0,  # same pose, child of the root, dearer
             "time_direction": 1, "expand_index": -1}
    dup = {}
    for k, v in z.items():
        v = np.asarray(v)
        if v.ndim >= 1 and v.shape[0] == n:
            row = np.asarray(extra[k] if k in extra else np.zeros_like(v[b]), v.dtype)
            dup[k] = np.concatenate([v, row[None]])
        else:
            dup[k] = v
    f = tmp_path / "duplicate_goal.npz"
    np.savez(f, **dup)
    s, g = _start_goal(1)
    planner = create_planner(_cfg(expansions=1), bidirectional=False)
    assert planner.search(s.clone(), g.clone(), WORLD, 1, 40, False, warmstart=str(f))
    assert planner.get_search_tree().best_cost == pytest.approx(float(tree.best_cost), abs=1e-5)


def test_a_simple_warm_start_returns_its_path(simple, tmp_path):
    """The simple environment builds vertices without edge states and exports paths from their endpoints
    (IGHASTAR_PATHS_FROM_NODES): a path through loaded vertices is returned, by IGHA* and Bi-IGHA*, not refused."""
    goal = [300.0, 60.0]
    ok, uni = simple(goal, 3000, False)
    assert ok
    full = uni.get_best_path()
    path = tmp_path / "tree.npz"
    save_search_tree(uni.get_search_tree(), str(path))
    for bi in (False, True):
        ok, warm = simple(goal, 1, bi, path)
        assert ok
        assert warm.get_best_path().shape[0] > 1, "bi" if bi else "uni"
    ok, warm = simple(goal, 1, False, path)
    np.testing.assert_allclose(warm.get_best_path().numpy(), full.numpy())  # the saved solution, end to end


def test_bi_generic_directions_share_one_rollout_length(tmp_path):
    """generic learns its rollout length at its first expansion (the config's timesteps is a hint). Bi-IGHA* exports
    both halves of a path through the forward environment, so a forward tree with no edges (root only) and a backward
    tree with 4-sample edges must make both directions use 4: a path found at load, with no expansion, keeps the
    backward edges whole. A forward and a backward tree with different lengths are refused."""
    sys.path.insert(0, str(REPO / "tests" / "unit"))
    import generic_problems as gp

    cfg = gp.make_configs("generic", gp.callbacks(dynamics=gp.dynamics_rollout), max_expansions=3000)
    info = cfg["experiment_info_default"]
    assert info["node_info"]["timesteps"] != gp.ROLLOUT_T
    # Backward tree from the goal, grown until it covers the start (its goal test never fires).
    grow = gp.make_configs("generic", gp.callbacks(dynamics=gp.dynamics_rollout, goal_test=gp.goal_test_never),
                           max_expansions=3000)
    uni = create_planner(cfg, bidirectional=False)
    backward = type(uni)(grow, False, -1)
    backward.search(gp.GOAL.clone(), gp.START.clone(), torch.zeros(1), 3000, info["hysteresis"], True)
    btree = backward.get_search_tree()
    assert btree.edges.shape[1] == gp.ROLLOUT_T
    back = tmp_path / "backward.npz"
    save_search_tree(btree, str(back))
    # Forward tree with the root only, saved before any expansion: its edge length is the hint.
    root = create_planner(cfg, bidirectional=False)
    root.search(gp.START.clone(), gp.GOAL.clone(), torch.zeros(1), 0, info["hysteresis"], True)
    rtree = root.get_search_tree()
    assert rtree.num_nodes == 1 and rtree.edges.shape[1] == info["node_info"]["timesteps"]
    fwd = tmp_path / "root.npz"
    save_search_tree(rtree, str(fwd))

    bi = create_planner(cfg, bidirectional=True)
    assert bi.search(gp.START.clone(), gp.GOAL.clone(), torch.zeros(1), 0, info["hysteresis"], True,
                     warmstart=str(fwd), warmstart_backward=str(back))
    path = bi.get_best_path().numpy()
    steps = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    # Unit-speed controls: consecutive samples are DT / ROLLOUT_T apart; an edge cut to the hint's 1 sample jumps DT.
    assert len(path) % gp.ROLLOUT_T == 0 and np.allclose(steps, gp.DT / gp.ROLLOUT_T, atol=1e-4), \
        "the backward edges must be exported whole (4 samples each), not cut to the hint's length"

    # A forward tree with other-length edges is refused.
    other = gp.make_configs("generic", gp.callbacks(dynamics=gp.dynamics_rollout), max_expansions=300)
    f = create_planner(other, bidirectional=False)
    assert gp.run_search(f, other, goal=gp.GOAL) is not None
    ftree = f.get_search_tree()
    z = dict(np.load(str(back)))
    short = tmp_path / "backward_short.npz"
    np.savez(short, **{k: (v[:, :2] if k in ("edges", "edge_controls", "intermediate_times") and v.ndim >= 2 else v)
                       for k, v in z.items()})
    full = tmp_path / "forward.npz"
    save_search_tree(ftree, str(full))
    with pytest.raises(ValueError, match="one rollout length"):
        create_planner(cfg, bidirectional=True).search(gp.START.clone(), gp.GOAL.clone(), torch.zeros(1), 0,
                                                        info["hysteresis"], True, warmstart=str(full),
                                                        warmstart_backward=str(short))

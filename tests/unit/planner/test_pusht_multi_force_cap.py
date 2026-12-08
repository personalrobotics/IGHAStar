#!/usr/bin/env python3
"""pusht_multi: each planner's pusher joint uses its own max_agent_force, and the one-T heuristic uses the
labeler's bound only in its own state layout (one pusher, one T).

1. Two planners with the same pusher and T counts share one extension. Building a second planner with another
   max_agent_force must not change the first planner's searches. The tiny cap does change a search, so the
   check can tell.
2. The root's f - g is the heuristic at the start. With one pusher and one T it is pusht_goal::rearrange_bound
   (to the cell centre); with two pushers and one T (the T at index 4) it is the indexed sum over the T.
"""
import copy
import hashlib
import math
import pathlib
import sys

import numpy as np
import pytest
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO))

from ighastar.scripts.common_utils import create_planner  # noqa: E402

CONFIG = REPO / "examples" / "standalone" / "Configs" / "pusht_multi_slot_1T_rearrange.yml"
WORLD = torch.zeros(1)  # no interior walls; rearrange closes the box


def _cfg(force=None, agents=1, expansions=1500):
    with open(CONFIG) as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    info = cfg["experiment_info_default"]
    info.update(max_expansions=expansions, hysteresis=40, save_search_tree=True)
    node = info["node_info"]
    if force is not None:
        node["max_agent_force"] = force
    if agents == 2:  # the two-pusher build: state [14] = 2 pushers' xy, the T's pose, then their velocities
        node["node_type"] = "pusht_multi_2a"
        info["resolution"] = [40.0] * 4 + [40.0, 40.0, 0.5] + [50.0] * 6 + [0.5]
        info["tolerance"] = [1.0] * 4 + [1.0, 1.0, 0.01] + [25.0] * 6 + [0.25]
        info["epsilon"] = [1.0e9] * 4 + [8.0, 8.0, 0.15] + [1.0e9] * 7
        info["LCR"] = [10.0] * 6 + [0.25]
        info["mpc_solve_tolerance"] = [10.0] * 4 + [5.0, 5.0, 0.1]
        info["near_meet_config"]["cost_function_weights"] = [-1.0] * 14
        info["near_meet_config"]["action_noise"] = [10.0] * 4
    return cfg


def _start_goal(agents):
    n = (2 * agents + 3) * 2  # pushers' xy and the T's pose, then their velocities
    start, goal = torch.zeros(n), torch.zeros(n)
    pushers = [(100.0, 400.0), (420.0, 420.0)][:agents]
    for i, (x, y) in enumerate(pushers):
        start[2 * i:2 * i + 2] = torch.tensor([x, y])
        goal[2 * i:2 * i + 2] = torch.tensor([x, y])
    b = 2 * agents
    start[b:b + 3] = torch.tensor([300.0, 250.0, 0.3])
    goal[b:b + 3] = torch.tensor([200.0, 240.0, -0.2])
    return start, goal


def _search(planner, agents=1):
    start, goal = _start_goal(agents)
    ok = planner.search(start, goal, WORLD, 1500, 40, False)
    path, controls = planner.get_best_path_with_controls()
    info = planner.get_profiler_info()
    digest = hashlib.sha256(path.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    return bool(ok), int(info[7]), digest


def test_force_cap_is_per_planner():
    a = create_planner(_cfg(force=150000.0), bidirectional=False)
    before = _search(a)
    weak = create_planner(_cfg(force=1.0), bidirectional=False)  # same extension, another cap
    after = _search(a)
    assert after == before, "building another planner changed this planner's search"
    assert _search(weak) != before, "the cap must matter in this search, or the check cannot tell"


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rearrange_bound(s, g, vmax):  # pusht_goal::rearrange_bound, to_box false, pusher at rest away from the T
    dx, dy, dth = s[2] - g[2], s[3] - g[3], abs(_wrap(s[4] - g[4]))
    cx, cy = s[2] - math.sin(s[4]) * 45.94, s[3] + math.cos(s[4]) * 45.94
    gap = math.hypot(s[0] - cx, s[1] - cy) - 15.0 - 76.6
    return max(gap, 0.0) / vmax + max(math.hypot(dx, dy), 40.0 * dth) / vmax


def _indexed_sum(s, g, vmax, b):
    return (math.hypot(s[b] - g[b], s[b + 1] - g[b + 1]) + 40.0 * abs(_wrap(s[b + 2] - g[b + 2]))) / vmax


@pytest.mark.parametrize("agents", [1, 2])
def test_root_heuristic_matches_layout(agents):
    planner = create_planner(_cfg(agents=agents, expansions=1), bidirectional=False)
    start, goal = _start_goal(agents)
    planner.search(start.clone(), goal.clone(), WORLD, 1, 40, False)
    tree = planner.get_search_tree()
    root = int(np.flatnonzero(tree.parents.numpy() < 0)[0])
    h = float(tree.f[root] - tree.g[root])
    s, g = start.tolist(), goal.tolist()
    want = _rearrange_bound(s, g, 500.0) if agents == 1 else _indexed_sum(s, g, 500.0, 2 * agents)
    assert h == pytest.approx(want, rel=1e-4)

#!/usr/bin/env python3
"""pusht_multi's rearrange heuristics for Adaptive IGHA*, checked on search trees against a NumPy copy.

- h_admissible: the search's h is h_bound: the pushers' approach time (through a chain of Ts) plus the largest
  remaining move over the Ts not at their goal, measured to the goal box, at h_tee_vel for translation and
  max_agent_vel / 40 rad/s for yaw. With one T and h_tee_vel = max_agent_vel it is
  pusht_goal::rearrange_bound(to_box=True).
- f_ada - g is mj_pusht's #26 heuristic: h_ada_weight * the summed legacy + h_ada_approach_weight * approach, computed
  only when the config runs Adaptive IGHA* (f_ada = f otherwise).
- An Adaptive IGHA* search runs on two Ts.
- h_bound and the goal test live in pusht_goal.h (pusht_goal::multi), which the tree labeler also includes; the
  checks run for one, two and three Ts.

Run:  python -m pytest tests/unit/planner/test_pusht_multi_heuristics.py -v
"""
import copy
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

CONFIGS = REPO / "examples" / "standalone" / "Configs"
WORLD = torch.zeros(1)  # no interior walls; rearrange closes the box
DISK_Y, DISK_R, AGENT_R, YAW_PX, MOVING_V, MOVING_W = 45.94, 76.6, 15.0, 40.0, 1.0, 0.01


def _cfg(tees, **node):
    name = "pusht_multi_slot_1T_rearrange.yml" if tees == 1 else "pusht_multi_2T1O_rearrange.yml"
    cfg = copy.deepcopy(yaml.safe_load(open(CONFIGS / name)))
    info = cfg["experiment_info_default"]
    if tees == 3:  # the 2-T config widened by one T: pusher, x y yaw per T, then the same for velocities
        for k in ("resolution", "tolerance", "epsilon"):
            v = info[k]
            info[k] = v[0:2] + v[2:5] * 3 + v[8:10] + v[10:13] * 3
        info["LCR"] = info["LCR"][0:2] + info["LCR"][2:5] * 3
        info["near_meet_config"]["cost_function_weights"] = [-1.0] * 22
        info["node_info"]["num_tees"] = 3
    for i in range(tees):  # at-rest goals, as the swap farms: each T's velocity entries of epsilon
        v = 4 + 3 * tees + 3 * i
        info["epsilon"][v:v + 3] = [5.0, 5.0, 0.05]
    info.update(max_expansions=300, hysteresis=40, save_search_tree=True)
    info["node_info"].update(node)
    return cfg


def _start_goal(tees):
    tee_poses = [(150.0, 160.0, 0.3), (360.0, 350.0, 1.2), (380.0, 120.0, -2.0)][:tees]
    n = (2 + 3 * tees) * 2
    start, goal = torch.zeros(n), torch.zeros(n)
    start[0:2] = torch.tensor([70.0, 440.0])
    goal[0:2] = start[0:2]
    for i, p in enumerate(tee_poses):
        start[2 + 3 * i:5 + 3 * i] = torch.tensor(p)
        goal[2 + 3 * i:5 + 3 * i] = torch.tensor(tee_poses[(i + 1) % tees] if tees > 1 else (300.0, 250.0, -0.4))
    return start, goal


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _layout(p, tees):
    """Per-T pose and velocity columns of rows p (one pusher)."""
    pose = [p[:, 2 + 3 * i:5 + 3 * i] for i in range(tees)]
    vel = [p[:, 4 + 3 * tees + 3 * i:7 + 3 * tees + 3 * i] for i in range(tees)]
    return pose, vel


def _done(p, goal, eps, tees):
    pose, vel = _layout(p, tees)
    out = []
    for i in range(tees):
        b, v = 2 + 3 * i, 4 + 3 * tees + 3 * i
        d = np.abs(pose[i][:, :2] - goal[b:b + 2]) < eps[b:b + 2]
        out.append(d.all(1) & (np.abs(_wrap(pose[i][:, 2] - goal[b + 2])) < eps[b + 2])
                   & (np.abs(vel[i]) < eps[v:v + 3]).all(1))
    return out


def _approach(p, done, tees, vmax):
    pose, vel = _layout(p, tees)
    cx = [p[:, 0]] + [q[:, 0] - np.sin(q[:, 2]) * DISK_Y for q in pose]
    cy = [p[:, 1]] + [q[:, 1] + np.cos(q[:, 2]) * DISK_Y for q in pose]
    r = [AGENT_R] + [DISK_R] * tees
    t = [np.zeros(len(p))] + [np.where((np.abs(v[:, :2]) > MOVING_V).any(1) | (np.abs(v[:, 2]) > MOVING_W), 0.0, np.inf)
                              for v in vel]
    for _ in range(tees):
        for i in range(tees + 1):
            for j in range(1, tees + 1):
                gap = np.maximum(0.0, np.hypot(cx[i] - cx[j], cy[i] - cy[j]) - r[i] - r[j])
                t[j] = np.minimum(t[j], t[i] + gap / vmax)
    best = np.full(len(p), np.inf)
    for i in range(tees):
        best = np.where(done[i], best, np.minimum(best, t[i + 1]))
    return np.where(np.isfinite(best), best, 0.0)


def _h_bound(p, goal, eps, tees, vmax, tee_vel):
    done = _done(p, goal, eps, tees)
    pose, _ = _layout(p, tees)
    move = np.zeros(len(p))
    for i in range(tees):
        b = 2 + 3 * i
        d = np.maximum(0.0, np.abs(pose[i][:, :2] - goal[b:b + 2]) - eps[b:b + 2])
        dth = np.maximum(0.0, np.abs(_wrap(pose[i][:, 2] - goal[b + 2])) - eps[b + 2])
        move = np.maximum(move, np.maximum(np.hypot(d[:, 0], d[:, 1]) / tee_vel, YAW_PX * dth / vmax))
    return _approach(p, done, tees, vmax) + move


def _h_ada(p, goal, eps, tees, vmax, w, a):
    pose, _ = _layout(p, tees)
    legacy = sum(np.hypot(*(pose[i][:, :2] - goal[2 + 3 * i:4 + 3 * i]).T)
                 + YAW_PX * np.abs(_wrap(pose[i][:, 2] - goal[4 + 3 * i])) for i in range(tees)) / vmax
    return w * legacy + a * _approach(p, _done(p, goal, eps, tees), tees, vmax)


def _tree(cfg, tees, adaptive=False):
    if adaptive:
        cfg["experiment_info_default"]["adaptive"] = {"rho": math.inf}
    planner = create_planner(cfg, bidirectional=False)
    start, goal = _start_goal(tees)
    info = cfg["experiment_info_default"]
    planner.search(start.clone(), goal.clone(), WORLD, info["max_expansions"], info["hysteresis"], False)
    tree = planner.get_search_tree()
    assert tree.num_nodes > 1000, "the search must expand, or the check cannot tell"
    return tree, goal.numpy().astype(np.float64)


@pytest.mark.parametrize("tees", [1, 2, 3])
def test_h_bound_and_h_ada_match_numpy(tees):
    cfg = _cfg(tees, h_admissible=True, h_ada_weight=3.0, h_ada_approach_weight=0.5)
    info, node = cfg["experiment_info_default"], cfg["experiment_info_default"]["node_info"]
    vmax, eps = float(node["max_agent_vel"]), np.array(info["epsilon"], np.float64)
    tree, goal = _tree(cfg, tees, adaptive=True)
    p, g = tree.poses.numpy().astype(np.float64), tree.g.numpy().astype(np.float64)
    h, h_ada = tree.f.numpy() - g, tree.f_ada.numpy() - g
    want = _h_bound(p, goal, eps, tees, vmax, 2.0 * vmax)
    np.testing.assert_allclose(h, want, rtol=1e-4, atol=1e-4)
    if tees == 3:  # a T in its goal box but still moving is not at its goal; dropping that test fails here (not on 2)
        in_box = [(np.abs(q[:, :2] - goal[2 + 3 * i:4 + 3 * i]) < eps[2 + 3 * i:4 + 3 * i]).all(1)
                  & (np.abs(_wrap(q[:, 2] - goal[4 + 3 * i])) < eps[4 + 3 * i]) for i, q in enumerate(_layout(p, tees)[0])]
        moving_in_box = np.column_stack(in_box) & ~np.column_stack(_done(p, goal, eps, tees))
        assert moving_in_box.any(), "no T is in its goal box while moving, so the check cannot tell"
    non_root = tree.parents.numpy() >= 0  # the root's f_ada is its f (ighastar.cpp)
    want_ada = _h_ada(p, goal, eps, tees, vmax, 3.0, 0.5)
    np.testing.assert_allclose(h_ada[non_root], want_ada[non_root], rtol=1e-4, atol=1e-4)
    assert (want_ada[non_root] > h[non_root] + 1e-3).any(), "h_ada must differ from h, or the check cannot tell"


def test_one_tee_h_bound_is_the_labelers_bound():
    """h_tee_vel = max_agent_vel: h_bound is pusht_goal::rearrange_bound with to_box true."""
    node = yaml.safe_load(open(CONFIGS / "pusht_multi_slot_1T_rearrange.yml"))["experiment_info_default"]["node_info"]
    vmax = float(node["max_agent_vel"])
    cfg = _cfg(1, h_admissible=True, h_tee_vel=vmax)
    eps = np.array(cfg["experiment_info_default"]["epsilon"], np.float64)
    tree, goal = _tree(cfg, 1)
    p = tree.poses.numpy().astype(np.float64)
    d = np.maximum(0.0, np.abs(p[:, 2:4] - goal[2:4]) - eps[2:4])
    dth = np.maximum(0.0, np.abs(_wrap(p[:, 4] - goal[4])) - eps[4])
    move = np.maximum(np.hypot(d[:, 0], d[:, 1]), YAW_PX * dth) / vmax
    want = _approach(p, _done(p, goal, eps, 1), 1, vmax) + move
    np.testing.assert_allclose(tree.f.numpy() - tree.g.numpy(), want, rtol=1e-4, atol=1e-4)


def test_f_ada_is_f_without_adaptive():
    """No adaptive section: Succ does not compute h_ada."""
    tree, _ = _tree(_cfg(2, h_admissible=True), 2)
    np.testing.assert_array_equal(tree.f_ada.numpy(), tree.f.numpy())


def test_adaptive_search_runs_on_two_tees():
    tree, _ = _tree(_cfg(2, h_admissible=True), 2, adaptive=True)
    non_root = tree.parents.numpy() >= 0
    assert (tree.f_ada.numpy()[non_root] != tree.f.numpy()[non_root]).any()


def test_clear_objective_has_no_adaptive_heuristic():
    cfg = yaml.safe_load(open(CONFIGS / "pusht_multi_2T1O_clear.yml"))
    cfg["experiment_info_default"]["adaptive"] = {"rho": 2.0}
    with pytest.raises(ValueError, match="no adaptive heuristic"):
        create_planner(cfg, bidirectional=False)

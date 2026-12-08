#!/usr/bin/env python3
"""Vertices pruned at a level change are freed during the search, with preemption on.

A pruned vertex on a recorded solution (best_path_list) is meant to stay alive and is not counted.

Branch and bound drops a vertex with f >= Omega from Q_v and V. With preemption on, the stash,
preexpanded_nodes and the unused cached_succ (whose children point back at their parent) also hold
it, and Bi-IGHA* keeps it in its LCR table. Each must let it go, or the vertex lives until the
next search.
"""
import copy
import pathlib
import sys

import pytest
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
STANDALONE = REPO / "examples" / "standalone"
sys.path[:0] = [str(REPO), str(STANDALONE)]

from ighastar.scripts.common_utils import create_planner  # noqa: E402

MAP = STANDALONE / "Maps/generated_maps/multi_bottleneck/17_512.png"


@pytest.mark.skipif(not MAP.is_file(), reason="simple map is not on this machine")
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("policy", ["fifo", "best_f"])
def test_pruned_vertices_are_freed(bidirectional, policy):
    from utils import get_map, resolve_map_dir

    with open(STANDALONE / "Configs" / "simple_example.yml") as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    info = cfg["experiment_info_default"]
    info["preemptive_expansion"] = {"enabled": True, "min_preemptive": 4, "max_preemptive": 16, "policy": policy}
    bitmap = get_map(cfg["map"]["name"], resolve_map_dir(cfg["map"]["dir"]), cfg["map"]["size"], info["node_info"])
    planner = create_planner(cfg, bidirectional=bidirectional)
    planner._watch_pruned(True)
    start, goal = torch.tensor([41.0, 141.0]), torch.tensor([200.0, 200.0])
    assert planner.search(start, goal, bitmap, 3000, 1, False)
    live, watched = planner._live_pruned()
    assert watched > 0, "no vertex was pruned, so this case tests nothing"
    assert live == 0, f"{live} of {watched} pruned vertices are still alive"

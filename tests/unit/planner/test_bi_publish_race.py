#!/usr/bin/env python3
"""Bi-IGHA*'s two searches record a better path through publish_better_path.

In fast mode both searches run at once. If the check against the best cost and
the write were separate steps, two searches that found paths together could
raise the best cost, or leave the worse path last (get_best_path returns the
last one). Many threads lowering one cost at once make that race show up in
nearly every run, so a broken publish fails here.
"""
import copy
import pathlib
import sys

import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(REPO))

from ighastar.scripts.common_utils import create_planner  # noqa: E402

CONFIG = REPO / "examples" / "standalone" / "Configs" / "simple_example.yml"
THREADS, COSTS, ROUNDS = 8, 2000, 20


def test_concurrent_publish_keeps_the_best_path_last():
    with open(CONFIG) as f:
        planner = create_planner(copy.deepcopy(yaml.safe_load(f)), bidirectional=True)
    for _ in range(ROUNDS):
        best, lengths = planner._stress_publish_better_path(THREADS, COSTS)
        assert best == 1.0
        # each path's length is the cost it was published with
        assert lengths[-1] == 1
        assert all(b < a for a, b in zip(lengths, lengths[1:])), "a worse path was recorded after a better one"

#!/usr/bin/env python3
"""pusht_multi's start and goal check sees the solid boxes behind the box walls.

A T entirely past a wall misses the wall segment, so before the boxes were checked it passed validity while
lying inside the solid behind the wall. Such a T must be refused. With the right wall open (clear), there is no
right-hand box, so a T leaving through the gap stays valid.
"""
import copy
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
WORLD = torch.zeros(1)  # no interior walls


def _planner(name):
    with open(CONFIGS / name) as f:
        return create_planner(copy.deepcopy(yaml.safe_load(f)), bidirectional=False)


def _valid(planner, states):
    batch = torch.from_numpy(np.asarray(states, dtype=np.float32))
    return planner.check_validity_batched(batch, WORLD).numpy().astype(bool).tolist()


def _two_tees(t0, t1=(150.0, 150.0, 0.0), pusher=(60.0, 400.0)):
    s = np.zeros(16, dtype=np.float32)
    s[0:2], s[2:5], s[5:8] = pusher, t0, t1
    return s


def test_one_tee_inside_the_right_box_is_refused():
    planner = _planner("pusht_multi_slot_1T_rearrange.yml")
    inside = [100, 100, 600, 250, 0, 0, 0, 0, 0, 0]  # the T entirely past the right wall
    clear = [100, 100, 300, 250, 0, 0, 0, 0, 0, 0]
    assert _valid(planner, [inside, clear]) == [False, True]


@pytest.mark.parametrize("name,right_open", [("pusht_multi_2T1O_rearrange.yml", False), ("pusht_multi_2T1O_clear.yml", True)])
def test_boxes_behind_the_walls(name, right_open):
    planner = _planner(name)
    states = [
        _two_tees((350.0, 256.0, 0.0)),   # inside the board
        _two_tees((-150.0, 256.0, 0.0)),  # past the left wall
        _two_tees((256.0, -150.0, 0.0)),  # past the bottom wall
        _two_tees((256.0, 700.0, 0.0)),   # past the top wall
        _two_tees((650.0, 256.0, 0.0)),   # past the right wall: in its box, or out through the open gap
    ]
    assert _valid(planner, states) == [True, False, False, False, right_open]

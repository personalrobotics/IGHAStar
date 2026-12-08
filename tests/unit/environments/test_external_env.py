#!/usr/bin/env python3
"""Smoke: IGHASTAR_ENV_HEADER builds ighastar.cpp against an out-of-tree header."""
import pathlib
import sys
import warnings

import pytest
import torch
from torch.utils.cpp_extension import load

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent.parent))  # repo root

from ighastar.scripts.common_utils import (  # noqa: E402
    BASE_DIR,
    CXX_STD_FLAG,
    env_header_flag,
)


def _build(name, header, header_dir):
    src = pathlib.Path(BASE_DIR) / "src"
    return load(
        name=name,
        sources=[str(src / "ighastar.cpp")],
        extra_include_paths=[
            str(header_dir),
            str(src / "Environments" / "include"),
            str(src / "utils"),
            str(src),
        ],
        extra_cflags=[
            CXX_STD_FLAG,
            "-O3",
            "-Wno-attributes",
            env_header_flag(header),
            "-DN_DIMS=2",
            "-DN_CONT=1",
            "-DHASH_DIMS=2",
        ],
        verbose=False,
    )


# Distinct names so these builds never collide with a built-in extension.
TAG = CXX_STD_FLAG.replace("-std=", "").replace("+", "x")

CONFIGS = {
    "experiment_info_default": {
        "state_dim": 2,
        "control_dim": 1,
        "hash_dims": 2,
        "num_controls": 1,
        "resolution": [0.5, 0.5],
        "tolerance": [0.1, 0.1],
        "LCR": [0.5, 0.5],  # BiIGHAStar's near-meet needs it
        "goal_sampling_config": {"space_type": "R_N", "angular_dims": []},
        "division_factor": 2.0,
        "max_expansions": 10,
        "hysteresis": 100,
        "preemptive_expansion": {
            "enabled": False,
            "min_preemptive": 1,
            "max_preemptive": 1,
        },
        "node_info": {"node_type": "external_stub", "timesteps": 1},
    }
}


def _search(kernel, bidirectional=False, **progress):
    """A search on the stub. Its Succ returns nothing, so it cannot reach the goal."""
    planner = (kernel.BiIGHAStar if bidirectional else kernel.IGHAStar)(CONFIGS, False)
    return planner.search(torch.tensor([0.0, 0.0]), torch.tensor([1.0, 0.0]), torch.zeros(1), 10, 100, True, **progress)


def test_external_env_compiles_and_constructs():
    kernel = _build(f"ighastar_external_stub_2_1_2_{TAG}", "stub_external_env.h", HERE)
    reports = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the stub defines progress(): no warning
        assert _search(kernel, progress=reports.append) is False
    # The stub defines progress(), so the final report carries its counters.
    assert reports[-1]["final"] and reports[-1]["env"] == {"probe": 1.0}


def test_external_env_without_progress_warns(tmp_path):
    # progress() is optional: without it the environment builds and the reports still arrive, without "env". A
    # search with a callback says so, so a missing or misspelled hook is not silent.
    stub = (HERE / "stub_external_env.h").read_text()
    start = stub.index("  // Progress hook")
    end = stub.index("  float heuristic(")
    (tmp_path / "stub_no_progress.h").write_text(stub[:start] + stub[end:])
    kernel = _build(f"ighastar_external_stub_no_progress_{TAG}", "stub_no_progress.h", tmp_path)
    for bidirectional in (False, True):
        reports = []
        with pytest.warns(UserWarning, match="does not define progress"):
            _search(kernel, bidirectional, progress=reports.append)
        assert reports[-1]["final"] and "env" not in reports[-1]
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # no callback: nothing to warn about
            _search(kernel, bidirectional)


if __name__ == "__main__":
    sys.exit(__import__("pytest").main([__file__, "-v"]))

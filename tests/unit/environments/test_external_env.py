#!/usr/bin/env python3
"""Smoke: IGHASTAR_ENV_HEADER builds ighastar.cpp against an out-of-tree header."""
import pathlib
import sys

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


def test_external_env_without_progress_fails_to_build(tmp_path):
    # progress() is required: without it the build must stop with a clear message, not report nothing.
    stub = (HERE / "stub_external_env.h").read_text()
    start = stub.index("  // Required progress hook")
    end = stub.index("  float heuristic(")
    (tmp_path / "stub_no_progress.h").write_text(stub[:start] + stub[end:])
    with pytest.raises(Exception, match="must define progress"):
        _build(f"ighastar_external_stub_no_progress_{TAG}", "stub_no_progress.h", tmp_path)


def test_external_env_compiles_and_constructs():
    kernel = _build(f"ighastar_external_stub_2_1_2_{TAG}", "stub_external_env.h", HERE)
    configs = {
        "experiment_info_default": {
            "state_dim": 2,
            "control_dim": 1,
            "hash_dims": 2,
            "num_controls": 1,
            "resolution": [0.5, 0.5],
            "tolerance": [0.1, 0.1],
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
    planner = kernel.IGHAStar(configs, False)
    # Construction is the check; empty Succ means search cannot reach the goal.
    reports = []
    ok = planner.search(
        torch.tensor([0.0, 0.0]),
        torch.tensor([1.0, 0.0]),
        torch.zeros(1),
        10,
        100,
        True,
        progress=reports.append,
    )
    assert ok is False
    # The stub defines progress(), so the final report carries its counters.
    assert reports[-1]["final"] and reports[-1]["env"] == {"probe": 1.0}


if __name__ == "__main__":
    sys.exit(__import__("pytest").main([__file__, "-v"]))

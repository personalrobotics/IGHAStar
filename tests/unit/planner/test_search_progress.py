#!/usr/bin/env python3
"""search(..., progress=fn, progress_every_s=...) reports progress and only observes.

Two builds: "simple" holds the GIL during search, "generic_torch" is built with
IGHASTAR_RELEASES_GIL. "pusht" (IGHAStar only) is a long Chipmunk Push-T search. Both planners: in BiIGHAStar a search thread makes the
reports, and the final report is made on the caller's thread.
"""
import copy
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

import pytest
import torch
import yaml

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
STANDALONE = REPO / "examples" / "standalone"
sys.path[:0] = [str(HERE.parent), str(REPO), str(STANDALONE)]

import generic_problems as gp  # noqa: E402
from ighastar.scripts.common_utils import create_planner  # noqa: E402

SIMPLE_MAP = STANDALONE / "Maps/generated_maps/multi_bottleneck/17_512.png"
CHIPMUNK = pathlib.Path(os.environ.get("PUSHT_CHIPMUNK_DIR") or REPO.parent / "pusht_ext" / "Chipmunk2D")
# pusht has no backward search
CASES = [(b, bi) for b in ("simple", "generic_torch") for bi in (False, True)] + [("pusht", False)]


def _problem(build, bidirectional, mode=None):
    """(planner, args): planner.search(*args) solves a problem that changes level many times."""
    if build == "pusht":
        if not (CHIPMUNK / "include" / "chipmunk" / "chipmunk.h").is_file():
            pytest.skip("Chipmunk2D is not on this machine")
        with open(STANDALONE / "Configs" / "pusht.yml") as f:
            cfg = copy.deepcopy(yaml.safe_load(f))
        # The cross-process determinism test's Push-T problem: 8000 expansions, 3 level switches, the first
        # solution at expansion 7521.
        start = torch.tensor([131.0, 258.0, 345.82956, 281.74796, 6.1006074, 0, 0, 0, 0, 0])
        goal = torch.zeros(10)
        goal[2:5] = torch.tensor([256.0, 256.0, torch.pi / 4])
        return create_planner(cfg, bidirectional=False), (start, goal, torch.zeros(1), 8000, 40, False)
    if build == "simple":
        if not SIMPLE_MAP.is_file():
            pytest.skip("simple map is not on this machine")
        from utils import get_map, resolve_map_dir

        with open(STANDALONE / "Configs" / "simple_example.yml") as f:
            cfg = copy.deepcopy(yaml.safe_load(f))
        if mode:
            cfg["experiment_info_default"]["bidirectional_mode"] = mode
        node = cfg["experiment_info_default"]["node_info"]
        bitmap = get_map(cfg["map"]["name"], resolve_map_dir(cfg["map"]["dir"]), cfg["map"]["size"], node)
        # ~2k expansions, tens of level switches, more than one solution
        args = (torch.tensor([41.0, 141.0]), torch.tensor([300.0, 300.0]), bitmap, 3000, 1, False)
        return create_planner(cfg, bidirectional=bidirectional), args
    cbs = gp.callbacks(goal_test=gp.goal_test_never) if bidirectional else gp.callbacks()
    extra = {"goal_sampling_config": {"space_type": "R_N", "angular_dims": []}} if bidirectional else {}
    if mode:
        extra["bidirectional_mode"] = mode
    configs = gp.make_configs(build, cbs, hysteresis=20, **extra)
    goal = gp.GOAL.clone() if bidirectional else torch.zeros(2)
    args = (gp.START.clone(), goal, torch.zeros(1), 2000, 20, True)
    return create_planner(configs, bidirectional=bidirectional), args


_planners = {}


def planner_and_args(build, bidirectional, mode=None):
    key = (build, bidirectional, mode)
    if key not in _planners:
        _planners[key] = _problem(build, bidirectional, mode)
    return _planners[key]


def _outcome(planner):
    info = planner.get_profiler_info()
    return {
        "path": planner.get_best_path(),
        "solutions": len(planner.get_path_list()),
        "switches": int(info[4]),
        "expansions": int(info[7]),
        "expansion_list": list(info[8]),
        "cost_trace": list(info[9]),
        "levels": list(planner.get_level_history()) if hasattr(planner, "get_level_history") else None,
    }


def _search(build, bidirectional, **progress):
    planner, args = planner_and_args(build, bidirectional)
    reports = []
    if progress:
        progress.setdefault("progress", reports.append)
    ok = planner.search(*args, **progress)
    return ok, _outcome(planner), reports


@pytest.mark.parametrize("build,bidirectional", CASES)
def test_callback_does_not_change_the_search(build, bidirectional):
    ok0, plain, _ = _search(build, bidirectional)
    ok1, observed, reports = _search(build, bidirectional, progress_every_s=0.0)  # a report at every step
    assert ok0 and ok1
    assert len(reports) > 100
    path = observed.pop("path")
    assert torch.equal(path, plain.pop("path"))
    assert observed == plain


@pytest.mark.parametrize("build,bidirectional", CASES)
def test_report_contents(build, bidirectional):
    ok, out, reports = _search(build, bidirectional, progress_every_s=0.0)
    assert ok
    assert [r["final"] for r in reports] == [False] * (len(reports) - 1) + [True]
    expansions = [r["expansions"] for r in reports]
    assert expansions == sorted(expansions)
    costs = [r["best_cost"] for r in reports]
    first = next(i for i, c in enumerate(costs) if c is not None)
    assert all(c is None for c in costs[:first])
    assert costs[first:] == sorted(costs[first:], reverse=True)
    assert all(r["first_solution_expansion"] is None for r in reports[:first])
    final = reports[-1]
    assert final["expansions"] == out["expansions"]
    assert final["switches"] == out["switches"]
    assert final["solutions"] == out["solutions"] > 0
    assert final["best_cost"] == pytest.approx(out["cost_trace"][-1])
    assert 0 <= final["first_solution_expansion"] <= final["expansions"]
    firsts = [(r["first_solution_expansion"], r["expansions"]) for r in reports if r["first_solution_expansion"] is not None]
    assert all(first <= n for first, n in firsts)
    keys = ("level", "Q_v", "inactive_Q_v", "Seen")
    for d in ([final["forward"], final["backward"]] if bidirectional else [final]):
        assert all(isinstance(d[k], int) for k in keys)
    assert all(b["elapsed_s"] >= a["elapsed_s"] for a, b in zip(reports, reports[1:]))


@pytest.mark.parametrize("build,bidirectional", CASES)
@pytest.mark.parametrize("when", ["during", "final"])
def test_callback_exception_propagates(build, bidirectional, when):
    calls = []

    def fn(report):
        calls.append(report["final"])
        if when == "during" or report["final"]:
            raise RuntimeError("from the progress callback")

    # "final": the interval outlasts the search, so only the final report runs (on the caller's thread).
    every = 0.0 if when == "during" else 1e6
    with pytest.raises(RuntimeError, match="from the progress callback"):
        _search(build, bidirectional, progress=fn, progress_every_s=every)
    assert calls[-1] is (when == "final")
    # the planner still works, and a later search does not call the old callback
    ok, out, _ = _search(build, bidirectional)
    assert ok and out["solutions"] > 0
    assert len(calls) == (1 if when == "final" else calls.count(False))


@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("every", [-1.0, float("nan")])
def test_bad_interval_is_refused(bidirectional, every):
    with pytest.raises(ValueError, match="progress_every_s"):
        _search("generic_torch", bidirectional, progress_every_s=every)


def test_reused_planner_reports_this_search_only():
    # Deterministic BiIGHAStar: forward makes the first report, before backward has taken a step. Its backward
    # counts must be this search's starting state, not where the previous search ended.
    planner, args = planner_and_args("simple", True)
    planner.search(*args, progress=lambda r: None, progress_every_s=0.0)
    reports = []
    planner.search(*args, progress=reports.append, progress_every_s=0.0)
    assert reports[0]["backward"]["Seen"] == 0
    assert reports[0]["forward"]["Seen"] == 1


def test_fast_mode_reports_are_delivered_one_at_a_time_in_order():
    planner, args = planner_and_args("simple", True, mode="fast")
    for _ in range(3):  # each run interleaves differently
        reports, active, overlaps = [], [0], [0]

        def fn(report):
            active[0] += 1
            overlaps[0] += active[0] > 1
            time.sleep(0.0002)  # releases the GIL: the other search thread may try to report now
            reports.append(report)
            active[0] -= 1

        assert planner.search(*args, progress=fn, progress_every_s=0.0)
        assert overlaps[0] == 0
        expansions = [r["expansions"] for r in reports]
        assert expansions == sorted(expansions)
        costs = [r["best_cost"] for r in reports if r["best_cost"] is not None]
        assert costs == sorted(costs, reverse=True)
        # the solution count and the expansion count come from the same moment
        assert all(r["first_solution_expansion"] <= r["expansions"] for r in reports
                   if r["first_solution_expansion"] is not None)


@pytest.mark.parametrize("bidirectional", [False, True])
def test_interval_holds_when_the_gil_is_busy(bidirectional):
    # generic_torch searches without the GIL, so another Python thread can hold it when a report comes due. The
    # interval is counted from when fn is called, so two calls are never closer than progress_every_s.
    extra = {"goal_sampling_config": {"space_type": "R_N", "angular_dims": []}} if bidirectional else {}
    cfg = gp.make_configs("generic_torch", gp.callbacks(goal_test=gp.goal_test_never), hysteresis=20, **extra)
    planner = create_planner(cfg, bidirectional=bidirectional)  # searches ~0.1 s, to exhaustion
    every, calls, stop = 0.005, [], threading.Event()

    def hog():  # pure Python: holds the GIL until the interpreter switches threads
        while not stop.is_set():
            pass

    old = sys.getswitchinterval()
    sys.setswitchinterval(0.01)  # a waiting report can be held up longer than one interval
    thread = threading.Thread(target=hog)
    thread.start()
    try:
        planner.search(gp.START.clone(), gp.GOAL.clone(), torch.zeros(1), 50000, 20, True,
                       progress=lambda r: calls.append((time.monotonic(), r["final"])), progress_every_s=every)
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(old)
    during = [t for t, final in calls if not final]
    assert len(during) >= 3
    gaps = [b - a for a, b in zip(during, during[1:])]
    assert min(gaps) >= every - 5e-4, f"two reports {min(gaps) * 1e3:.2f} ms apart, interval {every * 1e3:.0f} ms"


@pytest.mark.parametrize("build,bidirectional", CASES)
def test_env_counters_count_the_expansions(build, bidirectional):
    # Every environment must define progress(); the built-in ones count the vertices they expand. A fresh planner,
    # because the counters run since the planner was created. These configs leave preemption off, so every
    # expansion calls the environment once.
    planner, args = _problem(build, bidirectional)
    reports = []
    assert planner.search(*args, progress=reports.append, progress_every_s=0.0)
    env = reports[-1]["env"]
    directions = [env["forward"], env["backward"]] if bidirectional else [env]
    assert sum(d["succ_calls"] for d in directions) == reports[-1]["expansions"]
    assert all(d["successors"] >= 0 for d in directions)
    calls = [sum(d["succ_calls"] for d in ([r["env"]["forward"], r["env"]["backward"]] if bidirectional else [r["env"]]))
             for r in reports]
    assert calls == sorted(calls)


def test_env_counters_count_an_expansion_with_no_controls():
    # A control sampler that returns no controls: each expansion asks the environment, which returns no successors.
    # The environment must still count the vertex, as the planner counts the expansion. (generic_torch refuses an
    # empty control set when the planner is built.)
    build = "generic"
    cbs = gp.callbacks(sample_controls=lambda: torch.zeros(0, 2))
    planner = create_planner(gp.make_configs(build, cbs, num_controls=0), bidirectional=False)
    reports = []
    planner.search(gp.START.clone(), torch.zeros(2), torch.zeros(1), 100, 20, True,
                   progress=reports.append, progress_every_s=0.0)
    final = reports[-1]
    assert final["expansions"] >= 1
    assert final["env"] == {"succ_calls": final["expansions"], "successors": 0}


# ---------------------------------------------------------------------------
# GIL and thread matrix, each case in its own process with a timeout: a deadlock fails the test instead of
# hanging the run. Builds: simple holds the GIL during search, generic_torch releases it. Planners: IGHAStar,
# BiIGHAStar deterministic and fast. Callbacks: normal, raising during the search, raising at the final report,
# and releasing the GIL (time.sleep) while the other search thread may report. After each, a plain search on
# the same planner must work and must not call the old callback.
# ---------------------------------------------------------------------------
BEHAVIOURS = ("normal", "raise_during", "raise_final", "release_gil")
PLANNERS = (("uni", None), ("bi", "deterministic"), ("bi", "fast"))
MATRIX_TIMEOUT_S = 300


def _matrix_worker(build, planner, mode):
    bidirectional = planner == "bi"
    plain, args = _problem(build, bidirectional, mode)
    for behaviour in BEHAVIOURS:
        calls = []

        def fn(report):
            calls.append(report["final"])
            if behaviour == "release_gil":
                time.sleep(0.0002)
            if (behaviour == "raise_during" and len(calls) == 3) or (behaviour == "raise_final" and report["final"]):
                raise RuntimeError("from the progress callback")

        every = 1e6 if behaviour == "raise_final" else 0.0
        raised = None
        try:
            plain.search(*args, progress=fn, progress_every_s=every)
        except RuntimeError as e:
            raised = str(e)
        n_calls = len(calls)
        ok = bool(plain.search(*args))  # the planner still works, without the old callback
        print(json.dumps({"behaviour": behaviour, "raised": raised, "calls": n_calls,
                          "final_seen": bool(calls) and calls[-1], "calls_after": len(calls), "second_ok": ok}),
              flush=True)


@pytest.mark.parametrize("build", ["simple", "generic_torch"])
@pytest.mark.parametrize("planner,mode", PLANNERS)
def test_callback_threads_and_gil(build, planner, mode):
    if build == "simple" and not SIMPLE_MAP.is_file():
        pytest.skip("simple map is not on this machine")
    cmd = [sys.executable, str(pathlib.Path(__file__).resolve()), "--matrix", build, planner, str(mode)]
    try:
        proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=MATRIX_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        done = [json.loads(ln)["behaviour"] for ln in (e.stdout or b"").decode().splitlines() if ln.startswith("{")]
        pytest.fail(f"deadlock or hang after {MATRIX_TIMEOUT_S} s; finished: {done}")
    assert proc.returncode == 0, proc.stderr[-3000:]
    results = {r["behaviour"]: r for r in (json.loads(ln) for ln in proc.stdout.splitlines() if ln.startswith("{"))}
    assert set(results) == set(BEHAVIOURS)
    for behaviour in ("normal", "release_gil"):
        r = results[behaviour]
        assert r["raised"] is None and r["calls"] > 3 and r["final_seen"] is True, r
    for behaviour in ("raise_during", "raise_final"):
        r = results[behaviour]
        assert r["raised"] == "from the progress callback", r
    assert results["raise_during"]["calls"] == 3
    assert results["raise_final"]["final_seen"] is True
    for r in results.values():
        assert r["second_ok"] and r["calls_after"] == r["calls"], r


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--matrix":
        _matrix_worker(sys.argv[2], sys.argv[3], None if sys.argv[4] == "None" else sys.argv[4])

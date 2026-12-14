# Creating a Custom Environment for IGHAStar

Four paths exist:

| Path | Use when | Doc |
|---|---|---|
| **Generic (Python callbacks)** | You own dynamics, cost, validity, heuristic, and goal test in Python | [GENERIC.md](GENERIC.md) |
| **generic_torch (compiled torch callbacks)** | The same callbacks as pure torch functions, compiled with AOTInductor so the search runs without Python | [GENERIC.md](GENERIC.md#generic_torch-compiled-torch-callbacks) |
| **C++ Environment** | You implement `Succ` and related methods in C++/CUDA | This file |
| **Out-of-tree C++ Environment** | The same, but the header lives in your own project (`-I` + `IGHASTAR_ENV_HEADER`) | [Below](#choosing-the-environment-header-ighastar_env_header) |

## Folder Structure

```
Environments/
├── include/           # Header files (.h)
│   ├── node.h             # Node and NodePtrCompare, included by every env
│   ├── solve_2pbvp.h      # shared near-meet solver, geometric or mpc
│   ├── trajectory_export.h # path and control tensors for get_best_path
│   ├── progress_counters.h # counters for the progress() method
│   ├── lazy_index.h
│   ├── kinematic.h
│   ├── kinematic_cpu.h
│   ├── kinodynamic.h
│   ├── kinodynamic_cpu.h
│   ├── simple.h
│   ├── pusht.h            # PushT (Chipmunk CPU)
│   ├── pusht_multi.h
│   ├── pusht_qs_cuda.h
│   ├── pusht_physics.h
│   ├── generic_common.h   # shared logic of the generic envs (includes node.h)
│   ├── generic.h          # Python callbacks (py::function)
│   └── generic_torch.h    # AOTInductor-compiled torch callbacks
├── src/               # Source files (.cpp, .cu)
│   ├── kinematic.cu
│   ├── kinematic_cpu.cpp
│   ├── kinodynamic.cu
│   └── kinodynamic_cpu.cpp
└── README.md
```

## What is an environment?
The envrionment is effectively what provides the successor function, edge evaluation, heuristic, goal checking, and what the node data structure looks like.
For instance, in the example environments used here, the world is represented using 2D costmaps and elevation maps. 
However, the IGHA* algorithm in of itself does not care about the representation format used; the representation used is only relevant for getting successors and or evaluating edges.

This document explains how to create your own environment for use with the IGHAStar planner. To integrate with IGHAStar, your environment must implement a specific interface and define a compatible Node structure.

## Quick note about example environment conventions:
The map convention used here is as follows:
Map origin (0, 0) is at the bottom left (if visualized using cv2.imshow, then top left).
X is East, Y is North. We use the [REP103](https://www.ros.org/reps/rep-0103.html) standard conventions.

For custom environments you can pick a convention of your choice.

## Environment Interface Requirements

Your custom `Environment` class **must** provide the following methods and members:

### **Required Methods**

**Constructor**
  ```cpp
  Environment(const py::dict& config, int time_direction_ = 1);
```
Initializes the environment using a Python dictionary of configuration parameters.
The `time_direction` parameter is used for bidirectional search: `1` for forward search, `-1` for backward search.

**set_world**
  ```cpp
  void set_world(torch::Tensor world);
  ```
Loads the map or world representation from a PyTorch tensor.

The CUDA kinodynamic environment accepts two representations and picks between
them on the rank of the tensor: a 3D `H x W x 2` tensor is an elevation map plus
costmap, and a 4D `H x W x nz x 4` tensor is an ESDF whose channels are
`[signed distance, R, G, B]`. Which one the terrain queries expect is set by
`map_type` (`"elevation"` or `"esdf"`) in `node_info`; it defaults to
`"elevation"`. In ESDF mode `map_to_elev()` recovers the terrain height from the
zero crossing of a column and `map_to_cost()` reads the colour of the surface
voxel, so the physics and the collision checker are unchanged. The ESDF grid
geometry (`voxel_z`, `z_min`) travels in the `esdf` block of `node_info`, since
the tensor carries voxel data only. The CPU kinodynamic environment supports the
elevation representation only and rejects 4D tensors.

**create_Node**
  ```cpp
  std::shared_ptr<Node> create_Node(float *pose);
  ```
  Returns a new Node at the given pose (with no parent).

**distance**
  ```cpp
  float distance(float *pose, float *goal);
  ```
  Computes the distance between two poses (used for heuristics and goal checks).

**reached_goal_region**
  ```cpp
  bool reached_goal_region(std::shared_ptr<Node> v, std::shared_ptr<Node> goal);
  ```
  Returns true if node `v` is within the goal region of `goal`.
  The goal region is where an inference-time controller (e.g. MPC) is known to drive the system to `goal`
  itself. So the search records a solution's cost as its f = g + h, with h the best-case cost of that last leg.
  When the goal region is the goal itself, with no last leg to run, set `solution_cost: g` in the config (top
  level or `experiment_info_default`; the default is `f`): a solution then costs its g. Adaptive IGHA* and
  BiIGHA* take only `f`.

**heuristic**
  ```cpp
  float heuristic(float *pose, float *goal);
  ```
  Returns a heuristic estimate of the cost from `pose` to `goal`.

**check_validity**
  ```cpp
  void check_validity(float *start, float *goal, bool *result);
  ```
  Sets `result[0]` and `result[1]` to true if `start` and `goal` are valid, respectively.

**check_validity_batched**
  ```cpp
  void check_validity_batched(const std::vector<float *> &states, std::vector<bool> &results);
  ```
  Checks validity for a batch of states. Used for goal region sampling in bidirectional search.

**compute_near_meet_distance**
  ```cpp
  float compute_near_meet_distance(float *pose1, float *pose2);
  ```
  Computes the distance between two poses for near-meet detection in bidirectional search.

**solve_2pBVP**
  ```cpp
  void solve_2pBVP(
      const std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>> &pairs,
      std::vector<bool> &valid,
      std::vector<std::vector<float>> &trajectories);
  ```
  Solves one batch of near-meet pairs. `pairs[i]` holds the source node and the target node. The solver reads the source parent and the edge into the source. `valid[i]` is true when that pair is usable. One pair is a batch of size 1.

  Call `near_meet_.load` from the constructor. Pass the state dimension, the controllability radius, the angular dimensions, and the control dimension.

  Call `solve_near_meet` from this method when the environment has no rollout. `solver: mpc` then throws. An environment with a rollout calls `near_meet_.solve` and passes that rollout. `pusht_multi` does this. It also defines `realize_meet`. The trajectory library calls `realize_meet` only when `solver` is `mpc`.

  `near_meet_config.solver` is `geometric` or `mpc`. An omitted solver is geometric. A near-meet call with no `LCR` key throws. The first `mpc` solve in a process prints a warning. Tests do not cover that solver.

  For `geometric`, `trajectories[i]` is the control on the edge from the source parent to the source. Its length is `timesteps * n_cont`. The vector is empty when that edge does not exist. It is also empty when `solve_near_meet` passes a zero timestep count and a zero control dimension. Interpolation and perturbation only accept or reject the pair. They do not fill the vector. Set both counts to 0 to accept the pair and skip the segment check.

  For `mpc`, `trajectories[i]` is a new control of the same length. The rollout starts at the source parent. The arrival must lie inside tolerance of the target. Set `mpc_num_rollouts`, `action_noise`, `num_iters`, `topk`, and `cost_function_weights`. `action_noise` has one entry per control. `cost_function_weights` has one entry per state dimension. A geometric config that sets any of those keys throws. A weight of -1 means `1/tolerance` on that dimension only.

**sample_goals**
  ```cpp
  virtual std::vector<std::shared_ptr<Node>>
  sample_goals(std::shared_ptr<Node> start, std::shared_ptr<Node> goal);
  ```
  `sample_goals` returns goal nodes for the backward search. The default method calls `sampling::sample_goal_region`. Override `sample_goals` to supply a different sampler. `sampling::load_goal_sampling` reads `goal_sampling_config`. `space_type` is `SE2` or `R_N`. Any other value throws. `seed` (default 0) seeds the sampler, so the same problem gives the same goal samples on every run. `NearMeet2PBVP::load` uses the same seed for its perturbation cache. The environment stores that config. Interpolation uses the angular dimensions from that config. The generic environment calls `sample_goals_fn` when the config provides it. That function takes the start pose and the goal pose. It returns a tensor of shape `[N, n_dims]`.

**Succ**
  ```cpp
  std::vector<std::shared_ptr<Node>> Succ(std::shared_ptr<Node> node,
                                          std::shared_ptr<Node> goal);
  ```
  Returns a vector of successor nodes for a given node.
  This function internally performs the forward rollout from the input `node`,
  then, for the successors that are valid, generates new nodes and assigns
  their corresponding `f` values.

**convert_node_list_to_path_tensor**
  ```cpp
  torch::Tensor convert_node_list_to_path_tensor(std::vector<std::shared_ptr<Node>> node_list);
  ```
  Converts a list of nodes (the path) to a PyTorch tensor for output/visualization.
  The tensor has shape `[path_length, n_dims + 2]`. Column `n_dims` is the clock of that sample. The last column is `g * time_direction`. Solution cost stays `path[0, -1]`.

**convert_node_list_to_controls_tensor**
  ```cpp
  torch::Tensor convert_node_list_to_controls_tensor(
      std::vector<std::shared_ptr<Node>> node_list);
  ```
  Controls for the same rows as the path tensor. `get_best_path_with_controls` calls this. Both writers live in `trajectory_export.h`. On a backward edge the stored poses are reversed and the controls are not; the control read undoes that so each control row matches its path row.

**progress** (optional, but warned about when missing)
  ```cpp
  std::map<std::string, long long> progress() const;
  ```
  The environment's own counters. `search(..., progress=fn)` puts them under `report["env"]`
  ([Search progress callback](#search-progress-callback)). It must be callable with no arguments and return
  something pybind11 can convert, such as a `std::map` or a `py::dict`. An environment without it still builds,
  and its progress reports still arrive, but without `"env"`. A `search` given a callback then prints a Python
  `UserWarning`:

  ```
  UserWarning: IGHA*: this environment does not define progress(), so the progress reports will not include its
  counters (report["env"]). Define progress() in the environment to add them: see Environments/README.md (Search
  progress callback) and Environments/include/progress_counters.h.
  ```

  So a missing or misspelled hook is not silent. Python's warning filters apply: it is shown once per calling line,
  and it can be silenced, or turned into an error with `warnings.simplefilter("error")`.

  Every built-in environment uses `ProgressCounters` from `progress_counters.h`. It reports `succ_calls` (vertices
  expanded; a batch of M vertices counts M) and `successors` (successors returned), counted since the planner was
  created:

  ```cpp
  #include "progress_counters.h"

  class Environment {
  public:
    ProgressCounters progress_counters;
    std::map<std::string, long long> progress() const { return progress_counters.report(); }

    std::vector<std::shared_ptr<Node>> Succ(std::shared_ptr<Node> node, std::shared_ptr<Node> goal) {
      std::vector<std::shared_ptr<Node>> neighbors;
      // ... roll out and fill neighbors ...
      progress_counters.count(1, neighbors.size());
      return neighbors;
    }
  };
  ```

  Count once per vertex. If `Succ_batched` calls `Succ`, count in `Succ` only (`simple.h`). If `Succ` calls
  `Succ_batched`, count in `Succ_batched` only, with `count(nodes.size(), total returned)` (`generic.h`). If both
  do their own work, count in both (`kinematic.h`). With preemptive expansion on, a vertex served from its cache is
  not expanded again, so `succ_calls` = expansions − preemptive hits + preemptive expansions. An environment can
  return other counters instead or as well. In a `BiIGHAStar` `fast` search the other direction's report can call
  `progress()` while this environment is expanding, so read only counters that are safe to read concurrently, such
  as the `std::atomic`s in `ProgressCounters`.

**has_adaptive_heuristic** (optional: Adaptive IGHA*)
  ```cpp
  bool has_adaptive_heuristic() const;
  ```
  An environment with an adaptive heuristic `h_ada` (need not be admissible, for example a learned function)
  returns true here and sets `f_ada = g + h_ada` on every successor it returns, next to `f = g + h`. A config with
  an `adaptive: {rho: ...}` section then runs Adaptive IGHA* (`Adaptive_IGHAStar.tex`): the search pops by
  `f_ada` and bounds by `f`. `rho` is in `[1, inf]` and defaults to `inf`. A config with that section and an
  environment without this method (or returning false) raises `ValueError`. `BiIGHAStar` does not support it.
  The `generic` environment returns true when the config has an `adaptive_heuristic_fn` callback
  (`states[B, n_dims] -> [B]`) and an `adaptive` section. It calls the callback only then. A NaN from
  `heuristic_fn` or `adaptive_heuristic_fn` raises `RuntimeError`.
  `pusht_multi` returns true for `objective: rearrange`, and computes f_ada only when the config has an `adaptive`
  section (f_ada = f otherwise). Its h_ada is mj_pusht's #26 heuristic
  (`node_info` `h_ada_weight` 4 · the summed legacy heuristic + `h_ada_approach_weight` 1 · the pusher's approach
  time). Pair it with `h_admissible: true`, which makes h an admissible, consistent bound for any number of Ts
  (`h_tee_vel`, the T speed it assumes, defaults to 2 · `max_agent_vel`). `h_mode: adaptive_form` makes the
  search's own h that same h_ada form, for every layout including one pusher and one T (mj_pusht's search
  heuristic, #70); it is not admissible. `h_mode: default` (the default) keeps the heuristic above, and
  `h_admissible: true` takes priority over either.

### **Required Members**
- `int time_direction;` - Direction of search: `1` for forward, `-1` for backward.
- `int timesteps;` - Number of intermediate states between nodes.
- `float local_controllability_radius[n_dims];` - Local controllability radius for each dimension.
- `float resolution[n_dims];` - Resolution for each dimension.
- `float tolerance[n_dims];` - Tolerance for each dimension.
- `float division_factor;` - How much finer each search level is. `Node` reads it when building `index`.
- `NearMeet2PBVP near_meet_;` - The shared near-meet solver. `solve_near_meet` and the library splice read it. Define `IGHASTAR_MEET_ANGULAR_DIMS(env)` as `env->near_meet_.angular_dims` when poses have angular dimensions. Without that macro, the parentless geometric shortcut does not wrap angles.

## Node Structure Requirements

Do not define `Node` in the environment header. Define `n_dims`, `n_cont`, `hash_dims`, and `calc_hash(float *, const float *)`, then `#include "node.h"`. That header provides `Node` and `NodePtrCompare`. `simple` and `kinodynamic.h` set `hash_dims` equal to `n_dims`. `pusht_multi` defines `NODE_NFLAGS` as its tee count before the include, which adds `bool cleared[NFlags]`. Every other environment leaves `NODE_NFLAGS` at 0, so that array is absent.

`node.h` stores:

- `float pose[n_dims];` // State vector (e.g., [x, y, ...])
- `float *intermediate_poses;` // States between the parent and this node, `timesteps * n_dims`. Reversed when `time_direction` is `-1`.
- `float *intermediate_times;` // One clock per intermediate pose, `timesteps` values. Reversed with the poses on a backward edge. The integrator calls `fill_substep_times` to write them. A geometric library meet copies the clocks already stored on the source. The parentless shortcut stamps every sample with the source time.
- `float *intermediate_controls;` // Controls for that edge, `timesteps * n_cont`. `control[n_cont]` holds the first sample.
- `float g, f;` // Cost-to-come and total cost
- `float time;` // Arrival clock of this node. Set from the last generated substep. If no substep times were passed, it stays equal to `g`.
- `bool active;` // Whether the node is active in the search
- `int rank, level;` // Rank and resolution level
- `size_t hash;` // Hash value for fast lookup
- `size_t LCR_index;` // Index for local controllability radius table (used in bidirectional search)
- `int time_direction;` // Direction of search: `1` for forward, `-1` for backward
- `LazyIndex<hash_dims, calc_hash> index;` // `index[l]` is the hash at level `l`, computed the first time that level is read.
- `std::shared_ptr<Node> parent;`
- `bool preexpanded;` and `std::vector<std::shared_ptr<Node>> cached_succ;` // Successor cache
- `int discover_index, expand_index;` // `-1` until the search sets them

The constructor is:

```cpp
Node(const float *pose_in, const float *intermediate_poses_,
     std::shared_ptr<Node> parent_in, float g_in,
     const float *resolution_, const float *tolerance,
     float division_factor, int timesteps, const float *LCR_,
     int time_direction_ = 1,
     const float *intermediate_controls_ = nullptr,
     const float *intermediate_times_ = nullptr, float time_in = 0.f,
     bool time_is_set = false);
```

The destructor frees `intermediate_poses`, `intermediate_times`, and `intermediate_controls`.

`Node::g` is a cost plus the pose hash. `a->g < b->g` orders by cost, then hash. Comparisons with a bare float (`get_G`, `Omega`) use the cost only. `NodePtrCompare` orders the open set as a min-heap on `f`, then pose hash (`Node::f_before`).

## Example

See the files in `include/` (e.g., `kinematic.h`, `kinodynamic.h`, `simple.h`) for concrete examples of how to implement these interfaces.

## Choosing the environment header (`IGHASTAR_ENV_HEADER`)

`ighastar.cpp` always includes one header named by the compile flag
`IGHASTAR_ENV_HEADER`. Built-in and out-of-tree envs use the same path; there is
no per-env `#elif` ladder. `create_planner` sets the flag from `node_type`
(e.g. `kinodynamic` → `"kinodynamic.h"`). These are compiler flags (`-D...`),
not shell environment variables.

| Macro | Required | Meaning |
|---|---|---|
| `IGHASTAR_ENV_HEADER` | yes | Header to include, as a quoted string, e.g. `"kinodynamic.h"` or `"my_env.h"`. Found on the include path (`-I`). Missing → compile error. Use `env_header_flag("my_env.h")` from `common_utils` to quote it for ninja. |
| `IGHASTAR_RELEASES_GIL` | no | Release Python's GIL for the whole `search` call. Set for `generic_torch` and for out-of-tree envs that never call into Python during search. |

Built-in headers under `Environments/include/`: `simple.h`, `kinematic.h` /
`kinematic_cpu.h`, `kinodynamic.h` / `kinodynamic_cpu.h`, `generic.h`,
`generic_torch.h`, `pusht.h`, `pusht_multi.h`, `pusht_qs_cuda.h`.

An out-of-tree header must provide an `Environment` class with the interface
above. It gets `Node` and `NodePtrCompare` by including `node.h` after
`n_dims`, `n_cont`, `hash_dims`, and `calc_hash`. The generic environments do
that inside `generic_common.h`, which `generic.h` and `generic_torch.h` include.
`generic_common.h` takes dimensions from `N_DIMS`, `N_CONT` and `HASH_DIMS`.
The constructor receives the whole config dict passed to `IGHAStar(config, debug)`.

`create_planner` only builds the built-in `node_type`s, so build an out-of-tree
env yourself:

```python
from pathlib import Path

from ighastar.scripts.common_utils import BASE_DIR, CXX_STD_FLAG, env_header_flag
from torch.utils.cpp_extension import load

src = Path(BASE_DIR) / "src"
kernel = load(
    name="my_planner",
    sources=[str(src / "ighastar.cpp")],
    extra_include_paths=[
        "/path/to/my_project/include",  # where my_env.h lives
        str(src / "Environments" / "include"),  # generic_common.h, if you build on it
        str(src / "utils"),
        str(src),
    ],
    extra_cflags=[
        CXX_STD_FLAG,  # -std=c++20, or -std=c++2a on GCC 9
        "-O3",
        env_header_flag("my_env.h"),
        "-DIGHASTAR_RELEASES_GIL",  # only if the search never calls Python
        "-DN_DIMS=5",
        "-DN_CONT=2",
        "-DHASH_DIMS=5",
    ],
)
planner = kernel.IGHAStar({"experiment_info_default": info, "my_env": my_settings}, False)
```

A compile smoke for an out-of-tree header lives in
`tests/unit/environments/test_external_env.py` (stub header next to it).

Give each distinct build its own `name`: torch caches extensions by name, and IGHA*'s classes are
`py::module_local`, so several builds can be loaded in one process.

## Search progress callback

`IGHAStar.search` and `BiIGHAStar.search` take two optional arguments:

```python
planner.search(start, goal, world, expansion_limit, hysteresis_threshold, ignore_goal_validity,
               progress=fn, progress_every_s=10.0)
```

- `fn(report)` is called at most once every `progress_every_s` seconds, counted from when it was last called
  (`0` reports after every expansion), and once more when the search ends. `report["final"]` is `True` only for that last call. Its numbers match what the
  planner returns afterwards (`get_profiler_info()`, `get_path_list()`): for `IGHAStar` it comes after the
  post-search goal check.
- `fn` only observes. `report` is a dict copied from the search state, and the return value of `fn` is ignored,
  so a search with a callback returns the same path, cost and profiler lists as one without.
- `fn` runs on the search thread, so a slow callback slows the search. In `BiIGHAStar` one of the two search
  threads makes each report, and the final report runs on the caller's thread. Reports are delivered one at a
  time and in order. In a `fast` search, a report that comes due while the previous one is still running is
  skipped.
- `fn` must not call the planner's methods: use the report dict, and read results after `search` returns. In a
  `BiIGHAStar` `fast` search the other thread keeps changing those results while `fn` runs.
- It works whether or not the build sets `IGHASTAR_RELEASES_GIL`: the report takes the GIL itself. An exception
  raised in `fn` ends the search and propagates out of `search`, from either `BiIGHAStar` thread.
- Without `progress`, nothing changes. A negative `progress_every_s` raises `ValueError`.

Report keys:

| Key | Meaning |
|---|---|
| `final` | `True` for the report made when the search ends |
| `elapsed_s` | seconds since `search` started |
| `expansions` | expansions so far (`BiIGHAStar`: both directions) |
| `switches` | level switches so far |
| `best_cost` | cost of the best solution (g + h at the goal region, or g with `solution_cost: g`: see `reached_goal_region`), `None` before the first one. It never increases. |
| `solutions` | number of solutions found (`len(get_path_list())` at the end) |
| `first_solution_expansion` | expansion count when the first solution was found, or `None` |
| `level`, `Q_v`, `inactive_Q_v`, `Seen` | `IGHAStar`: the current level and queue sizes |
| `forward`, `backward` | `BiIGHAStar`: a dict with `level`, `Q_v`, `inactive_Q_v` and `Seen` for each direction |
| `env` | the environment's `progress()` value: `succ_calls` and `successors` for the built-in environments (`BiIGHAStar`: `{"forward": ..., "backward": ...}`). Absent if the environment has no `progress()`. |

`progress()` is described under [Required Methods](#required-methods). Without it, `search` warns when given a
callback. It is called with the GIL held.

---

**Note:**
- All methods and members must match the signatures above for IGHAStar to work correctly.
- You may add additional methods or members as needed for your environment's logic.
- For bidirectional search support, ensure proper handling of `time_direction` in the Node constructor and `Succ` method.

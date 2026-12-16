#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <memory>
#include <exception>
#include <mutex>
#include <optional>
#include <queue>
#include <random>
#include <thread>
#include <torch/extension.h>
#include <tuple>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
// BEGIN ENVIRONMENT
// One header for every env (built-in or out-of-tree). Pass e.g.
// -DIGHASTAR_ENV_HEADER='"kinodynamic.h"' (quotes must survive ninja's shell).
// The header must define Environment, Node, and NodePtrCompare. Out-of-tree
// headers are found via -I. Optionally -DIGHASTAR_RELEASES_GIL if search never
// calls into Python (generic_torch, pure-C++ external envs).
#ifndef IGHASTAR_ENV_HEADER
#error "Need -DIGHASTAR_ENV_HEADER='\"my_env.h\"' (built-in or out-of-tree)"
#endif
#include IGHASTAR_ENV_HEADER
// END ENVIRONMENT
#include <chrono>

#include "utils/config_utils.h"

static float us_since(std::chrono::high_resolution_clock::time_point t0) {
  return std::chrono::duration<float, std::micro>(
             std::chrono::high_resolution_clock::now() - t0)
      .count();
}
#include "utils/sampling_utils.h"
#include "utils/progress.h"
#include "utils/tree_utils.h"
#include "utils/tree_utils.cpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <pybind11/stl.h>
#include "utils/hash_map.h"

using namespace std;

// Adaptive IGHA*: an environment with an adaptive heuristic defines has_adaptive_heuristic() (true when it
// sets f_ada on its successors). Without the method it has none.
template <class E, class = void> struct has_adaptive_heuristic_method : std::false_type {};
template <class E>
struct has_adaptive_heuristic_method<E, std::void_t<decltype(std::declval<const E &>().has_adaptive_heuristic())>>
    : std::true_type {};
template <class E> bool env_has_adaptive_heuristic(const E &env) {
  if constexpr (has_adaptive_heuristic_method<E>::value)
    return env.has_adaptive_heuristic();
  return false;
}

// The best_f stash's order: the lowest f first, or the lowest f_ada first when Adaptive IGHA* pops by f_ada, so a
// preemptive batch takes the vertices the search is about to pop.
struct StashCompare {
  bool by_f_ada = false;
  bool operator()(const std::shared_ptr<Node> &a, const std::shared_ptr<Node> &b) const { // a min-heap
    if (by_f_ada && a->f_ada != b->f_ada)
      return b->f_ada < a->f_ada;
    return b->f_before(*a);
  }
};

class IGHAStar {
public:
  std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>,
                      NodePtrCompare>
      Q_v;
  igha::unordered_set<size_t> Q_v_hash; // set of hashes for quick lookup
  igha::unordered_set<std::shared_ptr<Node>> inactive_Q_v; // inactive_Qv vector
  igha::unordered_set<size_t>
      inactive_Q_v_hash; // set of hashes for quick lookup
  igha::unordered_set<std::shared_ptr<Node>> Seen;
  igha::unordered_set<size_t> Seen_hash;
  std::vector<igha::unordered_map<int, std::shared_ptr<Node>>> V;
  std::vector<igha::unordered_map<int, float>> G;

  bool SUCCESS;
  int next_level, level, expansion_counter, hysteresis;
  int expansion_limit = 0;
  int hysteresis_threshold;
  std::vector<std::shared_ptr<Node>> best_path;
  std::vector<std::vector<std::shared_ptr<Node>>> best_path_list;
  tree_utils::Library trajectory_library;
  float Omega;
  Environment *env;
  bool debug;
  bool run_naive;
  // profiling related variables:
  std::chrono::high_resolution_clock::time_point start_time;
  std::chrono::high_resolution_clock::time_point end_time;
  float successor_time;
  float goal_check_time;
  float overhead_time;
  float g_update_time;
  float level_combine_time = 0;
  float level_resolution_time = 0;
  float level_activate_time = 0;
  float setup_time = 0;
  int switches;
  int Q_v_size;
  int max_level_profile;
  std::vector<int> expansion_list;
  std::vector<int> level_list; // level the search moved to at each switch (parallel to expansion_list)
  int first_goal_level = -1;  // level in force when the first goal was popped, before the switch
  int first_solution_expansion = -1; // expansion_counter when the first solution was found
  progress::Timer progress_timer;    // search(..., progress=fn): see utils/progress.h
  int expanding_level = 0;    // level of the last pop; search() switches once more on the way out
  std::shared_ptr<Node> start_node_saved; // for the post-search goal check in search_adapter
  std::shared_ptr<Node> goal_node_saved;
  std::vector<float> cost_exp_list;
  bool at_least_one_expansion = false;

  // Adaptive IGHA* (Adaptive_IGHAStar.tex), config section adaptive: {rho, rho_first}. Without it AdaQ_v stays
  // empty and the search is IGHA*. With it, VertexTransfer (in bubbleActive) moves each active Q_v vertex with
  // f <= rho * fmin into AdaQ_v, and the search pops AdaQ_v by f_ada = g + h_ada. The environment sets f_ada on each
  // successor (Environments/README.md, Adaptive heuristic). Branch and bound still uses the admissible f.
  // h_ada = h gives IGHA*'s expansions for any rho.
  bool adaptive = false;
  float ada_rho = std::numeric_limits<float>::infinity();
  // rho_first: rho until the first solution (default rho). It changes only between inner searches, so rho is
  // constant within each one (case C4 of the tex): the inner search that finds the first solution ends there.
  float ada_rho_first = ada_rho;
  float ada_rho_now = ada_rho; // set at the start of each inner search
  // Strict orders: f_before ties only on one hash, which the tolerance check keeps out of the queues.
  struct ByFAda {
    bool operator()(const std::shared_ptr<Node> &a, const std::shared_ptr<Node> &b) const {
      if (a->f_ada != b->f_ada)
        return a->f_ada < b->f_ada;
      return a->f_before(*b);
    }
  };
  struct ByF {
    bool operator()(const std::shared_ptr<Node> &a, const std::shared_ptr<Node> &b) const {
      return a->f_before(*b);
    }
  };
  std::set<std::shared_ptr<Node>, ByFAda> AdaQ_v; // active vertices only, popped by f_ada
  std::set<std::shared_ptr<Node>, ByF> AdaQ_v_f;  // the same vertices by f: AdaQ_v.GetMinF()
  igha::unordered_set<size_t> AdaQ_v_hash;

  void adaq_insert(const std::shared_ptr<Node> &v) {
    AdaQ_v.insert(v);
    AdaQ_v_f.insert(v);
    AdaQ_v_hash.insert(v->hash);
  }
  void adaq_erase(const std::shared_ptr<Node> &v) {
    AdaQ_v.erase(v);
    AdaQ_v_f.erase(v);
    AdaQ_v_hash.erase(v->hash);
  }
  void adaq_clear() {
    AdaQ_v.clear();
    AdaQ_v_f.clear();
    AdaQ_v_hash.clear();
  }

  // The queue the search pops: AdaQ_v under Adaptive IGHA*, else Q_v. Read after bubbleActive(), when not empty.
  bool open_empty() const { return adaptive ? AdaQ_v.empty() : Q_v.empty(); }
  std::shared_ptr<Node> open_top() const { return adaptive ? *AdaQ_v.begin() : Q_v.top(); }
  std::shared_ptr<Node> open_pop() {
    std::shared_ptr<Node> v = open_top();
    if (adaptive) {
      adaq_erase(v);
    } else {
      Q_v.pop();
      Q_v_hash.erase(v->hash);
    }
    return v;
  }

  // Preemptive expansion: optionally batch GPU successor calls for several Q_v
  // vertices into a single kernel launch, caching the results until each
  // vertex is popped. Disabled by default.
  // - min_preemptive: gating threshold. A preemptive batch is only launched
  //   once the stash holds at least this many vertices, so batching only
  //   happens when there is enough work to make it worthwhile.
  // - max_preemptive: hardware cap. Once gated on, at most this many vertices
  //   are expanded preemptively in a single launch.
  bool preemptive_enabled = false;
  int min_preemptive = 0;
  int max_preemptive = 0;
  std::deque<std::shared_ptr<Node>> unexpanded_stash;
  long preemptive_expansions = 0;
  // Which stash vertices a preemptive batch takes. Default (fifo): the oldest discovered first. best_f: the lowest
  // f first (f_ada under Adaptive IGHA*), which are the vertices the search is about to pop, and vertices that are
  // not active are dropped (they cannot be popped until they are re-activated). Set with
  // preemptive_expansion: {policy: best_f}.
  bool stash_best_first = false;
  std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>, StashCompare> stash_pq;
  long preemptive_hits = 0; // preemptively expanded vertices the search went on to pop
  long ada_back_transfers = 0; // Adaptive IGHA*: vertices bubbleActive moved from AdaQ_v back to Q_v
  size_t stash_size() const {
    return stash_best_first ? stash_pq.size() : unexpanded_stash.size();
  }
  bool stash_empty() const { return stash_size() == 0; }
  void stash_push(const std::shared_ptr<Node> &n) {
    if (stash_best_first) {
      stash_pq.push(n);
    } else {
      unexpanded_stash.push_back(n);
    }
  }
  std::shared_ptr<Node> stash_pop() {
    std::shared_ptr<Node> n;
    if (stash_best_first) {
      n = stash_pq.top();
      stash_pq.pop();
    } else {
      n = unexpanded_stash.front();
      unexpanded_stash.pop_front();
    }
    return n;
  }
  // Nodes holding preemptively cached successors. Each child keeps its parent
  // alive (`Node::parent`) while the parent keeps the child (`cached_succ`), so
  // a cache that is never consumed is a reference cycle: these are cleared on
  // every reset and on destruction so the cycles are broken.
  std::vector<std::shared_ptr<Node>> preexpanded_nodes;

  // Vertices dropped by branch-and-bound. They leave both queues, so the export
  // cannot see them unless they are kept here. Config key: save_search_tree.
  bool save_pruned_vertices = false;
  std::vector<std::shared_ptr<Node>> pruned;

  // What a solution costs (config key solution_cost, Environments/README.md). f (default): g + h, h being a
  // controller's last leg from the goal region to the goal. g: the goal region is the goal, so a solution costs
  // the path to it. Omega, the best cost, is recorded in the same terms.
  bool solution_cost_g = false;
  float solution_cost(const Node &v) const { return solution_cost_g ? v.g : v.f; }

  // Test hook (tests/unit/planner/test_pruned_vertices_freed.py): with
  // watch_pruned set, each pruned vertex is watched through a weak_ptr, and
  // live_pruned() returns (still alive, watched). A vertex on a recorded path
  // (paths: best_path_list, every solution found) is meant to stay alive, so
  // it is not counted.
  bool watch_pruned = false;
  std::vector<std::weak_ptr<Node>> pruned_watch;
  std::pair<int, int> live_pruned(
      const std::vector<std::vector<std::shared_ptr<Node>>> &paths) const {
    std::unordered_set<const Node *> on_paths;
    for (const auto &path : paths)
      for (const auto &node : path)
        on_paths.insert(node.get());
    int n = 0;
    for (const auto &w : pruned_watch)
      if (auto node = w.lock())
        n += on_paths.count(node.get()) == 0;
    return {n, static_cast<int>(pruned_watch.size())};
  }

  // Drop every preemptive cache (and the stash), breaking the parent <-> child
  // reference cycles of the caches no search consumed.
  void release_preemptive_caches() {
    for (auto &node : preexpanded_nodes) {
      node->cached_succ.clear();
      node->preexpanded = false;
    }
    preexpanded_nodes.clear();
    unexpanded_stash.clear();
    stash_pq = decltype(stash_pq)(StashCompare{adaptive});
  }

  IGHAStar(const py::dict &config, bool debug_ = false,
           int time_direction_ = 1) { // maybe have a debug mode?
    // create environment using config. The guard owns it until the constructor finishes: a config check that
    // throws below skips ~IGHAStar, and the environment (with its Python callbacks) must not leak.
    std::unique_ptr<Environment> env_guard(new Environment(config, time_direction_));
    env = env_guard.get();
    debug = debug_;

    for (const py::dict &section :
         {config, config.contains("experiment_info_default")
                      ? config["experiment_info_default"].cast<py::dict>()
                      : py::dict()}) {
      if (section.contains("save_search_tree")) {
        save_pruned_vertices = section["save_search_tree"].cast<bool>();
      }
      if (section.contains("solution_cost")) {
        const std::string cost = section["solution_cost"].cast<std::string>();
        if (cost != "f" && cost != "g")
          throw std::invalid_argument("solution_cost must be \"f\" or \"g\", got \"" + cost + "\"");
        solution_cost_g = cost == "g";
      }
    }

    // Optional preemptive expansion configuration.
    auto [pe_config, pe_found] =
        config_utils::get_config_dict(config, "preemptive_expansion");
    if (pe_found) {
      preemptive_enabled = pe_config.contains("enabled")
                               ? pe_config["enabled"].cast<bool>()
                               : false;
      max_preemptive = pe_config.contains("max_preemptive")
                           ? pe_config["max_preemptive"].cast<int>()
                           : 0;
      // Gating threshold; defaults to max_preemptive (only batch at full size).
      min_preemptive = pe_config.contains("min_preemptive")
                           ? pe_config["min_preemptive"].cast<int>()
                           : max_preemptive;
      if (pe_config.contains("policy")) {
        const std::string policy = pe_config["policy"].cast<std::string>();
        if (policy == "best_f") {
          stash_best_first = true;
        } else if (policy != "fifo") {
          throw std::invalid_argument(
              "preemptive_expansion.policy must be fifo or best_f, got " +
              policy);
        }
      }
    }
    auto [ada_config, ada_found] = config_utils::get_config_dict(config, "adaptive");
    if (ada_found) {
      adaptive = true;
      if (!env_has_adaptive_heuristic(*env))
        throw std::invalid_argument("adaptive: this environment has no adaptive heuristic (it must define "
                                    "has_adaptive_heuristic() and set f_ada: see Environments/README.md)");
      if (ada_config.contains("rho"))
        ada_rho = ada_config["rho"].cast<float>();
      ada_rho_first = ada_config.contains("rho_first") ? ada_config["rho_first"].cast<float>() : ada_rho;
      if (!(ada_rho >= 1.f)) // also rejects NaN
        throw std::invalid_argument("adaptive.rho must be in [1, inf], got " + std::to_string(ada_rho));
      if (!(ada_rho_first >= 1.f))
        throw std::invalid_argument("adaptive.rho_first must be in [1, inf], got " + std::to_string(ada_rho_first));
      stash_pq = decltype(stash_pq)(StashCompare{true});
      if (solution_cost_g)
        throw std::invalid_argument("solution_cost: Adaptive IGHA* bounds a solution by f = g + h, so it takes "
                                    "solution_cost f");
    }
    if (preemptive_enabled && max_preemptive > 0) {
      // Clamp the gating threshold into [1, max_preemptive].
      if (min_preemptive < 1) {
        min_preemptive = 1;
      }
      if (min_preemptive > max_preemptive) {
        min_preemptive = max_preemptive;
      }
      // Reserve device capacity for the popped vertex plus max_preemptive
      // preemptively-expanded vertices.
      env->ensure_batch_capacity(max_preemptive + 1);
    } else {
      preemptive_enabled = false;
    }
    env_guard.release(); // constructed: ~IGHAStar deletes env from here on
  }

  ~IGHAStar() {
    release_preemptive_caches();
    if (env) {
      delete env;
      env = nullptr;
    }
  }

  void reset() {
    Q_v = std::priority_queue<std::shared_ptr<Node>,
                              std::vector<std::shared_ptr<Node>>,
                              NodePtrCompare>();
    Q_v_hash.clear();
    inactive_Q_v.clear();
    inactive_Q_v_hash.clear();
    adaq_clear();
    Seen.clear();
    Seen_hash.clear();
    V.clear();
    G.clear();
    best_path.clear();
    best_path_list.clear();
    SUCCESS = false;
    expansion_counter = 0;
    next_level = 0;
    level = 0;
    hysteresis = 0;
    Omega = 1e5;
    // profiler reset:
    successor_time = 0;
    goal_check_time = 0;
    overhead_time = 0;
    g_update_time = 0;
    level_combine_time = 0;
    level_resolution_time = 0;
    level_activate_time = 0;
    setup_time = 0;
    Q_v_size = 0;
    switches = 0;
    max_level_profile = 0;
    expansion_list.clear();
    level_list.clear();
    first_goal_level = -1;
    first_solution_expansion = -1;
    expanding_level = 0;
    start_node_saved.reset();
    goal_node_saved.reset();
    tree_utils::reset_library(trajectory_library);
    cost_exp_list.clear();
    // preemptive expansion reset:
    release_preemptive_caches();
    preemptive_expansions = 0;
    preemptive_hits = 0;
    ada_back_transfers = 0;
    at_least_one_expansion = false;
    pruned.clear();
    pruned_watch.clear();
  }

  // activate method for HA*M
  void naive(std::shared_ptr<Node> start_node) {
    Q_v = std::priority_queue<std::shared_ptr<Node>,
                              std::vector<std::shared_ptr<Node>>,
                              NodePtrCompare>();
    Q_v_hash.clear();
    inactive_Q_v.clear();
    inactive_Q_v_hash.clear();
    adaq_clear();
    Seen.clear();
    Seen_hash.clear();
    V[level].clear();
    G[level].clear();
    G[level][start_node->index[level]] = start_node->g;
    V[level][start_node->index[level]] = start_node;
    Q_v.push(start_node);
    Q_v_hash.insert(start_node->hash);
    // Drop any preemptive caches/stash referring to the previous round; the
    // naive baseline restarts from the start node each round.
    release_preemptive_caches();
    start_node->preexpanded = false;
    start_node->cached_succ.clear();
    start_node->expand_index = -1;
  }

  // `warm` (search(..., warmstart=path)): a saved tree bootstraps the search. Its expanded vertices go to Seen and
  // the rest, with the start, to inactive_Q_v, each with f toward this goal (tree_utils::load_warmstart_tree); then
  // G, V and the ranks are built and the vertices activated at level 0, as at a level change. This does not resume
  // the earlier search (its levels, active flags and Omega are not kept); the same goal continues it in effect.
  void initialize(std::shared_ptr<Node> start_node, std::shared_ptr<Node> goal_node = nullptr,
                  const tree_utils::WarmTree *warm = nullptr, bool extra_roots = false) {
    start_node->discover_index = 0;
    start_node->expand_index = -1;
    Q_v.push(start_node);
    Q_v_hash.insert(start_node->hash);
    igha::unordered_map<int, std::shared_ptr<Node>> v;
    v[start_node->index[level]] = start_node;
    V.push_back(v);
    igha::unordered_map<int, float> g;
    g[start_node->index[level]] = start_node->g;
    G.push_back(g);
    if (warm == nullptr)
      return;
#ifdef IGHASTAR_LIBRARY_TIMESTEPS_FROM_EXPORT  // generic: the rollout length make_successors would learn, before a
    if (warm->steps > 0)                        // loaded path is returned or exported without an expansion
      env->timesteps = warm->steps;
#endif
    std::vector<std::shared_ptr<Node>> seen, frontier;
    const bool start_seen =
        tree_utils::load_warmstart_tree(*warm, env, start_node, goal_node, seen, frontier, extra_roots);
    Q_v = std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>, NodePtrCompare>();
    Q_v_hash.clear();
    (start_seen ? seen : frontier).push_back(start_node);
    for (const auto &v : seen) {
      Seen.insert(v);
      Seen_hash.insert(v->hash);
    }
    for (const auto &v : frontier) {
      v->active = false;
      inactive_Q_v.insert(v);
      inactive_Q_v_hash.insert(v->hash);
    }
    next_level = 0;
    change_resolution_g_update();
    Activate();
  }

  void GUpdate(std::shared_ptr<Node> v) {
    // find the lowest resolution level at which the vertex is dominant
    for (int l = 0; l < level; l++) {
      if (v->g < get_G(l, v->index[l])) {
        v->level = l;
        G[l][v->index[l]] = v->g;
        V[l][v->index[l]] = v;
        break;
      }
    }
    // perform the approximate dominance check and freeze existing vertex if it
    // is dominated
    if (G[level].count(v->index[level]) && V[level].count(v->index[level])) {
      std::shared_ptr<Node> v_p = V[level][v->index[level]];

      // Check presence in Q_v via hash
      if (Q_v_hash.count(v_p->hash) && v_p->active == true) {
        v_p->active = false;
      } else if (AdaQ_v_hash.count(v_p->hash)) {
        // AdaQ_v holds active vertices only, so its GetMinF() and top stay exact.
        adaq_erase(v_p);
        v_p->active = false;
        inactive_Q_v.insert(v_p);
        inactive_Q_v_hash.insert(v_p->hash);
      }
    }
    // Update the \hat{g} \hat{v} structures
    G[level][v->index[level]] = v->g;
    V[level][v->index[level]] = v;
  }

  float get_G(int level, int index) {
    if (G[level].count(index)) {
      return G[level][index];
    } else {
      return 1e5;
    }
  }

  // bubble the active nodes to the top of the Q_v while throwing inactive nodes
  // into inactive_Q_v. Under Adaptive IGHA* this is also VertexTransfer.
  void bubbleActive() {
    auto bubble = [&] {
      while (!Q_v.empty() && Q_v.top()->active != true) {
        std::shared_ptr<Node> v = Q_v.top();
        Q_v.pop();
        Q_v_hash.erase(v->hash);
        inactive_Q_v.insert(v);
        inactive_Q_v_hash.insert(v->hash);
      }
    };
    bubble();
    if (!adaptive)
      return;
    // VertexTransfer: fmin is the lowest f of the active vertices in AdaQ_v and Q_v. The test is <=, not <, so
    // the vertex at fmin always moves: AdaQ_v is never empty while Q_v has an active vertex, for any rho >= 1.
    while (!Q_v.empty()) {
      std::shared_ptr<Node> u = Q_v.top();
      const float fmin = AdaQ_v_f.empty() ? u->f : std::min((*AdaQ_v_f.begin())->f, u->f);
      if (!std::isinf(ada_rho_now) && u->f > ada_rho_now * fmin)
        break;
      Q_v.pop();
      Q_v_hash.erase(u->hash);
      adaq_insert(u);
      bubble();
    }
    // The top of AdaQ_v, the next vertex to pop (AdaQ_v pops by f_ada, so a lower f can wait behind it):
    // - f >= Omega: it can not give a better path. inactive_Q_v takes it and combine_Q_v_and_prune prunes it.
    // - f > rho * fmin: it is outside the window, which happens when fmin dropped after it was transferred (a child
    //   below fmin, possible with an inconsistent h). It goes back to Q_v, and VertexTransfer returns it once the
    //   window covers it. The vertex that attains fmin is never moved back. With a consistent h, or rho = inf, this
    //   never happens.
    while (!AdaQ_v.empty()) {
      std::shared_ptr<Node> v = *AdaQ_v.begin();
      if (v->f >= Omega) {
        adaq_erase(v);
        v->active = false;
        inactive_Q_v.insert(v);
        inactive_Q_v_hash.insert(v->hash);
        continue;
      }
      if (!std::isinf(ada_rho_now)) {
        const float fmin = Q_v.empty() ? (*AdaQ_v_f.begin())->f : std::min((*AdaQ_v_f.begin())->f, Q_v.top()->f);
        if (v->f > ada_rho_now * fmin) {
          adaq_erase(v);
          Q_v.push(v);
          Q_v_hash.insert(v->hash);
          ada_back_transfers++;
          continue;
        }
      }
      break;
    }
  }

  std::vector<std::shared_ptr<Node>>
  reconstruct_path(std::shared_ptr<Node> start, std::shared_ptr<Node> goal) {
    std::vector<std::shared_ptr<Node>> path;
    std::shared_ptr<Node> v = goal;
    path.push_back(v);
    while (v->parent != nullptr) {
      v = v->parent;
      path.push_back(v);
    }
    return path;
  }

  bool shift(bool run) {
    // Do not leave a level that still has a vertex to expand until this
    // iteration has expanded one. An empty level must still advance, or the
    // outer loop repeats it forever. run will be true for the first vertex 
    // because we ensure that at least one vertex is active in the Activate() function.
    if (!at_least_one_expansion && run) {
      return true;
    }
    next_level = level + 1;
    if (run) {
      if (open_top()->level == level) {
        run = true;
      } else {
        hysteresis++;
        if (hysteresis > hysteresis_threshold) {
          next_level = open_top()->level;
          hysteresis = 0;
          run = false;
        }
      }
    }
    return run;
  }

  inline void local_g_update(std::shared_ptr<Node> node) {
    if (node->g < get_G(level, node->index[level])) {
      G[level][node->index[level]] = node->g;
      V[level][node->index[level]] = node;
    }
  }

  // Drop a vertex pruned by branch and bound from every V cell that still
  // names it, so the vertex is freed instead of living until reset(). This
  // leaves the search unchanged: V is read only by GUpdate, which clears the
  // active flag of the named vertex, and a pruned vertex is already inactive
  // and in no queue, so nothing can activate it again. Only levels whose
  // index the vertex has computed are visited; computing a new one can throw.
  void release_from_V(const std::shared_ptr<Node> &node) {
    const size_t levels = std::min(V.size(), node->index.v.size());
    for (size_t l = 0; l < levels; l++) {
      auto it = V[l].find(static_cast<int>(node->index.v[l]));
      if (it != V[l].end() && it->second == node)
        V[l].erase(it);
    }
  }

  // released, if given, receives every vertex pruned here, so that a caller
  // holding its own references (BiIGHAStar's LCR tables) can drop them too.
  void combine_Q_v_and_prune(
      std::vector<std::shared_ptr<Node>> *released = nullptr) {
    auto level_t0 = std::chrono::high_resolution_clock::now();
    std::vector<std::shared_ptr<Node>> pruned_here;
    auto prune = [&](const std::shared_ptr<Node> &node) {
      release_from_V(node);
      pruned_here.push_back(node);
      if (released)
        released->push_back(node);
      if (save_pruned_vertices)
        pruned.push_back(node);
      if (watch_pruned)
        pruned_watch.push_back(node);
    };
    // combine Q_v and inactive_Q_v
    igha::unordered_set<std::shared_ptr<Node>> new_inactive_Q_v;
    igha::unordered_set<size_t> new_inactive_Q_v_hash;
    for (const std::shared_ptr<Node> &node : AdaQ_v) {
      node->active = false;
      if (node->f < Omega) {
        new_inactive_Q_v.insert(node);
        new_inactive_Q_v_hash.insert(node->hash);
      } else {
        prune(node);
      }
    }
    adaq_clear();
    // this step "empties" the Q_v, so everything is now only in the inactive
    // set.
    while (!Q_v.empty()) {
      std::shared_ptr<Node> node = Q_v.top();
      Q_v.pop();
      Q_v_hash.erase(node->hash); // always remember to erase the hash!
      node->active = false;
      if (node->f < Omega) {
        new_inactive_Q_v.insert(node);
        new_inactive_Q_v_hash.insert(node->hash);
      } else {
        prune(node);
      }
    }
    for (std::shared_ptr<Node> node : inactive_Q_v) {
      if (node->f < Omega) {
        // put it into new_inactive_Q_v and new inactive_Q_v_hash
        new_inactive_Q_v.insert(node);
        new_inactive_Q_v_hash.insert(node->hash);
      } else {
        prune(node);
      }
    }
    // now delete the old inactive_Q_v and inactive_Q_v_hash
    inactive_Q_v.clear();
    inactive_Q_v_hash.clear();
    inactive_Q_v = new_inactive_Q_v;
    inactive_Q_v_hash = new_inactive_Q_v_hash;
    release_from_preemption(pruned_here);
    level_combine_time += us_since(level_t0);
  }

  // Preemption also holds pruned vertices: the stash, preexpanded_nodes, and
  // the parent <-> child cycle of an unused cached_succ. Drop all three so the
  // vertices are freed, as release_from_V does for V. This leaves the search
  // unchanged (admissible heuristic): a child c of a pruned u has
  // f_c >= f_u >= Omega on any path that reaches the goal, so the post-search
  // pass would skip it too.
  void release_from_preemption(const std::vector<std::shared_ptr<Node>> &gone_nodes) {
    if (!preemptive_enabled || gone_nodes.empty())
      return;
    igha::unordered_set<const Node *> gone;
    for (const auto &node : gone_nodes) {
      gone.insert(node.get());
      node->cached_succ.clear(); // breaks the cycle: the children are freed
      node->preexpanded = false;
    }
    auto is_gone = [&](const std::shared_ptr<Node> &n) {
      return gone.count(n.get()) > 0;
    };
    preexpanded_nodes.erase(std::remove_if(preexpanded_nodes.begin(),
                                           preexpanded_nodes.end(), is_gone),
                            preexpanded_nodes.end());
    unexpanded_stash.erase(std::remove_if(unexpanded_stash.begin(),
                                          unexpanded_stash.end(), is_gone),
                           unexpanded_stash.end());
    if (stash_best_first) {
      std::vector<std::shared_ptr<Node>> keep;
      while (!stash_pq.empty()) {
        if (!is_gone(stash_pq.top()))
          keep.push_back(stash_pq.top());
        stash_pq.pop();
      }
      for (auto &n : keep)
        stash_pq.push(n);
    }
  }

  void change_resolution_g_update() {
    auto level_t0 = std::chrono::high_resolution_clock::now();
    level = next_level;

    // // Extend G and V if new level hasn't been seen yet
    if (G.size() <= level) {
      G.emplace_back(); // igha::unordered_map<int, float>
      V.emplace_back(); // igha::unordered_map<int, std::shared_ptr<Node>>
      // reserve 100000 for both:
      G[level].reserve(100000); // consider pre-reserving this memeory at the
                                // beginning of the search.
      V[level].reserve(100000);
    }

    for (std::shared_ptr<Node> node : Seen) {
      // project Seen nodes to the new resolution
      local_g_update(node);
    }
    // find rank of all nodes in Q_v
    igha::unordered_map<int, std::vector<std::shared_ptr<Node>>> grid_cells;
    for (std::shared_ptr<Node> node : inactive_Q_v) {
      grid_cells[node->index[level]].push_back(node);
      // project Q_v nodes to the new resolution
      local_g_update(node);
    }

    for (auto &[idx, nodes] : grid_cells) {
      std::sort(nodes.begin(), nodes.end(),
                [](std::shared_ptr<Node> a, std::shared_ptr<Node> b) {
                  return a->g < b->g;
                });

      for (int i = 0; i < nodes.size(); i++) {
        nodes[i]->rank = i;
      }
    }
    level_resolution_time += us_since(level_t0);
  }

  void Activate() {
    auto level_t0 = std::chrono::high_resolution_clock::now();
    // for performance reasons, we are branching-bounding the nodes in the
    // activate method.
    std::vector<std::shared_ptr<Node>> unsorted_Q_v;
    bool at_least_one_active = false;
    for (auto it = inactive_Q_v.begin(); it != inactive_Q_v.end();) {
      std::shared_ptr<Node> node = *it;
      node->level = level;
      if (node->rank == 0 && node->g <= get_G(level, node->index[level])) {
        node->active = true;
        at_least_one_active = true;
        unsorted_Q_v.push_back(node);
        Q_v_hash.insert(node->hash);
        it = inactive_Q_v.erase(it); // erase returns the next valid iterator
        inactive_Q_v_hash.erase(node->hash);
        G[level][node->index[level]] = node->g;
        V[level][node->index[level]] = node;
      } else {
        ++it; // move to the next element
      }
    }
    // An empty inactive set is a finished frontier. Inactive vertices that all
    // fail the rank check leave the next iteration with nothing to expand.
    if (!at_least_one_active && !inactive_Q_v.empty()) {
      std::cerr << "Activate: 0 vertices activated at level " << level
                << " with " << inactive_Q_v.size() << " inactive\n";
    }
    // // sort the Q_v based on f value
    std::make_heap(unsorted_Q_v.begin(), unsorted_Q_v.end(),
                   NodePtrCompare{}); // make a sorted heap from unsorted_Q_v
    // // set the Q_v to the sorted heap
    Q_v =
        std::priority_queue<std::shared_ptr<Node>,
                            std::vector<std::shared_ptr<Node>>, NodePtrCompare>(
            NodePtrCompare{}, std::move(unsorted_Q_v));
    level_activate_time += us_since(level_t0);
  }

  // Run the tolerance + approximate-dominance check on a freshly retrieved
  // successor list and route each survivor into Q_v (active) or inactive_Q_v.
  // When preemptive expansion is enabled, every newly discovered vertex is also
  // appended to the unexpanded_stash so it can be preemptively expanded later.
  void process_successors(std::shared_ptr<Node> v,
                          std::vector<std::shared_ptr<Node>> &neighbors) {
    (void)v;
    for (auto &neighbor : neighbors) {
      // tolerance check is useful in practice to eliminate vertices that
      // are too close to be practically distinguishable (closer than map
      // resolution) you can disable this by setting the tolerance to a very
      // small value (1e-5), but it is not recommended.
      bool tolerance_check = Q_v_hash.count(neighbor->hash) == 0 &&
                             Seen_hash.count(neighbor->hash) == 0 &&
                             inactive_Q_v_hash.count(neighbor->hash) == 0 &&
                             (!adaptive || AdaQ_v_hash.count(neighbor->hash) == 0);
      // Adding E-graph extension:
      // check if the neighbor has an expand_idx > -1 -- if so, it has already been expanded and we don't need to expand it again
      // we can add it to the Seen set and just do a goal test right here, emit path if it satisfies goal, and update Omega
      if (neighbor->expand_index > -1) {
        // A library vertex is considered even when its hash is already in the
        // search. The copied suffix is a different path to that state.
        // add neighbor to the Seen set and Seen_hash set
        Seen.insert(neighbor);
        Seen_hash.insert(neighbor->hash);
        if (goal_node_saved &&
            env->reached_goal_region(neighbor, goal_node_saved) &&
            solution_cost(*neighbor) < Omega) {
          if (first_goal_level < 0)
            first_goal_level = expanding_level;
          if (first_solution_expansion < 0)
            first_solution_expansion = expansion_counter;
          SUCCESS = true;
          if (debug) {
            std::cout << "expansions: " << expansion_counter
                      << " cost: " << solution_cost(*neighbor) << std::endl;
          }
          best_path = reconstruct_path(neighbor, neighbor);
          Omega = solution_cost(*neighbor);
          best_path_list.push_back(best_path);
        }
      }
      else {
        // tolerance check:
        if (tolerance_check) {
          neighbor->discover_index = expansion_counter;
          // approximate dominance check:
          if (neighbor->g < get_G(level, neighbor->index[level])) {
            GUpdate(neighbor);
            neighbor->active = true;
            Q_v.push(neighbor);
            Q_v_hash.insert(neighbor->hash);
          } else {
            neighbor->active = false;
            inactive_Q_v.insert(neighbor);
            inactive_Q_v_hash.insert(neighbor->hash);
          }
          if (preemptive_enabled) {
            // Both active and inactive newly-discovered vertices are eligible for
            // preemptive expansion in a later iteration.
            stash_push(neighbor);
          }
        }
      }
    }
  }

  // Returns the successors of v while opportunistically expanding up to
  // max_preemptive stash vertices in the same GPU kernel launch. If v was
  // already preemptively expanded its successors are served from cache (no GPU
  // work for v); otherwise v is expanded live as part of the batch. The
  // preemptive batch is only launched once the stash holds at least
  // min_preemptive vertices (so batching only happens when it is worthwhile),
  // and is then capped at max_preemptive vertices (the hardware limit).
  std::vector<std::shared_ptr<Node>>
  expand_with_preemption(std::shared_ptr<Node> v,
                         std::shared_ptr<Node> goal_node) {
    bool v_needs_expand = !v->preexpanded;
    // Only spend a batched GPU launch on preemptive work once the stash has
    // accumulated at least min_preemptive vertices. Doing a preemptive batch
    // with only a handful of nodes would underutilize the GPU, so below that
    // threshold we defer: a cache hit returns immediately with no GPU work, and
    // a cache miss expands only v.
    bool do_preempt = static_cast<int>(stash_size()) >= min_preemptive;

    if (!v_needs_expand && !do_preempt) {
      // Cache hit while the stash is still filling: serve the cached successors
      // immediately without launching the GPU.
      std::vector<std::shared_ptr<Node>> v_successors =
          std::move(v->cached_succ);
      v->cached_succ.clear();
      preemptive_hits++;
      return v_successors;
    }

    std::vector<std::shared_ptr<Node>> batch;
    std::vector<std::shared_ptr<Node>> preempt_nodes;
    if (v_needs_expand) {
      batch.push_back(v);
    }
    // Gather up to max_preemptive not-yet-expanded vertices from the stash, but
    // only when the stash is full enough to make a batched launch worthwhile.
    while (do_preempt &&
           static_cast<int>(preempt_nodes.size()) < max_preemptive &&
           !stash_empty()) {
      std::shared_ptr<Node> p = stash_pop();
      // Skip: v (already handled above), already-expanded vertices, and
      // vertices no longer promising (would be pruned anyway). Best-first
      // also skips inactive vertices: the search cannot pop them yet.
      if (p == v || p->preexpanded || p->f >= Omega ||
          (stash_best_first && !p->active)) {
        continue;
      }
      preempt_nodes.push_back(p);
      batch.push_back(p);
    }

    // Best-first drops vertices it cannot use, so the gate above (which counts the whole stash) can leave a
    // batch smaller than min_preemptive. A batch that small would underutilize the GPU: put the vertices back and
    // expand only v this time.
    if (stash_best_first && !preempt_nodes.empty() &&
        static_cast<int>(preempt_nodes.size()) < min_preemptive) {
      for (auto &p : preempt_nodes) {
        stash_pq.push(p);
      }
      batch.resize(v_needs_expand ? 1 : 0);
      preempt_nodes.clear();
    }

    std::vector<std::shared_ptr<Node>> v_successors;
    if (!batch.empty()) {
      std::vector<std::vector<std::shared_ptr<Node>>> results =
          env->Succ_batched(batch, goal_node);
      int idx = 0;
      if (v_needs_expand) {
        v_successors = std::move(results[idx]);
        // v has been popped already, so we don't cache its successors; just
        // flag it so any stale stash copy is skipped.
        v->preexpanded = true;
        idx++;
      }
      for (auto &p : preempt_nodes) {
        p->cached_succ = std::move(results[idx]);
        p->preexpanded = true;
        preexpanded_nodes.push_back(p);
        idx++;
        preemptive_expansions++;
      }
    }
    if (!v_needs_expand) {
      // Cache hit: consume and release the cached successors.
      v_successors = std::move(v->cached_succ);
      v->cached_succ.clear();
      preemptive_hits++;
    }
    return v_successors;
  }

  // function to do hybrid A* search and return a path as a tensor I guess:
  void search(float *start, float *goal, int expansion_limit_,
              int hysteresis_threshold_, bool ignore_goal_validity,
              const tree_utils::WarmTree *warm = nullptr) {
    reset();
    auto setup_t0 = std::chrono::high_resolution_clock::now();
    expansion_limit = expansion_limit_;
    if (hysteresis_threshold_ >= 0) {
      hysteresis_threshold = hysteresis_threshold_;
      run_naive = false;
    } else {
      run_naive = true;
      hysteresis_threshold = expansion_limit + 1;
    }

    bool valid[2] = {true, true};
    env->check_validity(start, goal, valid);
    // check start goal validity:
    if (debug) {
      std::cout << "Start node validity: " << valid[0] << std::endl;
      std::cout << "Goal node validity: " << valid[1] << std::endl;
    }
    if (!valid[0]) {
      std::cout << "Start node is not valid" << std::endl;
      return;
    }
    if (!ignore_goal_validity) {
      if (!valid[1]) {
        std::cout << "Goal node is not valid" << std::endl;
        return;
      }
    }
    std::shared_ptr<Node> start_node = env->create_Node(start);
    std::shared_ptr<Node> goal_node = env->create_Node(goal);
    start_node_saved = start_node;
    goal_node_saved = goal_node;
    tree_utils::select_trajectories(trajectory_library, env, start, goal);
    start_node->f = env->heuristic(start_node->pose, goal_node->pose);
    start_node->f_ada = start_node->f; // the start is alone in AdaQ_v: its f_ada orders nothing

    initialize(start_node, goal_node, warm);
    setup_time += us_since(setup_t0);

    // main search loop:
    bool goal_reached = false;

    while (expansion_counter < expansion_limit &&
           (!Q_v.empty() or !inactive_Q_v.empty())) { // AdaQ_v is empty here: combine_Q_v_and_prune drains it
      int inactive_insertions = 0;
      at_least_one_expansion = false;
      ada_rho_now = SUCCESS ? ada_rho : ada_rho_first;
      while (expansion_counter < expansion_limit) {
        // inner time measurement:
        start_time = std::chrono::high_resolution_clock::now();
        bubbleActive(); // and VertexTransfer under Adaptive IGHA*
        bool run =
            !open_empty() && open_top()->active == true && open_top()->f < Omega;
        bool shift_run = shift(run); // update next candidate resolution and
                                     // whether we should continue running
        // Stop before the pop. shift can refuse the vertex that would change
        // resolution; popping it first left it in Seen and unexpanded.
        if (!run || !shift_run) {
          break;
        }

        expanding_level = level;
        std::shared_ptr<Node> v = open_pop();
        Seen.insert(v);
        Seen_hash.insert(v->hash);

        goal_reached = env->reached_goal_region(v, goal_node);

        if (goal_reached) {
          // The switch below this loop moves to the next level at this same
          // expansion count. Keep the level that actually found the goal.
          if (first_goal_level < 0)
            first_goal_level = level;
          if (first_solution_expansion < 0)
            first_solution_expansion = expansion_counter;
          SUCCESS = true;
          if (debug) {
            std::cout << "expansions: " << expansion_counter
                      << " cost: " << solution_cost(*v) << std::endl;
          }
          best_path = reconstruct_path(start_node, v);
          Omega = solution_cost(*v);
          best_path_list.push_back(best_path);
          goal_reached =
              false; // set flag to false to continue searching for better paths
          // Adaptive IGHA* keeps popping AdaQ_v while it holds a vertex with f < the new Omega. When it holds
          // none, Q_v holds none either (fmin is in AdaQ_v), and the break matches IGHA*. When rho is about to
          // change (the first solution, rho_first != rho), the inner search ends here instead.
          if (adaptive && ada_rho_now == ada_rho) {
            bubbleActive();
            if (!AdaQ_v.empty())
              continue;
          }
          break;
        }
        // profiling:
        end_time = std::chrono::high_resolution_clock::now();
        goal_check_time +=
            std::chrono::duration<float, std::micro>(end_time - start_time)
                .count();

        start_time = std::chrono::high_resolution_clock::now();
        std::vector<std::shared_ptr<Node>> neighbors;
        if (preemptive_enabled) {
          neighbors = expand_with_preemption(v, goal_node);
        } else {
          neighbors = env->Succ(v, goal_node);
        }
        end_time = std::chrono::high_resolution_clock::now();
        successor_time +=
            std::chrono::duration<float, std::micro>(end_time - start_time)
                .count();

        expansion_counter++;
        v->expand_index = expansion_counter;
        at_least_one_expansion = true;

        start_time = std::chrono::high_resolution_clock::now();
        // get successors:
        // Adding E-graph extension.
        // Step 1: get the TrajSet from Trajlib that satisfies the nearmeet between v and some traj from the trajectory library
        // Here, we use the env->solve_2pBVP(pairs, connection_valid, trajectories) to find all the trajectories from traj set which have 
        // at least 1 vertex satisfying the nearmeet. 
        // within this function, once you find the nearmeeting vertex from a trajectory, the set of vertices you return for that trajectory
        // is the nearmeeting one, and every child (you don't return the parent vertices since we can't go backwards in time)
        // importantly, you are not modifying the original set of trajectories; you are simply returning a new set
        // otherwise we will end up pruning the trajlib itself, and end up with an empty trajlib.
        // Note that can use the same trajlib for multiple search queries; as a result, there needs to be a "reset" function that we can
        // call at the beginning of a fresh search query -- this prevents needing to reload the same trajlib for each search query.
        // step 2 is removing the nearmeet vertices from the trajlib -- this does not mean actual removal, just marking of the trajectories as 
        // "used" -- this may be done in a multiprocessing manner. At the reset call, we should reset the trajlib to its original state -- we can use multiprocessing to reset the trajlib in a parallel manner
        // step 2 is not necessarily done in ighastar.cpp -- this can be done within the same function that finds the nearmeeting vertices
        //  -- this function should return the nearmeeting vertices and the trajectories that were used to find them.
        // we then add those nearmeeting vertices to the neighbors list. 
        // we can use the expand_idx to specify whether something has been expanded or not -- every vertex "on the trajectory" (not the child vertices)
        // is marked expanded using the expand_idx.
        // we goal test all vertices that have an expand_idx > -1 from the neighbors list; v is NOT going to be in the neighbors list
        if (!trajectory_library.trajs.empty()) {
          auto extra = tree_utils::attach_nearmeets(trajectory_library, v,
                                                    goal_node, env);
          neighbors.insert(neighbors.end(), extra.begin(), extra.end());
        }
        process_successors(v, neighbors);
        end_time = std::chrono::high_resolution_clock::now();
        g_update_time +=
            std::chrono::duration<float, std::micro>(end_time - start_time)
                .count();
        cost_exp_list.push_back(Omega);
        if (progress_timer.due())
          report_progress(false);
      }
      start_time = std::chrono::high_resolution_clock::now();
      combine_Q_v_and_prune();      // puts inactive_Q_v into Q_v
      change_resolution_g_update(); // updates G and V
      Activate();                   // activates the nodes in Q_v
      end_time = std::chrono::high_resolution_clock::now();

      // overhead_time += std::chrono::duration<float, std::micro>(end_time -
      // start_time).count();
      overhead_time +=
          std::chrono::duration<float, std::micro>(end_time - start_time)
              .count() /
          (Q_v.size() + inactive_Q_v.size() + Seen.size());
      Q_v_size += Q_v.size();
      switches++;
      expansion_list.push_back(expansion_counter);
      level_list.push_back(level);
      if (Q_v.empty() && inactive_Q_v.empty()) {
        cost_exp_list.push_back(Omega);
        break;
      }
      if (run_naive) {
        naive(start_node);
      }
      max_level_profile = std::max(max_level_profile, level);
      if (debug) {
        std::printf("Expansions: %d, level %d, Q_v: %d, Seen: %d \n",
                    expansion_counter, level, int(Q_v.size()),
                    int(Seen.size()));
        std::cout << "Size of inactive_Q_v: " << inactive_Q_v.size()
                  << " inactive insertions: " << inactive_insertions
                  << std::endl;
      }
    }
    // The expansion limit can stop an inner loop with vertices in AdaQ_v. The post-search pass, the tree export
    // and get_profiler_info read Q_v: give them back.
    for (const std::shared_ptr<Node> &v : AdaQ_v) {
      Q_v.push(v);
      Q_v_hash.insert(v->hash);
    }
    adaq_clear();
  }

  // One progress report. The dict is a copy: the callback cannot change the
  // search, and its return value is ignored.
  void report_progress(bool final) {
    progress_timer.report(final, [&](py::dict &d) {
      d["final"] = final;
      d["elapsed_s"] = progress_timer.elapsed_s();
      d["expansions"] = expansion_counter;
      d["level"] = level;
      d["switches"] = switches;
      d["best_cost"] = SUCCESS ? py::cast(Omega) : py::none();
      d["solutions"] = best_path_list.size();
      d["first_solution_expansion"] = first_solution_expansion >= 0
                                          ? py::cast(first_solution_expansion)
                                          : py::none();
      d["Q_v"] = Q_v.size();
      d["AdaQ_v"] = AdaQ_v.size();
      d["inactive_Q_v"] = inactive_Q_v.size();
      d["Seen"] = Seen.size();
      progress::add_env(d, "env", env);
    });
  }

  bool search_adapter(torch::Tensor start_tensor, torch::Tensor goal_tensor,
                      torch::Tensor world_tensor, int expansion_limit,
                      int hysteresis_threshold,
                      bool ignore_goal_validity = false,
                      const py::object &progress = py::none(),
                      double progress_every_s = 10.0,
                      const std::optional<std::string> &warmstart = std::nullopt) {
    std::optional<tree_utils::WarmTree> warm;
    if (warmstart)
      warm = tree_utils::read_warmstart_tree(*warmstart, env->timesteps);
    progress_timer.start(progress, progress_every_s);
    progress::Scope progress_scope{progress_timer};
    if (progress_timer.on())
      progress::warn_if_no_env_progress<Environment>();
    const bool ok = search_and_check(start_tensor, goal_tensor, world_tensor,
                                     expansion_limit, hysteresis_threshold,
                                     ignore_goal_validity, warm ? &*warm : nullptr);
    // After the post-search pass, so the last report matches what is returned.
    if (progress_timer.on())
      report_progress(true);
    return ok;
  }

  // search, then the post-search goal check.
  bool search_and_check(torch::Tensor start_tensor, torch::Tensor goal_tensor,
                        torch::Tensor world_tensor, int expansion_limit,
                        int hysteresis_threshold, bool ignore_goal_validity,
                        const tree_utils::WarmTree *warm = nullptr) {
    auto world_t0 = std::chrono::high_resolution_clock::now();
    env->set_world(world_tensor);
    float world_us = us_since(world_t0);
    auto start = start_tensor.contiguous().data_ptr<float>();
    auto goal = goal_tensor.contiguous().data_ptr<float>();
    search(start, goal, expansion_limit, hysteresis_threshold,
           ignore_goal_validity, warm);
    setup_time += world_us;
    if (debug) {
      std::cout << "Search finished" << expansion_counter << std::endl;
    }
    // before returning, we should check vertices in Q_v (active, inactive, and preemptively expanded)
    // for the goal test.
    // first, insert all the preemptive vertices into Q_v
    // second, insert all the inactive vertices into Q_v
    // since Q_v is supposed to remain sorted, we should now end up with a sorted list of vertices to check
    // we now keep popping from Q_v and goal checking, updating the best cost and emitting the path 
    // until the best cost exceeds the f value of the best vertex in Q_v
    
    //step 1: insert all the preemptive vertices into Q_v
    // Also, we only need to run this pass if Q_v.f < Omega, so we can avoid the queue insertion if its not the
    // Inactive vertices are not in Q_v, and one of them can have a smaller f
    // than Q_v.top(). An empty Q_v has no top().
    bool any_below = !Q_v.empty() && Q_v.top()->f < Omega;
    if (!any_below) {
      for (const auto &v : inactive_Q_v) {
        if (v->f < Omega) {
          any_below = true;
          break;
        }
      }
    }
    // A child in cached_succ has not been queued. Its f can be below Omega
    // even when every queued vertex is not, because the heuristic can drop
    // on the step into the goal.
    if (!any_below) {
      for (const auto &v : preexpanded_nodes) {
        for (const auto &child : v->cached_succ) {
          if (child->f < Omega && Seen_hash.count(child->hash) == 0 &&
              Q_v_hash.count(child->hash) == 0 &&
              inactive_Q_v_hash.count(child->hash) == 0) {
            any_below = true;
            break;
          }
        }
        if (any_below)
          break;
      }
    }
    if (!any_below)
      return SUCCESS;

    // preexpanded_nodes holds the parents. The children sit in cached_succ and
    // have not been through process_successors. push() keeps the heap ordered.
    for (auto v : preexpanded_nodes) {
      for (auto &child : v->cached_succ) {
        if (Seen_hash.count(child->hash) || Q_v_hash.count(child->hash) ||
            inactive_Q_v_hash.count(child->hash))
          continue;
        if (child->f >= Omega)
          continue;
        Q_v.push(child);
        Q_v_hash.insert(child->hash);
      }
    }
    //step 2: insert all the inactive vertices into Q_v
    for (auto v : inactive_Q_v) {
      if (Q_v_hash.count(v->hash))
        continue;
      Q_v.push(v);
      Q_v_hash.insert(v->hash);
    }
    //step 3: keep popping from Q_v until the best cost exceeds the f value of the best vertex in Q_v
    // Q_v is a min-heap on f, so top() is the best vertex. Pop while that f is
    // still below Omega; the first vertex with f >= Omega cannot improve it.
    bool goal_reached = false;
    while (!Q_v.empty() && goal_node_saved && Q_v.top()->f < Omega) {
      std::shared_ptr<Node> v = Q_v.top();
      Q_v.pop();
      Q_v_hash.erase(v->hash);
      Seen.insert(v);
      Seen_hash.insert(v->hash);
      goal_reached = env->reached_goal_region(v, goal_node_saved);
      if (goal_reached) {
        // The switch below this loop moves to the next level at this same
        // expansion count. Keep the level that actually found the goal.
        if (first_goal_level < 0)
          first_goal_level = expanding_level;
        if (first_solution_expansion < 0)
          first_solution_expansion = expansion_counter;
        SUCCESS = true;
        if (debug) {
          std::cout << "(post search) expansions: " << expansion_counter
                    << " cost: " << solution_cost(*v) << std::endl;
        }
        best_path = reconstruct_path(start_node_saved, v);
        Omega = solution_cost(*v);
        best_path_list.push_back(best_path);
        goal_reached =
            false; // set flag to false to continue searching for better paths
      }
    }
    // The pop loop records Omega on the next expansion. This pass has none,
    // so the curve would otherwise stay at 1e5 after a path was returned.
    if (SUCCESS && (cost_exp_list.empty() || cost_exp_list.back() > Omega))
      cost_exp_list.push_back(Omega);

    return SUCCESS;
  }


  // Batch of states, one world tensor. Same check_validity_batched the env
  // already implements. Used by problem sampling.
  torch::Tensor check_validity_batched_adapter(torch::Tensor states,
                                              torch::Tensor world) {
    env->set_world(world);
    auto s = states.to(torch::kCPU).to(torch::kFloat32).contiguous();
    if (s.dim() != 2 || s.size(1) != n_dims) {
      throw std::runtime_error("states must have shape [B, n_dims]");
    }
    const int B = static_cast<int>(s.size(0));
    std::vector<float *> ptrs(B);
    float *data = s.data_ptr<float>();
    for (int i = 0; i < B; i++)
      ptrs[i] = data + static_cast<size_t>(i) * n_dims;
    std::vector<bool> results;
    env->check_validity_batched(ptrs, results);
    auto out = torch::empty(
        {B}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
    auto *o = out.data_ptr<bool>();
    for (int i = 0; i < B; i++)
      o[i] = results[i];
    return out;
  }

  // A warm-started path can hold loaded vertices saved without edge states (a farm file): rebuild them here, for the
  // returned path only (IGHASTAR_REPLAY_EDGE). A vertex that cannot be rebuilt (no environment replay, or no saved
  // control, as in a PUSHT_SKIP_EDGES file) makes this throw: the trajectory would silently miss that edge. An
  // environment that exports paths from vertex endpoints (IGHASTAR_PATHS_FROM_NODES, e.g. simple) needs no edges.
  const std::vector<std::shared_ptr<Node>> &with_edges(const std::vector<std::shared_ptr<Node>> &path) {
#ifdef IGHASTAR_REPLAY_EDGE
    for (const auto &node : path)
      IGHASTAR_REPLAY_EDGE(env, *node);
#endif
#ifndef IGHASTAR_PATHS_FROM_NODES
    for (const auto &node : path)
      if (node->loaded_without_edges && node->intermediate_poses == nullptr)
        throw std::runtime_error(
            "the path goes through warm-start vertices saved without edge states, and this environment cannot "
            "replay them (no saved control, e.g. a PUSHT_SKIP_EDGES file, or no IGHASTAR_REPLAY_EDGE): save the tree "
            "without PUSHT_SKIP_EDGES to get paths through it");
#endif
    return path;
  }

  std::vector<torch::Tensor> get_path_list() {
    std::vector<torch::Tensor> path_list;
    for (int i = 0; i < best_path_list.size(); i++) {
      auto path_tensor =
          env->convert_node_list_to_path_tensor(with_edges(best_path_list[i]));
      path_list.push_back(path_tensor);
    }
    return path_list;
  }
  // get only the best path:
  torch::Tensor get_best_path() {
    auto path_tensor = env->convert_node_list_to_path_tensor(with_edges(best_path));
    return path_tensor;
  }

  std::tuple<torch::Tensor, torch::Tensor> get_best_path_with_controls() {
    return {env->convert_node_list_to_path_tensor(with_edges(best_path)),
            env->convert_node_list_to_controls_tensor(best_path)};
  }

  // get the profiler info, I want to get the averages for timing, Q_v size, and
  // number of switches:
  std::tuple<float, float, float, float, int, int, int, int, std::vector<int>,
             std::vector<float>>
  get_profiler_info() {
    float avg_successor_time = expansion_counter > 0 ? successor_time / expansion_counter : 0;
    float avg_goal_check_time = expansion_counter > 0 ? goal_check_time / expansion_counter : 0;
    float avg_overhead_time = switches > 0 ? overhead_time / switches : 0;
    float avg_g_update_time = expansion_counter > 0 ? g_update_time / expansion_counter : 0;
    return std::make_tuple(avg_successor_time, avg_goal_check_time,
                           avg_overhead_time, avg_g_update_time, switches,
                           max_level_profile, Q_v_size, expansion_counter,
                           expansion_list, cost_exp_list);
  }

  // Extra per-expansion timers in microseconds. get_profiler_info keeps its
  // fixed 10-tuple so existing callers still unpack it.
  py::dict get_time_breakdown() {
    float n = expansion_counter > 0 ? expansion_counter : 1;
    py::dict d;
    d["level_combine"] = level_combine_time / n;
    d["level_resolution"] = level_resolution_time / n;
    d["level_activate"] = level_activate_time / n;
    d["setup"] = setup_time / n;
    return d;
  }

  // Number of vertices expanded preemptively (cached) during the last search.
  long get_preemptive_expansions() { return preemptive_expansions; }
  long get_preemptive_hits() { return preemptive_hits; }
  long get_adaptive_back_transfers() { return ada_back_transfers; }
  std::vector<int> get_level_history() { return level_list; }
  int get_first_goal_level() const { return first_goal_level; }

  // Flat snapshot of the containers still alive after search().
  // export_search_tree's shortcut: preemptive caches are not exported. Say so once when there are some.
  void warn_unexported_caches() const {
    static bool warned = false;
    if (warned || !preemptive_enabled || preexpanded_nodes.empty())
      return;
    warned = true;
    std::cerr << "[ighastar] get_search_tree: preemptively expanded vertices are exported as open and their cached "
                 "children are left out (export_search_tree)\n";
  }

  std::shared_ptr<tree_utils::SearchTree> get_search_tree() {
    warn_unexported_caches();
    return tree_utils::export_search_tree(
        Seen, Q_v, inactive_Q_v, pruned, best_path_list, best_path, Omega,
        env->timesteps, expansion_counter, expansion_limit, SUCCESS);
  }
};

class BiIGHAStar {
public:
  IGHAStar *forward_search;
  IGHAStar *backward_search;
  bool debug;

  // Shared state protected by mutex
  std::mutex state_mutex;
  std::atomic<float> shared_Omega{1e5f};
  std::atomic<int> total_expansions{0};
  std::atomic<bool> search_complete{false};
  std::atomic<bool> forward_finished{false};
  // First exception thrown inside a search thread; search() rethrows it after both threads join (an exception that
  // escapes a std::thread would call std::terminate).
  std::exception_ptr worker_error;
  std::mutex worker_error_mutex;
  std::atomic<bool> backward_finished{false};

  //  take_turn waits for this search's turn (or for the other search to finish), give_turn hands the turn over. 
  // Both do nothing in fast mode.
  // bidirectional_mode (config, top level or experiment_info_default):
  //   "deterministic" (default): the two searches take turns, one step (an expansion, or a level change) each,
  //     forward first. Nothing in one search runs while the other's step runs, so the result, the cost trace and
  //     the expansion list are the same every run (with the samplers seeded: goal_sampling_config.seed).
  //   "fast": both searches run at once with no synchronization; faster, but run-to-run results can differ.
  bool deterministic = true;
  std::mutex turn_mutex;
  std::condition_variable turn_cv;
  int turn = 0;  // 0: the forward search may step, 1: the backward search may step
  // Wait until it is this search's turn, or the other search has finished (then nobody hands the turn back).
  void take_turn(bool is_forward) {
    if (!deterministic)
      return;
    std::unique_lock<std::mutex> lock(turn_mutex);
    const std::atomic<bool> &other_done = is_forward ? backward_finished : forward_finished;
    turn_cv.wait(lock, [&] { return turn == (is_forward ? 0 : 1) || other_done.load(); });
  }
  void give_turn(bool is_forward) {
    if (!deterministic)
      return;
    {
      std::lock_guard<std::mutex> lock(turn_mutex);
      turn = is_forward ? 1 : 0;
    }
    turn_cv.notify_all();
  }

  // LCR_table data structures for near-meet detection (protected by LCR_mutex)
  // Each LCR_table cell stores a list of (g-value, node) pairs for multiple
  // vertices
  std::mutex LCR_mutex;
  igha::unordered_map<int, std::vector<std::pair<float, std::shared_ptr<Node>>>>
      forward_LCR_table;
  igha::unordered_map<int, std::vector<std::pair<float, std::shared_ptr<Node>>>>
      backward_LCR_table;

  // Best path storage
  std::mutex path_mutex;
  std::vector<std::shared_ptr<Node>> best_path;
  std::vector<std::vector<std::shared_ptr<Node>>> best_path_list;
  int expansion_limit = 0;
  int first_solution_expansion = -1; // total_expansions at the first path (path_mutex)

  // search(..., progress=fn): see utils/progress.h. Each direction publishes
  // its own level and queue sizes here, so a report made on the other thread
  // reads them without touching that search's queues.
  progress::Timer progress_timer;
  struct DirectionCounts {
    std::atomic<int> level{0}, Q_v{0}, inactive_Q_v{0}, Seen{0};
  };
  DirectionCounts forward_counts, backward_counts;

  void publish_counts(IGHAStar *search, bool is_forward) {
    auto &c = is_forward ? forward_counts : backward_counts;
    c.level.store(search->level, std::memory_order_relaxed);
    c.Q_v.store(static_cast<int>(search->Q_v.size()), std::memory_order_relaxed);
    c.inactive_Q_v.store(static_cast<int>(search->inactive_Q_v.size()),
                         std::memory_order_relaxed);
    c.Seen.store(static_cast<int>(search->Seen.size()), std::memory_order_relaxed);
  }

  // One progress report, from either search thread or, for the final one,
  // the caller. Timer::report makes reports one at a time and in order.
  void report_progress(bool final) {
    auto counts = [](const DirectionCounts &c) {
      py::dict d;
      d["level"] = c.level.load(std::memory_order_relaxed);
      d["Q_v"] = c.Q_v.load(std::memory_order_relaxed);
      d["inactive_Q_v"] = c.inactive_Q_v.load(std::memory_order_relaxed);
      d["Seen"] = c.Seen.load(std::memory_order_relaxed);
      return d;
    };
    progress_timer.report(final, [&](py::dict &d) {
      int expansions, first, n_switches;
      float best;
      size_t solutions;
      {
        // The expansion count is read with the solution fields: the other
        // thread cannot record a first solution from a later expansion than
        // the count reported here.
        std::lock_guard<std::mutex> lock(path_mutex);
        expansions = total_expansions.load();
        best = shared_Omega.load();
        solutions = best_path_list.size();
        first = first_solution_expansion;
      }
      {
        std::lock_guard<std::mutex> lock(profiling_lists_mutex);
        n_switches = switches;
      }
      d["final"] = final;
      d["elapsed_s"] = progress_timer.elapsed_s();
      d["expansions"] = expansions;
      d["switches"] = n_switches;
      d["best_cost"] = best < 1e5f ? py::cast(best) : py::none();
      d["solutions"] = solutions;
      d["first_solution_expansion"] = first >= 0 ? py::cast(first) : py::none();
      d["forward"] = counts(forward_counts);
      d["backward"] = counts(backward_counts);
      if constexpr (progress::has_env_progress<Environment>::value) {
        py::dict e;
        progress::add_env(e, "forward", forward_search->env);
        progress::add_env(e, "backward", backward_search->env);
        d["env"] = e;
      }
    });
  }

  // Record a path of this cost if it beats the best one so far. The check and
  // both writes happen under path_mutex, so in fast mode two threads that find
  // paths at the same time can never raise shared_Omega or leave the worse
  // path last in best_path_list (get_best_path returns the last one).
  bool publish_better_path(float cost,
                           const std::vector<std::shared_ptr<Node>> &path) {
    std::lock_guard<std::mutex> lock(path_mutex);
    if (cost >= shared_Omega.load())
      return false;
    if (best_path_list.empty())
      first_solution_expansion = total_expansions.load();
    best_path_list.push_back(path);
    shared_Omega.store(cost);
    return true;
  }

  // Test hook for publish_better_path. Clears this planner's result, then
  // n_threads threads each publish the costs n_costs, n_costs - 1, ..., 1 at
  // once, so most calls race to lower the same Omega. Each path holds `cost`
  // empty entries, so its length says which cost it was published with.
  // Returns the final best cost and the length of every recorded path, in
  // order: with a correct publish the lengths strictly fall, ending at 1.
  std::tuple<float, std::vector<int>> stress_publish_better_path(int n_threads,
                                                                 int n_costs) {
    shared_Omega.store(1e5f);
    best_path_list.clear();
    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; t++)
      threads.emplace_back([&] {
        for (int c = n_costs; c >= 1; c--)
          publish_better_path(static_cast<float>(c),
                              std::vector<std::shared_ptr<Node>>(c));
      });
    for (auto &thread : threads)
      thread.join();
    std::vector<int> lengths;
    for (const auto &path : best_path_list)
      lengths.push_back(static_cast<int>(path.size()));
    best_path_list.clear(); // its paths hold no nodes
    return {shared_Omega.load(), lengths};
  }

  // Profiling lists mutex
  std::mutex profiling_lists_mutex;

  // Profiling related variables (aggregated from both searches)
  float successor_time;
  float goal_check_time;
  float overhead_time;
  float g_update_time;
  float near_meet_time = 0;
  float init_time = 0;
  int switches;
  int max_level_profile;
  std::vector<int> expansion_list;
  std::vector<float> cost_exp_list;

  BiIGHAStar(const py::dict &config, bool debug_ = false) : debug(debug_) {
    for (const py::dict &section :
         {config, config.contains("experiment_info_default")
                      ? config["experiment_info_default"].cast<py::dict>()
                      : py::dict()}) {
      if (section.contains("bidirectional_mode")) {
        const std::string mode = section["bidirectional_mode"].cast<std::string>();
        if (mode != "deterministic" && mode != "fast")
          throw std::invalid_argument("bidirectional_mode must be \"deterministic\" or \"fast\", got \"" + mode + "\"");
        deterministic = mode == "deterministic";
      }
      if (section.contains("solution_cost") && section["solution_cost"].cast<std::string>() != "f")
        throw std::invalid_argument("solution_cost: BiIGHAStar records a solution's cost as g + h, so it takes "
                                    "solution_cost f");
    }
    if (config_utils::get_config_dict(config, "adaptive").second)
      throw std::invalid_argument("adaptive: Adaptive IGHA* is implemented for IGHAStar, not BiIGHAStar");
    std::unique_ptr<IGHAStar> forward_guard(new IGHAStar(config, debug_, 1)); // freed if the backward one throws
    backward_search = new IGHAStar(config, debug_, -1);
    forward_search = forward_guard.release();
  }

  void sample_goals(std::shared_ptr<Node> backward_start,
                    std::shared_ptr<Node> backward_goal) {
    auto sampled_nodes = backward_search->env->sample_goals(backward_start,
                                                            backward_goal);

    if (debug) {
      int num_sampled_nodes = sampled_nodes.size();
      if (num_sampled_nodes > 2) {
        float mean[n_dims];
        float variance[n_dims];
        for (int i = 0; i < n_dims; i++) {
          mean[i] = 0.0f;
          variance[i] = 0.0f;
        }
        for (int i = 0; i < num_sampled_nodes; i++) {
          for (int j = 0; j < n_dims; j++) {
            mean[j] += sampled_nodes[i]->pose[j] / num_sampled_nodes;
          }
        }
        for (int i = 0; i < num_sampled_nodes; i++) {
          for (int j = 0; j < n_dims; j++) {
            float delta = sampled_nodes[i]->pose[j] - backward_start->pose[j];
            variance[j] += delta * delta / num_sampled_nodes;
          }
        }
        std::cout << "Mean of sampled nodes: ";
        for (int i = 0; i < n_dims; i++) {
          std::cout << mean[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "Variance of sampled nodes: ";
        for (int i = 0; i < n_dims; i++) {
          std::cout << variance[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "Individual nodes: around start: "
                  << backward_start->pose[0] << ", " << backward_start->pose[1]
                  << ", " << backward_start->pose[2] << ", "
                  << backward_start->pose[3] << ":  " << std::endl
                  << "[";
        for (int i = 0; i < num_sampled_nodes; i++) {
          std::cout << "["
                    << sampled_nodes[i]->pose[0] - backward_start->pose[0]
                    << ", "
                    << sampled_nodes[i]->pose[1] - backward_start->pose[1]
                    << ", "
                    << sampled_nodes[i]->pose[2] - backward_start->pose[2]
                    << ", "
                    << sampled_nodes[i]->pose[3] - backward_start->pose[3]
                    << "]," << std::endl;
        }
        std::cout << "]" << std::endl;
      } else {
        std::cout << "Only " << num_sampled_nodes
                  << " sampled nodes found, skipping variance computation"
                  << std::endl;
      }
    }

    // Add valid sampled states to backward search
    for (std::shared_ptr<Node> sampled_node : sampled_nodes) {
      if (backward_search->Q_v_hash.count(sampled_node->hash) > 0 ||
          backward_search->Seen_hash.count(sampled_node->hash) > 0 || // a loaded backward tree's goal samples
          backward_search->inactive_Q_v_hash.count(sampled_node->hash) > 0) {
        continue; // Skip duplicate
      }
      if (sampled_node->g <
          backward_search->get_G(backward_search->level,
                                 sampled_node->index[backward_search->level])) {
        backward_search->GUpdate(sampled_node);
      }
      sampled_node->active = true;
      backward_search->Q_v.push(sampled_node);
      backward_search->Q_v_hash.insert(sampled_node->hash);

      int LCR_idx = sampled_node->LCR_index;
      update_LCR_table(false, sampled_node, LCR_idx);
    }
  }

  ~BiIGHAStar() {
    delete forward_search;
    delete backward_search;
  }

  void reset_LCR_table(IGHAStar *search, std::shared_ptr<Node> start_node) {
    // Initialize LCR_table for this search direction
    if (search == forward_search) {
      forward_LCR_table.clear();
      int LCR_idx = start_node->LCR_index;
      forward_LCR_table[LCR_idx].push_back({0.0f, start_node});
    } else {
      backward_LCR_table.clear();
      int LCR_idx = start_node->LCR_index;
      backward_LCR_table[LCR_idx].push_back({0.0f, start_node});
    }
  }

  // Update LCR_table: add node to the list for this LCR cell
  void update_LCR_table(bool is_forward, std::shared_ptr<Node> v, int LCR_idx) {
    std::lock_guard<std::mutex> lock(LCR_mutex);
    auto &LCR_table = is_forward ? forward_LCR_table : backward_LCR_table;
    // Add this node to the list (multiple nodes per cell allowed)
    LCR_table[LCR_idx].push_back({v->g, v});
  }

  // Drop the vertices this direction pruned at a level change from its LCR
  // table, as combine_Q_v_and_prune drops them from Q_v and V, so they are
  // freed. This leaves the search unchanged: a meet through a pruned vertex u
  // costs at least f_u >= Omega (admissible heuristic), so NearMeet would
  // reject it. The order of the remaining entries is kept.
  void release_from_LCR_table(
      bool is_forward, const std::vector<std::shared_ptr<Node>> &released) {
    if (released.empty())
      return;
    igha::unordered_set<const Node *> gone;
    igha::unordered_set<int> cells; // each cell is filtered once
    for (const auto &node : released) {
      gone.insert(node.get());
      cells.insert(static_cast<int>(node->LCR_index));
    }
    std::lock_guard<std::mutex> lock(LCR_mutex);
    auto &LCR_table = is_forward ? forward_LCR_table : backward_LCR_table;
    for (int cell_idx : cells) {
      auto it = LCR_table.find(cell_idx);
      if (it == LCR_table.end())
        continue;
      auto &cell = it->second;
      cell.erase(std::remove_if(cell.begin(), cell.end(),
                                [&](const auto &entry) {
                                  return gone.count(entry.second.get()) > 0;
                                }),
                 cell.end());
      if (cell.empty())
        LCR_table.erase(it);
    }
  }

  // Check for near-meet with the other search direction
  // this function takes all the vertices from the opposite direction that are
  // within LCR of the current vertex, then arrange them by increasing total
  // cost, then check the validity of the connection, the first valid connection
  // is returned. Returns: (found, path_cost, path) if a valid connection was
  // found
  std::tuple<bool, float, std::vector<std::shared_ptr<Node>>>
  NearMeet(IGHAStar *this_search, IGHAStar *other_search,
           std::shared_ptr<Node> v, std::shared_ptr<Node> this_start,
           std::shared_ptr<Node> other_start, bool is_forward,
           std::ostream &log_stream) {
    int LCR_idx = v->LCR_index;

    std::lock_guard<std::mutex> lock(LCR_mutex);
    auto &other_LCR_table = is_forward ? backward_LCR_table : forward_LCR_table;

    if (!other_LCR_table.count(LCR_idx) || other_LCR_table[LCR_idx].empty()) {
      return {false, 0.0f, {}};
    }

    // Collect promising candidate pairs (cost < Omega) and sort by cost
    float current_omega = shared_Omega.load();
    std::vector<std::tuple<float, std::shared_ptr<Node>>>
        candidates; // (path_cost, v_other)

    for (const auto &pair : other_LCR_table[LCR_idx]) {
      float g_other = pair.first;
      std::shared_ptr<Node> v_other = pair.second;
      float dist = compute_near_meet_distance(this_search, v, v_other);
      float path_cost = v->g + g_other + dist;

      if (path_cost < current_omega) {
        candidates.push_back({path_cost, v_other});
      }
    }

    if (candidates.empty()) {
      if (debug) {
        log_stream << "No candidates below Omega threshold for LCR_idx "
                   << LCR_idx << std::endl;
      }
      return {false, 0.0f, {}};
    }

    // Sort candidates by path cost (best first)
    std::sort(candidates.begin(), candidates.end(),
              [](const auto &a, const auto &b) {
                return std::get<0>(a) < std::get<0>(b);
              });

    if (debug) {
      log_stream << "Checking " << candidates.size()
                 << " candidates for LCR_idx " << LCR_idx << std::endl;
    }

    // source = forward meeting node, target = backward meeting node.
    std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>> pairs;
    pairs.reserve(candidates.size());
    for (const auto &candidate : candidates) {
      std::shared_ptr<Node> v_other = std::get<1>(candidate);
      pairs.emplace_back(is_forward ? v : v_other, is_forward ? v_other : v);
    }
    std::vector<bool> connection_valid;
    std::vector<std::vector<float>> trajectories;
    this_search->env->solve_2pBVP(pairs, connection_valid, trajectories);

    // Try candidates in order of cost until we find a valid one
    for (size_t i = 0; i < candidates.size(); ++i) {
      float path_cost = std::get<0>(candidates[i]);
      std::shared_ptr<Node> v_other = std::get<1>(candidates[i]);

      // Re-check against current Omega (may have been updated by other thread)
      if (path_cost >= shared_Omega.load()) {
        continue; // Skip if no longer promising
      }

      if (!connection_valid[i]) {
        if (debug) {
          log_stream << "Candidate failed validity check, trying next..."
                     << std::endl;
        }
        continue; // Try next candidate
      }

      // Valid connection found! Build the path
      std::vector<std::shared_ptr<Node>> forward_path, backward_path;

      if (is_forward) {
        forward_path = this_search->reconstruct_path(this_start, v);
        backward_path = other_search->reconstruct_path(other_start, v_other);
      } else {
        backward_path = this_search->reconstruct_path(this_start, v);
        forward_path = other_search->reconstruct_path(other_start, v_other);
      }

      // Build path in order [goal, ..., backward_meeting, forward_meeting, ...,
      // start]
      std::vector<std::shared_ptr<Node>> backward_path_reversed;
      for (auto it = backward_path.rbegin(); it != backward_path.rend(); ++it) {
        backward_path_reversed.push_back(*it);
      }

      // Safety check: warn if paths are very long
      if (backward_path.size() > 10000 || forward_path.size() > 10000) {
        log_stream << "WARNING: Very long paths detected! backward_path="
                   << backward_path.size()
                   << ", forward_path=" << forward_path.size() << std::endl;
      }

      // Combine paths
      std::vector<std::shared_ptr<Node>> connected_path;
      connected_path.reserve(backward_path_reversed.size() +
                             forward_path.size());
      for (auto &node : backward_path_reversed) {
        connected_path.push_back(node);
      }
      for (auto &node : forward_path) {
        connected_path.push_back(node);
      }

      if (debug) {
        log_stream << "near meet found at " << total_expansions.load()
                   << " expansions, cost: " << path_cost << std::endl;
        log_stream << std::endl;
        log_stream.flush();
      }
      return {true, path_cost, connected_path};
    }

    // All candidates failed validity check
    if (debug) {
      log_stream << "All " << candidates.size()
                 << " candidates failed validity check" << std::endl;
    }
    return {false, 0.0f, {}};
  }

  // Compute distance between two nodes for near-meet check
  float compute_near_meet_distance(IGHAStar *search, std::shared_ptr<Node> v1,
                                   std::shared_ptr<Node> v2) {
    return search->env->compute_near_meet_distance(v1->pose, v2->pose);
  }

  // Worker function for one search direction
  // Structure mirrors IGHAStar::search() with added synchronization and
  // near-meet detection
  // Runs search_worker. If it throws, record the error; both loops stop once search_complete is set.
  void search_worker_guarded(IGHAStar *search, IGHAStar *other_search,
                             std::shared_ptr<Node> start_node,
                             std::shared_ptr<Node> goal_node,
                             std::shared_ptr<Node> other_start_node,
                             int expansion_limit, int hysteresis_threshold,
                             bool is_forward, std::ostream &log_stream) {
    try {
      search_worker(search, other_search, start_node, goal_node, other_start_node, expansion_limit,
                    hysteresis_threshold, is_forward, log_stream);
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(worker_error_mutex);
        if (!worker_error)
          worker_error = std::current_exception();
      }
      search_complete.store(true);
      {
        // set the flag under turn_mutex: a waiter that has just checked it
        // and is about to sleep would otherwise miss this wake-up
        std::lock_guard<std::mutex> lock(turn_mutex);
        (is_forward ? forward_finished : backward_finished).store(true);
      }
      turn_cv.notify_all();  // the other search may be waiting for this one's turn
    }
  }

  void search_worker(IGHAStar *search, IGHAStar *other_search,
                     std::shared_ptr<Node> start_node,
                     std::shared_ptr<Node> goal_node,
                     std::shared_ptr<Node> other_start_node,
                     int expansion_limit, int hysteresis_threshold,
                     bool is_forward, std::ostream &log_stream) {
    auto &my_finished = is_forward ? forward_finished : backward_finished;
    auto &other_finished = is_forward ? backward_finished : forward_finished;
    const char *prefix = is_forward ? "[F]" : "[B]";
    int level_limit = 1000; // some very large number

    if (debug) {
      log_stream << "level limit: " << level_limit
                 << " search level: " << search->level << std::endl;
    }
    // print direction of search and the top of the Q_v:
    if (!search->Q_v.empty() and debug) {
      log_stream << prefix << " Direction of search: "
                 << (is_forward ? "forward" : "backward")
                 << " Top of the Q_v: " << search->Q_v.top()->pose[0] << ", "
                 << search->Q_v.top()->pose[1] << ", "
                 << search->Q_v.top()->pose[2] << ", "
                 << search->Q_v.top()->pose[3] << "\n";
      log_stream.flush();
    }
    std::vector<std::shared_ptr<Node>> best_path_local;
    // Thread-local so the two workers don't race on the shared clocks.
    float local_goal = 0, local_succ = 0, local_insert = 0, local_nm = 0;
    // Deterministic mode: hold the turn from here on, and hand it over at the top of every step.
    take_turn(is_forward);
    // Outer loop: mirrors IGHAStar's outer while loop
    // while (expansion_counter < expansion_limit && (!Q_v.empty() or
    // !inactive_Q_v.empty()))
    if (debug) {
      log_stream << "entering outer loop" << std::endl;
    }
    while (total_expansions.load() < expansion_limit &&
           (!search->Q_v.empty() || !search->inactive_Q_v.empty()) &&
           !search_complete.load() && search->level <= level_limit) {
      // Inner loop: mirrors IGHAStar's inner while loop
      // while (expansion_counter < expansion_limit) { if (!shift()) break; ...
      // }
      if (debug) {
        log_stream << "entering inner loop" << std::endl;
      }
      search->at_least_one_expansion = false;
      while (total_expansions.load() < expansion_limit &&
             !search_complete.load() && search->level <= level_limit) {
        // One step per turn: let the other search take its step, then wait for the turn to come back.
        give_turn(is_forward);
        take_turn(is_forward);
        if (debug) {
          log_stream << "check termination conditions" << std::endl;
        }
        // Check termination conditions
        if (search_complete.load())
          break;
        // The other search may have used the last expansion while this one waited for its turn.
        if (total_expansions.load() >= expansion_limit)
          break;
        if (my_finished.load() && other_finished.load()) {
          search_complete.store(true);
          break;
        }
        if (my_finished.load())
          continue;

        // Use shift() exactly as in IGHAStar - this handles bubbleActive,
        // run condition check, and hysteresis
        if (debug) {
          log_stream << "sync Omega before shift" << std::endl;
        }
        search->Omega = shared_Omega.load(); // sync Omega before shift
        if (debug) {
          log_stream << "check shift condition" << std::endl;
        }
        search->bubbleActive();
        bool run = !search->Q_v.empty() && search->Q_v.top()->active == true &&
                   search->Q_v.top()->f < search->Omega;
        if (!search->shift(run)) {
          break; // exit inner loop for level change
        }
        if (!run) {
          break;
        }

        // Per-thread clock: the two workers may run at the same time.
        auto slot_t0 = std::chrono::high_resolution_clock::now();
        if (debug) {
          log_stream << "start time measurement" << std::endl;
        }
        // Pop node - mirrors IGHAStar
        std::shared_ptr<Node> v = search->Q_v.top();
        // print pose of v:
        if (debug) {
          log_stream << "pop node" << std::endl;
        }
        search->Q_v.pop();
        search->Q_v_hash.erase(v->hash);
        search->Seen.insert(v);
        search->Seen_hash.insert(v->hash);
        if (debug) {
          log_stream << "insert node into Seen" << std::endl;
        }
        // Goal check - mirrors IGHAStar
        bool goal_reached = search->env->reached_goal_region(v, goal_node);
        // Backward search: a final 2pBVP check is required so we do not accept
        // a trajectory whose start the system cannot reach.
        if (goal_reached and not is_forward) {
          std::vector<bool> connection_valid;
          std::vector<std::vector<float>> trajectories;
          // goal_node is the overall start; pairs are (forward node, backward node), as in NearMeet.
          search->env->solve_2pBVP({{goal_node, v}}, connection_valid,
                                   trajectories);
          if (connection_valid.empty() || !connection_valid[0]) {
            if (debug) {
              log_stream << "near meet is not valid, skipping goal reached"
                         << std::endl;
            }
            goal_reached = false;
          }
        }
        if (goal_reached) {
          if (debug) {
            log_stream << "goal reached" << std::endl;
          }

          search->SUCCESS = true;
          float new_cost = v->f;

          if (new_cost < shared_Omega.load()) {
            best_path_local = search->reconstruct_path(start_node, v);
            if (not is_forward) {
              // reverse the best_path_local:
              std::reverse(best_path_local.begin(), best_path_local.end());
            }
            if (publish_better_path(new_cost, best_path_local))
              search->Omega = new_cost;
            if (debug) {
              log_stream << "push best path" << std::endl;

              log_stream << prefix << " [exp:" << total_expansions.load()
                         << " lvl:" << search->level
                         << "] Found goal! cost: " << new_cost
                         << " g value: " << v->g
                         << " heuristic value: " << v->f - v->g << "\n";
              log_stream << prefix << " pose value: " << v->pose[0] << ", "
                         << v->pose[1] << ", " << v->pose[2] << ", "
                         << v->pose[3] << "\n";
              log_stream << prefix << " goal value: " << goal_node->pose[0]
                         << ", " << goal_node->pose[1] << ", "
                         << goal_node->pose[2] << ", " << goal_node->pose[3]
                         << "\n";
              log_stream << prefix << " start value: " << start_node->pose[0]
                         << ", " << start_node->pose[1] << ", "
                         << start_node->pose[2] << ", " << start_node->pose[3]
                         << "\n";
              log_stream.flush();
            }
          }
          if (debug) {
            log_stream << "exit inner loop after finding goal" << std::endl;
          }
          break; // exit inner loop after finding goal (mirrors IGHAStar)
        }
        local_goal += us_since(slot_t0);

        slot_t0 = std::chrono::high_resolution_clock::now();
        // Generate successors - mirrors IGHAStar
        if (debug) {
          log_stream << "generate successors" << std::endl;
        }
        // When preemptive expansion is enabled, this also opportunistically
        // expands stash vertices for this search direction in the same GPU
        // launch (each direction has its own env/stream and stash).
        std::vector<std::shared_ptr<Node>> neighbors =
            search->preemptive_enabled
                ? search->expand_with_preemption(v, goal_node)
                : search->env->Succ(v, goal_node);
        local_succ += us_since(slot_t0);

        search->expansion_counter++;
        int global_exp = total_expansions.fetch_add(1) + 1;
        v->expand_index = global_exp;
        search->at_least_one_expansion = true;

        slot_t0 = std::chrono::high_resolution_clock::now();
        float nm_at_loop = local_nm;
        // Process successors - mirrors IGHAStar
        for (auto &neighbor : neighbors) {
          bool tolerance_check =
              search->Q_v_hash.count(neighbor->hash) == 0 &&
              search->Seen_hash.count(neighbor->hash) == 0 &&
              search->inactive_Q_v_hash.count(neighbor->hash) == 0;
          if (debug) {
            log_stream << "check tolerance" << std::endl;
          }
          if (tolerance_check) {
            neighbor->discover_index = global_exp;
            if (debug) {
              log_stream << "update G" << std::endl;
            }
            if (neighbor->g <
                search->get_G(search->level, neighbor->index[search->level])) {
              search->GUpdate(neighbor);
              neighbor->active = true;
              search->Q_v.push(neighbor);
              search->Q_v_hash.insert(neighbor->hash);
            } else {
              neighbor->active = false;
              search->inactive_Q_v.insert(neighbor);
              search->inactive_Q_v_hash.insert(neighbor->hash);
            }
            if (search->preemptive_enabled) {
              // Newly discovered vertex becomes eligible for preemptive
              // expansion in a later iteration of this search direction.
              search->stash_push(neighbor);
            }
            if (debug) {
              log_stream << "inserted node into Q_v and updated G" << std::endl;
            }
            // === BIDIRECTIONAL ADDITION: Update LCR_table and check near-meet
            // ===
            // SidTalia observation: there is a neat optimization we can make that would make the near_meet solves basically free on GPU:
            // right now, we check nearmeet for each vertex individually -- so even if it has multiple candidate connections, 
            // for n vertices, we check each separately. 
            // what we could do instead is perform the nearmeet check outside this loop -- we can do the preliminary
            // distance based filtering first, then, check for near meet of all vertices at once. 
            // AND, we preemptively expand the next vertex from the vertex queue.
            // The reason why that should work is because once we have added all vertices to the Q_v, their ordering is fixed,
            // preemptively expanding the next vertex should make the near-meet mpc solve free if you only run 1 mpc iteration.
            // the other thing that we should maybe do is make the expansions from both sides happen in 1 cuda kernel
            // rather than two separate kernel calls -- I think we can pass the time direction into the kernel as a vector.
            // this should further ammortize the overall expansion + near meet check cost.
            int LCR_idx = neighbor->LCR_index;
            update_LCR_table(is_forward, neighbor, LCR_idx);
            // measure the time for checking near meets:
            auto nm_start_time = std::chrono::high_resolution_clock::now();
            // Check for near-meet with other search
            auto [found, path_cost, connected_path] =
                NearMeet(search, other_search, neighbor, start_node,
                         other_start_node, is_forward, log_stream);
            // technically, NearMeet is overloading the "NearMeet", as well as
            // getNearMeetCost
            float nm_us = us_since(nm_start_time);
            local_nm += nm_us;
            if (debug) {
              log_stream << "time for checking near meets: " << nm_us
                         << " microseconds" << std::endl;
            }
            if (found && publish_better_path(path_cost, connected_path))
              search->Omega = path_cost;
          }
        }
        local_insert += us_since(slot_t0) - (local_nm - nm_at_loop);
        {
          std::lock_guard<std::mutex> lock(profiling_lists_mutex);
          cost_exp_list.push_back(shared_Omega.load());
        }
        if (progress_timer.on()) {
          publish_counts(search, is_forward);
          if (progress_timer.due())
            report_progress(false);
        }
      }

      if (debug) {
        log_stream << "level change" << std::endl;
      }
      // Level change - mirrors IGHAStar's outer loop end
      // combine_Q_v_and_prune(); change_resolution_g_update(); Activate();
      auto level_t0 = std::chrono::high_resolution_clock::now(); // per thread
      // set the search->Omega to the shared_Omega:
      search->Omega = shared_Omega.load();
      if (debug) {
        log_stream << "set Omega to " << search->Omega
                   << " with Q_v size: " << search->Q_v.size()
                   << " and inactive_Q_v size: " << search->inactive_Q_v.size()
                   << std::endl;
      }
      std::vector<std::shared_ptr<Node>> released;
      search->combine_Q_v_and_prune(&released);
      release_from_LCR_table(is_forward, released);
      search->change_resolution_g_update();
      search->Activate();
      const float level_us = us_since(level_t0);
      // not pruning seen right now because that might also require figuring out
      // the G_LCR and V_LCR
      if (debug) {
        log_stream << "done with level change" << std::endl;
      }
      int total_nodes = search->Q_v.size() + search->inactive_Q_v.size() +
                        search->Seen.size();
      if (total_nodes > 0) {
        std::lock_guard<std::mutex> lock(profiling_lists_mutex);
        overhead_time += level_us / total_nodes;
      }
      if (progress_timer.on())
        publish_counts(search, is_forward); // after pruning, also if this search is now exhausted
      // Check if search is exhausted
      if (debug) {
        log_stream << "check if search is exhausted" << std::endl;
      }
      if (search->Q_v.empty() && search->inactive_Q_v.empty()) {
        my_finished.store(true);
        if (debug) {
          log_stream << (is_forward ? "Forward" : "Backward")
                     << " search exhausted at " << search->expansion_counter
                     << " expansions with Q_v size: " << search->Q_v.size()
                     << " and inactive_Q_v size: "
                     << search->inactive_Q_v.size() << std::endl;
        }
        break;
      }
      {
        // shared with the other search, which in fast mode runs at the same time
        std::lock_guard<std::mutex> lock(profiling_lists_mutex);
        switches++;
        max_level_profile = std::max(max_level_profile, search->level);
        expansion_list.push_back(total_expansions.load());
      }
      // if running naive:
      if (debug) {
        log_stream << "check if running naive" << std::endl;
      }
      if (search->run_naive) {
        if (debug) {
          log_stream << "running naive" << std::endl;
        }
        search->naive(start_node);
      }
      if (debug) {
        log_stream << prefix << " [exp:" << search->expansion_counter
                   << "] Level change to " << search->level << "\n";
        log_stream.flush();
      }
    }
    if (debug) {
      log_stream << "exit outer loop" << std::endl;
    }
    {
      std::lock_guard<std::mutex> lock(profiling_lists_mutex);
      goal_check_time += local_goal;
      successor_time += local_succ;
      g_update_time += local_insert;
      near_meet_time += local_nm;
    }
    // Signal that this search is done, then release the other search if it waits for this one's turn
    my_finished.store(true);
    give_turn(is_forward);
    if (debug) {
      // print the average successor time at this point:
      log_stream << "average successor time: "
                 << successor_time / total_expansions.load() << std::endl;
    }
  }

  // A warm-started side's loaded vertices go into its LCR table, as every generated vertex does, so the other side can
  // meet them. Two warm-started sides were never checked against each other (only a generated vertex is checked), so
  // each loaded backward vertex is checked against the forward table here.
  void warmstart_meets(const tree_utils::WarmTree *warm, const tree_utils::WarmTree *warm_backward,
                       const std::shared_ptr<Node> &forward_start, const std::shared_ptr<Node> &backward_start,
                       std::ostream &log) {
    auto loaded = [](IGHAStar *s, const std::shared_ptr<Node> &start) {
      std::vector<std::shared_ptr<Node>> out;
      for (const auto &v : s->Seen) out.push_back(v);
      for (const auto &v : s->inactive_Q_v) out.push_back(v);
      for (const auto &v : tree_utils::heap_container(s->Q_v)) out.push_back(v);
      out.erase(std::remove(out.begin(), out.end(), start), out.end());
      return out;
    };
    std::vector<std::shared_ptr<Node>> forward_loaded, backward_loaded;
    if (warm) {
      forward_loaded = loaded(forward_search, forward_start);
      for (const auto &v : forward_loaded) update_LCR_table(true, v, v->LCR_index);
    }
    if (warm_backward) {
      backward_loaded = loaded(backward_search, backward_start);
      for (const auto &v : backward_loaded) update_LCR_table(false, v, v->LCR_index);
    }
    if (warm && warm_backward)
      for (const auto &v : backward_loaded) {
        auto [found, cost, path] = NearMeet(backward_search, forward_search, v, backward_start, forward_start, false, log);
        if (found)
          publish_better_path(cost, path);
      }
  }

  // IGHAStar::search_and_check's post-search pass, for one direction once both threads have joined: goal-test the
  // vertices queued but not popped (active and inactive), cheapest first while below the best cost, as the worker
  // does (the backward search with its 2pBVP check). Preemptively cached children are not in the search until their
  // parent is expanded, so they are left out. The queues are left as they are.
  void post_search_pass(IGHAStar *search, const std::shared_ptr<Node> &start_node,
                        const std::shared_ptr<Node> &goal_node, bool is_forward) {
    std::vector<std::shared_ptr<Node>> open(tree_utils::heap_container(search->Q_v).begin(),
                                            tree_utils::heap_container(search->Q_v).end());
    open.insert(open.end(), search->inactive_Q_v.begin(), search->inactive_Q_v.end());
    std::sort(open.begin(), open.end(), [](const auto &a, const auto &b) { return a->f_before(*b); });
    for (const auto &v : open) {
      if (v->f >= shared_Omega.load())
        break;
      bool goal = search->env->reached_goal_region(v, goal_node);
      if (goal && !is_forward) {
        std::vector<bool> valid;
        std::vector<std::vector<float>> trajectories;
        search->env->solve_2pBVP({{goal_node, v}}, valid, trajectories);  // overall start -> v, as the worker
        goal = !valid.empty() && valid[0];
      }
      if (goal) {
        search->SUCCESS = true;
        auto path = search->reconstruct_path(start_node, v);
        if (!is_forward)
          std::reverse(path.begin(), path.end());
        publish_better_path(v->f, path);
      }
    }
  }

  // `warm` (search(..., warmstart=path)) bootstraps the forward search, whose tree is rooted at the start, and
  // `warm_backward` (warmstart_backward=path) the backward search, whose tree is rooted at the goal, each as in
  // IGHAStar::initialize.
  void search(float *start, float *goal, int expansion_limit,
              int hysteresis_threshold, bool ignore_goal_validity = false,
              const tree_utils::WarmTree *warm = nullptr,
              const tree_utils::WarmTree *warm_backward = nullptr) {
    // measure time spent before starting search:
    const auto init_t0 = std::chrono::high_resolution_clock::now();
    // Reset state
    shared_Omega.store(1e5f);
    turn = 0;
    total_expansions.store(0);
    search_complete.store(false);
    worker_error = nullptr;
    forward_finished.store(false);
    backward_finished.store(false);
    best_path.clear();
    best_path_list.clear();
    first_solution_expansion = -1;
    forward_LCR_table.clear();
    backward_LCR_table.clear();

    // Reset profiling variables
    successor_time = 0;
    goal_check_time = 0;
    overhead_time = 0;
    g_update_time = 0;
    near_meet_time = 0;
    init_time = 0;
    switches = 0;
    max_level_profile = 0;
    expansion_list.clear();
    cost_exp_list.clear();

    forward_search->reset();
    backward_search->reset();
    this->expansion_limit = expansion_limit;
    forward_search->expansion_limit = expansion_limit;
    backward_search->expansion_limit = expansion_limit;

    // Create start and goal nodes for both directions
    std::shared_ptr<Node> forward_start =
        forward_search->env->create_Node(start);
    std::shared_ptr<Node> forward_goal = forward_search->env->create_Node(goal);
    std::shared_ptr<Node> backward_start =
        backward_search->env->create_Node(goal); // Backward starts at goal
    std::shared_ptr<Node> backward_goal =
        backward_search->env->create_Node(start); // Backward aims for start

    forward_start->f =
        forward_search->env->heuristic(forward_start->pose, forward_goal->pose);
    backward_start->f = backward_search->env->heuristic(backward_start->pose,
                                                        backward_goal->pose);

#ifdef IGHASTAR_LIBRARY_TIMESTEPS_FROM_EXPORT
    // generic: the path getters export both halves of a path through the forward environment, so both directions
    // must use one rollout length. A file with at least one edge carries it; a missing or root-only file only repeats
    // the config's hint, which each direction otherwise keeps until its first expansion.
    auto rollout = [](const tree_utils::WarmTree *w) {
      if (w == nullptr || w->steps <= 0 || (w->edges.empty() && w->controls.empty()))
        return 0;
      return std::any_of(w->parents.begin(), w->parents.end(), [](int64_t p) { return p >= 0; }) ? w->steps : 0;
    };
    const int forward_steps = rollout(warm), backward_steps = rollout(warm_backward);
    if (forward_steps > 0 && backward_steps > 0 && forward_steps != backward_steps)
      throw std::invalid_argument("warmstart trees: the forward tree's edges have " + std::to_string(forward_steps) +
                                  " samples and the backward tree's " + std::to_string(backward_steps) +
                                  "; both directions must use one rollout length");
#endif
    // Initialize both searches
    forward_search->initialize(forward_start, forward_goal, warm);
    backward_search->initialize(backward_start, backward_goal, warm_backward, /*extra_roots=*/true);
#ifdef IGHASTAR_LIBRARY_TIMESTEPS_FROM_EXPORT
    if (forward_steps > 0 || backward_steps > 0)
      forward_search->env->timesteps = backward_search->env->timesteps = std::max(forward_steps, backward_steps);
#endif
    // Create log files for each search thread
    std::ofstream forward_log("forward.log", std::ios::out | std::ios::trunc);
    std::ofstream backward_log("backward.log", std::ios::out | std::ios::trunc);
    // Sample valid states around goal and add them to backward search
    // This handles cases where the exact goal state is invalid
    // check start goal validity:
    bool start_goal_valid = true;
    bool valid[2] = {true, true};
    forward_search->env->check_validity(forward_start->pose, forward_goal->pose,
                                        valid);
    // print start goal validity:
    if (debug) {
      std::cout << "Start node validity: " << valid[0] << std::endl;
      std::cout << "Goal node validity: " << valid[1] << std::endl;
    }

    // Goal sampling: sample reachable states around the goal for backward
    // search. This is needed in practice because your exact goal state may be
    // unreachable (e.g., due to discretization or kinematic constraints).
    sample_goals(backward_start, backward_goal);

    // Initialize LCR_tables
    reset_LCR_table(forward_search, forward_start);
    reset_LCR_table(backward_search, backward_start);
    warmstart_meets(warm, warm_backward, forward_start, backward_start, backward_log);

    // run naive if hysteresis_threshold is negative:
    if (hysteresis_threshold < 0) {
      forward_search->run_naive = true;
      backward_search->run_naive = true;
      // set hysteresis_threshold to expansion_limit + 1:
      hysteresis_threshold = expansion_limit + 1;
    } else {
      forward_search->run_naive = false;
      backward_search->run_naive = false;
      // Set hysteresis threshold on both searches
      forward_search->hysteresis_threshold = hysteresis_threshold;
      backward_search->hysteresis_threshold = hysteresis_threshold;
    }

    if (debug) {
      // Print initialization info to logs
      if (!forward_search->Q_v.empty()) {
        forward_log << "[F] Initialization - Top of Q_v: "
                    << forward_search->Q_v.top()->pose[0] << ", "
                    << forward_search->Q_v.top()->pose[1] << ", "
                    << forward_search->Q_v.top()->pose[2] << ", "
                    << forward_search->Q_v.top()->pose[3] << "\n";
        forward_log.flush();
      }
      if (!backward_search->Q_v.empty()) {
        backward_log << "[B] Initialization - Top of Q_v: "
                     << backward_search->Q_v.top()->pose[0] << ", "
                     << backward_search->Q_v.top()->pose[1] << ", "
                     << backward_search->Q_v.top()->pose[2] << ", "
                     << backward_search->Q_v.top()->pose[3] << "\n";
        backward_log.flush();
      }
    }
    // Timed before the workers start, so nothing here races with them.
    init_time = us_since(init_t0);
    if (progress_timer.on()) { // a report must not show the previous search
      publish_counts(forward_search, true);
      publish_counts(backward_search, false);
    }
    if (debug) {
      std::cout << "Initialization time: " << init_time << " microseconds"
                << std::endl;
    }
    // Decided before the threads start: the callback can clear itself (it
    // raised) while they run, but a search thread may already be on its way
    // to take the GIL, so the joins below must still release it.
    const bool callback_given = progress_timer.on();
    // Launch parallel search threads with log streams
    std::thread forward_thread(
        &BiIGHAStar::search_worker_guarded, this, forward_search, backward_search,
        forward_start, forward_goal, backward_start, expansion_limit,
        hysteresis_threshold, true, std::ref(forward_log));

    std::thread backward_thread(
        &BiIGHAStar::search_worker_guarded, this, backward_search, forward_search,
        backward_start, backward_goal, forward_start, expansion_limit,
        hysteresis_threshold, false, std::ref(backward_log));
    // Set thread affinity to ensure threads run on different CPU cores for true
    // parallelism
#ifdef __linux__
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(0, &cpuset); // Pin forward thread to core 0
    pthread_setaffinity_np(forward_thread.native_handle(), sizeof(cpu_set_t),
                           &cpuset);

    CPU_ZERO(&cpuset);
    CPU_SET(1, &cpuset); // Pin backward thread to core 1
    pthread_setaffinity_np(backward_thread.native_handle(), sizeof(cpu_set_t),
                           &cpuset);

    if (debug) {
      std::cout << "Thread affinity set: forward->core 0, backward->core 1"
                << std::endl;
    }
#endif

    // Wait for both threads to complete
    {
      // The progress callback takes the GIL on a search thread. A build
      // without IGHASTAR_RELEASES_GIL holds it here, so release it while
      // waiting, or the two threads would deadlock.
      std::optional<py::gil_scoped_release> no_gil;
      if (callback_given && PyGILState_Check())
        no_gil.emplace();
      forward_thread.join();
      backward_thread.join();
    }
    if (worker_error) {
      auto error = worker_error;
      worker_error = nullptr;
      std::rethrow_exception(error);
    }

    post_search_pass(forward_search, forward_start, forward_goal, true);
    post_search_pass(backward_search, backward_start, backward_goal, false);
    cost_exp_list.push_back(shared_Omega.load()); // the curve ends at the cost the passes may have improved

    // Close log files
    forward_log.close();
    backward_log.close();

    if (debug) {
      std::cout << "BiIGHAStar search complete. Total expansions: "
                << total_expansions.load()
                << ", Best cost: " << shared_Omega.load() << std::endl;
      std::cout << "Logs written to forward.log and backward.log" << std::endl;
    }
  }

  bool search_adapter(torch::Tensor start_tensor, torch::Tensor goal_tensor,
                      torch::Tensor world_tensor, int expansion_limit,
                      int hysteresis_threshold,
                      bool ignore_goal_validity = false,
                      const py::object &progress = py::none(),
                      double progress_every_s = 10.0,
                      const std::optional<std::string> &warmstart = std::nullopt,
                      const std::optional<std::string> &warmstart_backward = std::nullopt) {
    std::optional<tree_utils::WarmTree> warm, warm_backward;
    if (warmstart)
      warm = tree_utils::read_warmstart_tree(*warmstart, forward_search->env->timesteps);
    if (warmstart_backward)
      warm_backward = tree_utils::read_warmstart_tree(*warmstart_backward, backward_search->env->timesteps);
    progress_timer.start(progress, progress_every_s);
    progress::Scope progress_scope{progress_timer};
    if (progress_timer.on())
      progress::warn_if_no_env_progress<Environment>();
    auto world_t0 = std::chrono::high_resolution_clock::now();
    forward_search->env->set_world(world_tensor);
    backward_search->env->set_world(world_tensor);
    float world_us = us_since(world_t0);

    auto start = start_tensor.contiguous().data_ptr<float>();
    auto goal = goal_tensor.contiguous().data_ptr<float>();

    search(start, goal, expansion_limit, hysteresis_threshold,
           ignore_goal_validity, warm ? &*warm : nullptr, warm_backward ? &*warm_backward : nullptr);
    init_time += world_us;

    if (progress_timer.on()) { // both threads have joined
      publish_counts(forward_search, true);
      publish_counts(backward_search, false);
      report_progress(true);
    }
    return shared_Omega.load() < 1e5f;
  }

  torch::Tensor get_best_path() {
    if (shared_Omega.load() > 1000.0f) {
      // if(debug){
      std::cout << "Best path is not found, returning empty path" << std::endl;
      // }
      return torch::zeros({0, n_dims + 2},
                          torch::TensorOptions().dtype(torch::kFloat32));
    }
    if (debug) {
      if (best_path_list.empty()) {
        std::cerr << "ERROR: best_path_list is empty!" << std::endl;
        return torch::zeros({0, n_dims + 2},
                            torch::TensorOptions().dtype(torch::kFloat32));
      }
      std::cout << "Getting best path from best_path_list, size: "
                << best_path_list.size() << std::endl;
      std::cout << "Best path node count: "
                << best_path_list[best_path_list.size() - 1].size()
                << std::endl;
    }
    auto path = forward_search->env->convert_node_list_to_path_tensor(
        forward_search->with_edges(best_path_list[best_path_list.size() - 1]));
    // print the path:
    if (debug) {
      std::cout << "path: " << std::endl;
      for (int i = 0; i < path.size(0); i++) {
        std::cout << "node " << i << ": ";
        for (int d = 0; d < path.size(1); d++) {
          std::cout << path[i][d];
          if (d < path.size(1) - 1)
            std::cout << ", ";
        }
        std::cout << std::endl;
      }
      std::cout << "end of path" << std::endl;
    }
    return path;
  }

  std::tuple<torch::Tensor, torch::Tensor> get_best_path_with_controls() {
    if (shared_Omega.load() > 1000.0f) {
      return {torch::zeros({0, n_dims + 2},
                           torch::TensorOptions().dtype(torch::kFloat32)),
              torch::zeros({0, n_cont},
                           torch::TensorOptions().dtype(torch::kFloat32))};
    }
    auto &path_nodes = best_path_list[best_path_list.size() - 1];
    return {forward_search->env->convert_node_list_to_path_tensor(forward_search->with_edges(path_nodes)),
            forward_search->env->convert_node_list_to_controls_tensor(
                path_nodes)};
  }

  std::vector<torch::Tensor> get_path_list() {
    std::vector<torch::Tensor> path_list;
    for (auto &path : best_path_list) {
      path_list.push_back(
          forward_search->env->convert_node_list_to_path_tensor(forward_search->with_edges(path)));
    }
    return path_list;
  }

  int get_total_expansions() { return total_expansions.load(); }

  float get_best_cost() { return shared_Omega.load(); }

  // Test hook: IGHAStar::watch_pruned / live_pruned for both directions.
  void set_watch_pruned(bool watch) {
    forward_search->watch_pruned = watch;
    backward_search->watch_pruned = watch;
  }
  std::pair<int, int> live_pruned() const {
    auto f = forward_search->live_pruned(best_path_list);
    auto b = backward_search->live_pruned(best_path_list);
    return {f.first + b.first, f.second + b.second};
  }

  // Total vertices expanded preemptively across both search directions.
  long get_preemptive_expansions() {
    return forward_search->preemptive_expansions +
           backward_search->preemptive_expansions;
  }

  // Forward and backward trees. Solution vertices come from this search's paths,
  // because each direction's own best_path stays empty.
  py::dict get_search_tree() {
    forward_search->warn_unexported_caches();
    backward_search->warn_unexported_caches();
    std::unordered_set<const Node *> forward_ids, backward_ids;
    auto collect = [](IGHAStar *search, std::unordered_set<const Node *> &ids) {
      for (const auto &node : search->Seen)
        ids.insert(node.get());
      for (const auto &node : tree_utils::heap_container(search->Q_v))
        ids.insert(node.get());
      for (const auto &node : search->inactive_Q_v)
        ids.insert(node.get());
      for (const auto &node : search->pruned)
        ids.insert(node.get());
    };
    collect(forward_search, forward_ids);
    collect(backward_search, backward_ids);

    std::vector<std::vector<std::shared_ptr<Node>>> forward_paths, backward_paths;
    std::shared_ptr<Node> forward_best, backward_best;
    for (const auto &path : best_path_list) {
      std::shared_ptr<Node> forward_node, backward_node;
      for (const auto &node : path) {
        if (!forward_node && forward_ids.count(node.get()))
          forward_node = node;
        if (backward_ids.count(node.get()))
          backward_node = node;
      }
      if (forward_node)
        forward_paths.push_back({forward_node});
      if (backward_node)
        backward_paths.push_back({backward_node});
      forward_best = forward_node;
      backward_best = backward_node;
    }

    const float best_cost = shared_Omega.load();
    const int total = total_expansions.load();
    const bool exhausted = total >= expansion_limit;
    auto export_side =
        [&](IGHAStar *search,
            const std::vector<std::vector<std::shared_ptr<Node>>> &paths,
            const std::shared_ptr<Node> &best) {
          std::vector<std::shared_ptr<Node>> best_path;
          if (best)
            best_path.push_back(best);
          auto tree = tree_utils::export_search_tree(
              search->Seen, search->Q_v, search->inactive_Q_v, search->pruned,
              paths, best_path, best_cost, search->env->timesteps,
              search->expansion_counter, expansion_limit, best != nullptr);
          tree->budget_exhausted = exhausted;
          return tree;
        };
    py::dict out;
    out["forward"] = export_side(forward_search, forward_paths, forward_best);
    out["backward"] = export_side(backward_search, backward_paths, backward_best);
    out["expansion_count"] = total;
    return out;
  }

  // get the profiler info, similar to IGHAStar but aggregated from both
  // searches
  std::tuple<float, float, float, float, int, int, int, int, std::vector<int>,
             std::vector<float>>
  get_profiler_info() {
    int total_exp = total_expansions.load();
    float avg_successor_time = total_exp > 0 ? successor_time / total_exp : 0;
    float avg_goal_check_time = total_exp > 0 ? goal_check_time / total_exp : 0;
    float avg_overhead_time = switches > 0 ? overhead_time / switches : 0;
    float avg_g_update_time = total_exp > 0 ? g_update_time / total_exp : 0;

    int total_Q_v_size =
        forward_search->Q_v.size() + forward_search->inactive_Q_v.size() +
        backward_search->Q_v.size() + backward_search->inactive_Q_v.size();

    return std::make_tuple(avg_successor_time, avg_goal_check_time,
                           avg_overhead_time, avg_g_update_time, switches,
                           max_level_profile, total_Q_v_size, total_exp,
                           expansion_list, cost_exp_list);
  }

  // Extra per-expansion timers in microseconds, summed over both directions.
  py::dict get_time_breakdown() {
    float n = std::max(total_expansions.load(), 1);
    auto both = [&](float IGHAStar::*t) {
      return (forward_search->*t + backward_search->*t) / n;
    };
    py::dict d;
    d["near_meet"] = near_meet_time / n;
    d["level_combine"] = both(&IGHAStar::level_combine_time);
    d["level_resolution"] = both(&IGHAStar::level_resolution_time);
    d["level_activate"] = both(&IGHAStar::level_activate_time);
    d["setup"] = init_time / n;
    return d;
  }
};

// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
//     m.def("ighastar_search", &ighastar_search, "IGHA*");
// }

// When IGHASTAR_RELEASES_GIL is set (generic_torch, or an out-of-tree env that
// never calls Python), search releases the GIL for the whole call: other
// Python threads keep running, and an accidental Python call fails loudly.
// generic and other envs that touch Python during search omit the flag.
#if defined(IGHASTAR_RELEASES_GIL)
#define IGHASTAR_SEARCH_GUARD , py::call_guard<py::gil_scoped_release>()
#else
#define IGHASTAR_SEARCH_GUARD
#endif

// Classes are module_local so several planner extensions (e.g. "generic" and
// "generic_torch", or generic builds with different dims) can be imported into
// the same process without pybind11 "type already registered" errors.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<IGHAStar>(m, "IGHAStar", py::module_local())
      .def(py::init<const py::dict &, bool, int>(), py::arg("config"),
           py::arg("debug") = false, py::arg("time_direction") = 1)
      .def("search", &IGHAStar::search_adapter IGHASTAR_SEARCH_GUARD,
           py::arg("start"), py::arg("goal"), py::arg("world"),
           py::arg("expansion_limit"), py::arg("hysteresis_threshold"),
           py::arg("ignore_goal_validity") = false,
           py::arg("progress") = py::none(), py::arg("progress_every_s") = 10.0,
           py::arg("warmstart") = py::none())
      .def("check_validity_batched", &IGHAStar::check_validity_batched_adapter)
      .def("get_path_list", &IGHAStar::get_path_list)
      .def("get_best_path", &IGHAStar::get_best_path)
      .def("get_best_path_with_controls", &IGHAStar::get_best_path_with_controls)
      .def("get_profiler_info", &IGHAStar::get_profiler_info)
      .def("get_time_breakdown", &IGHAStar::get_time_breakdown)
      .def("get_preemptive_expansions",
           &IGHAStar::get_preemptive_expansions)
      .def("get_preemptive_hits", &IGHAStar::get_preemptive_hits)
      .def("get_adaptive_back_transfers", &IGHAStar::get_adaptive_back_transfers)
      .def("get_level_history", &IGHAStar::get_level_history)
      .def("get_first_goal_level", &IGHAStar::get_first_goal_level)
      .def("get_search_tree", &IGHAStar::get_search_tree)
      // test hooks (tests/unit/planner/test_pruned_vertices_freed.py)
      .def("_watch_pruned",
           [](IGHAStar &self, bool watch) { self.watch_pruned = watch; })
      .def("_live_pruned",
           [](const IGHAStar &self) { return self.live_pruned(self.best_path_list); })
      .def("record_solution_trajectory",
           [](IGHAStar &self) {
             const float *goal_pose = self.goal_node_saved
                                         ? self.goal_node_saved->pose
                                         : nullptr;
             tree_utils::record_solution(self.trajectory_library, self.best_path,
                                         self.Seen, self.Q_v, self.inactive_Q_v,
                                         goal_pose, self.env);
           })
      .def("export_trajectory_library",
           [](IGHAStar &self) {
             return tree_utils::export_library(self.trajectory_library,
                                               self.env->timesteps);
           })
      .def("import_trajectory_library",
           [](IGHAStar &self, const py::list &items) {
             self.trajectory_library =
                 tree_utils::import_trajectories(items, self.env);
           })
      .def("trajectory_library_links_ok", [](const IGHAStar &self) {
        return tree_utils::library_links_ok(self.trajectory_library);
      });

#ifdef IGHASTAR_HAS_PUSHT_MULTI_STEP
  m.def("step", &pusht_multi_step, py::arg("state"), py::arg("world"),
        py::arg("target"), py::arg("n_substeps") = 10,
        py::arg("close_right") = true, py::arg("max_agent_vel") = 500.0,
        py::arg("max_agent_force") = std::numeric_limits<double>::infinity(),
        "Step the multi-tee Chipmunk world. target is one xy per agent. max_agent_force caps the joint that "
        "drives each pusher (the environment's max_agent_force).");
#endif

  tree_utils::bind_search_tree(m);

  py::class_<BiIGHAStar>(m, "BiIGHAStar", py::module_local())
      .def(py::init<const py::dict &, bool>(), py::arg("config"),
           py::arg("debug") = false)
      .def("search", &BiIGHAStar::search_adapter IGHASTAR_SEARCH_GUARD,
           py::arg("start"), py::arg("goal"), py::arg("world"),
           py::arg("expansion_limit"), py::arg("hysteresis_threshold"),
           py::arg("ignore_goal_validity") = false,
           py::arg("progress") = py::none(), py::arg("progress_every_s") = 10.0,
           py::arg("warmstart") = py::none(), py::arg("warmstart_backward") = py::none())
      .def("get_path_list", &BiIGHAStar::get_path_list)
      .def("get_best_path", &BiIGHAStar::get_best_path)
      .def("get_best_path_with_controls",
           &BiIGHAStar::get_best_path_with_controls)
      .def("get_total_expansions", &BiIGHAStar::get_total_expansions)
      .def("get_best_cost", &BiIGHAStar::get_best_cost)
      .def("get_profiler_info", &BiIGHAStar::get_profiler_info)
      .def("get_time_breakdown", &BiIGHAStar::get_time_breakdown)
      .def("get_preemptive_expansions",
           &BiIGHAStar::get_preemptive_expansions)
      .def("get_search_tree", &BiIGHAStar::get_search_tree)
      // test hooks (tests/unit/planner/test_pruned_vertices_freed.py)
      .def("_watch_pruned", &BiIGHAStar::set_watch_pruned)
      .def("_live_pruned", &BiIGHAStar::live_pruned)
      // test hook (tests/unit/planner/test_bi_publish_race.py); clears the result
      .def("_stress_publish_better_path",
           &BiIGHAStar::stress_publish_better_path, py::arg("n_threads"),
           py::arg("n_costs"), py::call_guard<py::gil_scoped_release>());
}
